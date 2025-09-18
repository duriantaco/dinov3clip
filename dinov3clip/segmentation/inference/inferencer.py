from pathlib import Path
import torch, torch.nn.functional as F
import numpy as np
import open_clip
from PIL import ImageDraw, Image
from dinov3clip.segmentation.inference.visualization import colorize_mask, overlay, overlay_selected, overlay_from_pred, _draw_class_labels
from dinov3clip.segmentation.inference.text_processing import _best_label_space, build_text_bank, encode_class_texts, _topk_confusables, match_prompt_to_labels
from dinov3clip.segmentation.inference.utils import to_tensor_norm, keep_aspect_min_side_round16, clip_dim_of, _extract_head_state_dict, make_palette_voc
from dinov3clip.segmentation.models import PixelAdapter, BNHead, DinoHF
from dinov3clip.segmentation.inference.constants import CITYSCAPES_19, CAMVID_11, PASCAL_VOC_21, PALETTE_CS, ALIASES_FOR_TEXT
from dinov3clip.segmentation.inference.utils import _canonize_term

@torch.no_grad()
def segment_image( img_path, out_path, ckpt_path=None, *, alpha=0.15,
    text_only=False, prompt=None, dino_min=896, device=None, ema=True, thresh=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if ckpt_path is None:
        maybe = Path(__file__).resolve().parent / "pixel_adapter_ema_ep30.pt"

        if maybe.is_file():
            ckpt_path = str(maybe)
        else:
            ckpt_path = None

    if not ckpt_path or not Path(ckpt_path).is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    dino_id = ckpt.get("dino_model_id", "facebook/dinov3-vitb16-pretrain-lvd1689m")
    clip_name = ckpt.get("clip_model", "ViT-L-14")
    clip_pt = ckpt.get("clip_pretrained", "laion2b_s32b_b82k")
    adapter_w = ckpt.get("config", {}).get("adapter_width", 2048)

    clip_model, _, _ = open_clip.create_model_and_transforms(clip_name, pretrained=clip_pt, device=device)
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(clip_name)
    clip_dim = clip_dim_of(clip_model)

    dino = DinoHF(dino_id, device=device)
    pixel_adapter = PixelAdapter(dino.hidden, clip_dim, width=adapter_w).to(device)

    if ema and ("ema_pixel_adapter" in ckpt):
        pa_key = "ema_pixel_adapter"
    else:
        pa_key = "pixel_adapter"

    if ema and ("ema_bn_heads" in ckpt):
        bh_key = "ema_bn_heads"
    else:
        bh_key = "bn_heads"

    pixel_adapter.load_state_dict(ckpt[pa_key], strict=True)
    pixel_adapter.eval()

    logit_scale = ckpt["logit_scale"].to(device)

    bn_state = ckpt[bh_key]

    has19 = _extract_head_state_dict(bn_state, 19)[1] is not None
    has21 = _extract_head_state_dict(bn_state, 21)[1] is not None
    has11 = _extract_head_state_dict(bn_state, 11)[1] is not None

    available_sets = {}
    if has19: 
        available_sets[19] = CITYSCAPES_19
    if has21: 
        available_sets[21] = PASCAL_VOC_21
    if has11: 
        available_sets[11] = CAMVID_11

    K_use = _best_label_space(prompt, clip_model, tokenizer, available_sets, device)

    if K_use is None:
        if has19:
            K_use = 19
        elif has21:
            K_use = 21
        elif has11:
            K_use = 11
        else:
            K_use = None

    if K_use is None:
        raise RuntimeError("No BNHead found in checkpoint.")

    head = BNHead(clip_dim, K_use, each=384).to(device)
    _, sub = _extract_head_state_dict(bn_state, K_use)
    if sub is not None:
        head.load_state_dict(sub, strict=False)
    else:
        head.load_state_dict(bn_state, strict=False)
    head.eval()

    label_names = available_sets[K_use]

    if K_use == 19:
        palette = PALETTE_CS
    else:
        palette = make_palette_voc(K_use)

    label_names_for_text = []
    for n in label_names:
        if n in ALIASES_FOR_TEXT:
            label_names_for_text.append(ALIASES_FOR_TEXT[n])
        else:
            label_names_for_text.append(n)

    text_embeds = encode_class_texts(label_names_for_text, clip_model, tokenizer, device)

    def _forward_once(x_in, min_side):
        vx = keep_aspect_min_side_round16(x_in, min_side)
        fmap = dino.features_bchw(vx)
        pix  = pixel_adapter(fmap)
        logits_sup_s4, _ = head(pix)
        logits_sup = F.interpolate(logits_sup_s4, size=x_in.shape[-2:], mode="bilinear", align_corners=False)
        pix_n = F.normalize(pix, dim=1)
        cls_n = F.normalize(text_embeds, dim=-1).t()
        logits_txt_s16 = torch.einsum("bdhw, dk->bkhw", pix_n, cls_n) * logit_scale.exp()
        logits_txt = F.interpolate(logits_txt_s16, size=x_in.shape[-2:], mode="bilinear", align_corners=False)
        
        if text_only:
            a = 1.0
        else:
            a = float(alpha)

        return (1.0 - a) * logits_sup + a * logits_txt

    def _guided_refine(img_pil, prob_map):
        try:
            import cv2, numpy as np
        except Exception:
            return prob_map
        
        I = np.asarray(img_pil.convert("L"), dtype=np.float32) / 255.0
        P = prob_map[0].detach().cpu().numpy()
        P= P.transpose(1,2,0)
        r, eps = 4, 1e-4

        def _box(a): 
            blurred = cv2.blur(a, (2*r+1, 2*r+1))
            return blurred
        
        mean_I, mean_II = _box(I), _box(I*I)
        var_I = mean_II - mean_I*mean_I + eps
        out = np.zeros_like(P)
        for k in range(P.shape[2]):
            pk = P[:,:,k]
            mean_pk, mean_Ip = _box(pk), _box(I*pk)
            cov_Ip = mean_Ip - mean_I*mean_pk
            a = cov_Ip / var_I
            b = mean_pk - a*mean_I
            out[:,:,k] = _box(a)*I + _box(b)
        out = np.clip(out, 0, 1)
        return torch.from_numpy(out.transpose(2,0,1))[None].to(prob_map.device)

    img = Image.open(img_path).convert("RGB")
    
    x = to_tensor_norm(img).unsqueeze(0).to(device)
    
    logit_bank = [] 
    for s in (0.75, 1.0, 1.25):
        ms = int(round(float(dino_min) * s))
        logit_bank.append(_forward_once(x, ms))

    xf = torch.flip(x, dims=[-1])
    logit_bank.append(torch.flip(_forward_once(xf, int(dino_min)), dims=[-1]))
    logit_bank.append(_forward_once(x, int(max(dino_min, 1344))))
    fused = torch.stack(logit_bank, dim=0).mean(0)

    probs_full = F.softmax(fused, dim=1)
    probs_full = _guided_refine(img, probs_full)
    probs_full = probs_full / (probs_full.sum(dim=1, keepdim=True) + 1e-8)
    p_max = probs_full.max(dim=1).values   
    pred_full = probs_full.argmax(1)

    if prompt:
        chosen = match_prompt_to_labels(prompt, label_names_for_text, clip_model, tokenizer, device)
        if len(chosen) > 0:
            K = fused.shape[1]
            keep = torch.zeros(K, dtype=torch.bool, device=fused.device)
            keep[torch.tensor(chosen, device=fused.device)] = True

            bg_logit       = fused[:, ~keep].logsumexp(dim=1, keepdim=True)   # [B,1,H,W]
            chosen_logits  = fused[:, keep]                                    # [B,Csel,H,W]
            chosen_logit_max, idx_local = chosen_logits.max(dim=1)             # [B,H,W]
            logit_margin   = chosen_logit_max - bg_logit.squeeze(1)            # [B,H,W]

            if thresh is not None:
                t = float(thresh)
                t = float(np.clip(t, 1e-6, 1 - 1e-6))
                prob_margin = float(np.log(t / (1.0 - t)))
            else:
                prob_margin = -float("inf")

            LOGIT_MARGIN = 0.0
            mask = logit_margin > max(LOGIT_MARGIN, prob_margin)

            pred = torch.full_like(idx_local, fill_value=255)
            chosen_t = torch.tensor(chosen, device=idx_local.device)
            pred[mask] = chosen_t[idx_local[mask]]
            pm = 1.0 / (1.0 + np.exp(-logit_margin[0].detach().cpu().numpy()))
            hm = (pm - pm.min()) / (pm.max() - pm.min() + 1e-6)
            hm_u8 = np.clip(hm * 255.0, 0, 255).astype(np.uint8)

            Image.fromarray(hm_u8, mode="L").resize(img.size, resample=Image.BILINEAR).save(
                str(Path(out_path).with_name(Path(out_path).stem + "_heat.png"))
            )

            pred_np = pred[0].detach().cpu()
            pred_np = pred_np.numpy()
            over = overlay_selected(img, pred_np, chosen, palette, alpha=0.5)

   
            mask_np = mask[0].detach().cpu().numpy()

            idx_local     = idx_local[0].detach().cpu()
            idx_local_np  = idx_local.numpy()
            mask_np       = mask[0].detach().cpu().numpy()
            conf_np       = 1.0 / (1.0 + np.exp(-logit_margin[0].detach().cpu().numpy()))
            img_np  = np.asarray(img).astype(np.float32)
            H, W = conf_np.shape
            color_overlay = np.zeros((H, W, 3), dtype=np.float32)

            for j, cid in enumerate(chosen):
                r, g, b = palette[cid % len(palette)]
                m = (idx_local_np == j)
                if m.any():
                    color_overlay[m] = (float(r), float(g), float(b))

            def prob_to_alpha(p, thresh=None, min_alpha=0.20, max_alpha=0.95, gamma=0.6):
                if thresh is not None:
                    z = np.clip((p - float(thresh)) / max(1e-6, 1.0 - float(thresh)), 0.0, 1.0)
                else:
                    z = np.clip(p, 0.0, 1.0)
                return min_alpha + (max_alpha - min_alpha) * (z ** gamma)

            alpha_map = prob_to_alpha(conf_np, thresh=0.0, min_alpha=0.25, max_alpha=0.85, gamma=0.6)[..., None]

            color_overlay[~mask_np] = 0.0
            alpha_map[~mask_np, :]  = 0.0

            shade = (0.55 + 0.45 * (conf_np ** 0.6))[..., None]
            shaded_overlay = np.clip(color_overlay * shade, 0, 255)

            soft_blend = img_np * (1.0 - alpha_map) + shaded_overlay * alpha_map
            soft_img = Image.fromarray(np.clip(soft_blend, 0, 255).astype(np.uint8))
            soft_img.save(str(Path(out_path).with_name(Path(out_path).stem + "_soft.png")))

    else:
        pred_np = pred_full[0].detach().cpu()
        pred_np = pred_np.numpy()
        mask_rgb = colorize_mask(pred_np, palette)
        over = overlay(img, mask_rgb, alpha=0.5)

        pmax_np = p_max[0].detach().cpu().numpy()
        img_np  = np.asarray(img).astype(np.float32)
        H, W = pmax_np.shape
        color_overlay = np.zeros((H, W, 3), dtype=np.float32)

        for cid in np.unique(pred_np):
            r, g, b = palette[int(cid) % len(palette)]
            m = (pred_np == cid)
            if m.any():
                color_overlay[m] = (float(r), float(g), float(b))
                
        def prob_to_alpha(p, min_alpha=0.20, max_alpha=0.95, gamma=0.6):
            z = np.clip(p, 0.0, 1.0)
            return min_alpha + (max_alpha - min_alpha) * (z ** gamma)

        alpha_map = prob_to_alpha(pmax_np, min_alpha=0.25, max_alpha=0.95, gamma=0.6)[..., None]
        shade = (0.55 + 0.45 * (pmax_np ** 0.6))[..., None]
        shaded_overlay = np.clip(color_overlay * shade, 0, 255)

        soft_blend = img_np * (1.0 - alpha_map) + shaded_overlay * alpha_map
        soft_img = Image.fromarray(np.clip(soft_blend, 0, 255).astype(np.uint8))
        soft_img.save(str(Path(out_path).with_name(Path(out_path).stem + "_soft.png")))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    over.save(out_path)
    print("saved!")
    return out_path

SYNONYMS = ALIASES_FOR_TEXT
DEFAULT_DISTRACTOR_POOL = [
    "background", "ground", "sky", "road", "building", "tree", "water", "wall", "fence",
    "bridge", "tower", "person", "car", "truck", "bus", "bicycle", "motorcycle", "boat",
    "animal", "dog", "cat", "bird", "grass", "snow", "rock", "sand"
]

# def _heatmap_to_bbox(heat: torch.Tensor, percentile=0.98, min_area=256, pad=16):

#     H, W = heat.shape
#     thr = torch.quantile(heat.flatten(), percentile).item()
#     bw = (heat > thr).float()[None, None]
#     bw = (F.max_pool2d(bw, 3, 1, 1) > 0.5).squeeze(0).squeeze(0)

#     if bw.sum().item() < min_area:
#         k = min(min_area, heat.numel())
#         flat_idx = torch.topk(heat.flatten(), k=k).indices
#         yy = (flat_idx // W)
#         xx = (flat_idx % W)
#         y0, y1 = int(yy.min()), int(yy.max()) + 1
#         x0, x1 = int(xx.min()), int(xx.max()) + 1
#     else:
#         yy, xx = torch.where(bw)
#         y0, y1 = int(yy.min()), int(yy.max()) + 1
#         x0, x1 = int(xx.min()), int(xx.max()) + 1

#     y0 = max(0, y0 - pad); x0 = max(0, x0 - pad)
#     y1 = min(H, y1 + pad); x1 = min(W, x1 + pad)
#     return y0, x0, y1, x1

def sort_by_count_desc(item):
    return item[1]

@torch.no_grad()
def segment_image_open_vocab( img_path, out_path, vocab, *, ckpt_path, thresh=None,
    temp=None, dino_min=896, device=None, ema=True, return_mask=False, max_labels_in_legend=30):

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    dino_id = ckpt.get("dino_model_id", "facebook/dinov3-vitb16-pretrain-lvd1689m")
    clip_name = ckpt.get("clip_model", "ViT-L-14")
    clip_pt = ckpt.get("clip_pretrained", "laion2b_s32b_b82k")
    adapter_w = ckpt.get("config", {}).get("adapter_width", 2048)

    clip_model, _, _ = open_clip.create_model_and_transforms(clip_name, pretrained=clip_pt, device=device)
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(clip_name)
    clip_dim = clip_dim_of(clip_model)

    dino = DinoHF(dino_id, device=device)
    pixel_adapter = PixelAdapter(dino.hidden, clip_dim, width= adapter_w).to(device)

    if ema and ("ema_pixel_adapter" in ckpt):
        pa_key = "ema_pixel_adapter"
    else:
        pa_key = "pixel_adapter"

    pixel_adapter.load_state_dict(ckpt[pa_key], strict=True)
    pixel_adapter.eval()

    if temp is not None:
        scale = float(np.exp(float(temp)))
        logit_scale = torch.tensor(scale, device=device)
    else:
        ls = ckpt["logit_scale"].to(device).exp()
        logit_scale = torch.clamp(ls, min=1.0, max=30.0)

    single_label_input = False
    is_dict_with_one = isinstance(vocab, dict) and len(vocab) == 1
    is_list_with_one = isinstance(vocab, (list, tuple)) and len(vocab) == 1

    if is_dict_with_one:
        first_key = list(vocab.keys())[0]
        target = _canonize_term(first_key)
        confusables = _topk_confusables(target, DEFAULT_DISTRACTOR_POOL, clip_model, tokenizer, device, k=12)
        bank_names = [target] + confusables
        single_label_input = True

    elif is_list_with_one:
        first_item = str(vocab[0])
        target = _canonize_term(first_item)
        confusables = _topk_confusables(target, DEFAULT_DISTRACTOR_POOL, clip_model, tokenizer, device, k=12)
        bank_names = [target] + confusables
        single_label_input = True
        
    else:
        if isinstance(vocab, dict):
            vocab_items = list(vocab.keys())
        else:
            vocab_items = list(vocab)
        
        bank_names = []
        for x in vocab_items:
            if isinstance(x, str):
                bank_names.append(_canonize_term(x))
            else:
                bank_names.append(x)

    canon_names, canon_embs = build_text_bank(bank_names, clip_model, tokenizer, device)
    C = len(canon_names)
    assert C >= 1, "Empty vocab."

    img = Image.open(img_path).convert("RGB")
    x = to_tensor_norm(img).unsqueeze(0).to(device)
    vx = keep_aspect_min_side_round16(x, dino_min)
    fmap = dino.features_bchw(vx)
    pix = pixel_adapter(fmap)

    pix_n = F.normalize(pix, dim=1)
    cls_n = F.normalize(canon_embs, dim=-1).t()
    logits_s16 = torch.einsum("bdhw,dk->bkhw", pix_n, cls_n) * logit_scale
    logits = F.interpolate(logits_s16, size=x.shape[-2:], mode="bilinear", align_corners=False)

    probs = F.softmax(logits, dim=1)

    roi_box = None

    if C == 1:
        single = probs[:, 0]

        if thresh is not None:
            cut = float(thresh)
        else: 
            cut = 0.0
        mask = single > cut
        pred = torch.full_like(single, 255, dtype=torch.long)
        pred[mask] = 0

    else:
        p_sorted, idx_sorted = probs.sort(dim=1, descending=True)
        p_max, idx = p_sorted[:, 0], idx_sorted[:, 0]
        if probs.shape[1] > 1:
            p_second = p_sorted[:, 1]
        else:
            p_second = torch.zeros_like(p_max)

        if thresh is not None:
            cut = float(thresh)
        else:
            cut = 0.0
        delta = 0.0

        mask = (p_max > cut) & ((p_max - p_second) >= delta)
        pred = torch.full_like(idx, 255)
        pred[mask] = idx[mask]

    if roi_box is not None:
        y0, x0, y1, x1 = roi_box
        gate = torch.zeros_like(pred, dtype=torch.bool)
        gate[:, y0:y1, x0:x1] = True
        pred = torch.where(gate, pred, torch.full_like(pred, 255))

    pred_np = pred[0].detach().cpu().numpy()

    palette = make_palette_voc(C)
    vis = np.full_like(pred_np, 255, dtype=np.uint8)
    valid = (pred_np != 255)
    if C == 1 and palette[0] == (0, 0, 0):
        palette[0] = (30, 144, 255)
    vis[valid] = (pred_np[valid] % C).astype(np.uint8)

    over = overlay_from_pred(img, vis, palette, alpha=0.55, ignore=255)

    if roi_box is not None:
        y0, x0, y1, x1 = roi_box
        draw = ImageDraw.Draw(over)
        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=2)

    over = _draw_class_labels(over, vis, canon_names, palette, min_pixels=500)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    over.save(out_path)

    mask_values = pred_np[pred_np != 255]
    u, cnt = np.unique(mask_values, return_counts=True)
        
    class_counts = []
    for i, count in zip(u.tolist(), cnt.tolist()):
        class_counts.append((i, count))

    class_counts.sort(key=sort_by_count_desc, reverse=True)

    top = class_counts[:5]

    top_classes = []
    for i, n in top:
        top_classes.append((canon_names[i], n))

    print(f"classes(top5):", top_classes)
    print("saved:", out_path)

    if return_mask:
        return (out_path, pred_np, canon_names)
    else:
        return out_path
