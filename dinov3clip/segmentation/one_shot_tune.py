import os, math, random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import open_clip

from dinov3clip.segmentation.inference.inferencer import ( DinoHF, PixelAdapter, clip_dim_of,
    encode_class_texts, _topk_confusables, DEFAULT_DISTRACTOR_POOL, ALIASES_FOR_TEXT)

def _canon(t):
    normalized = str(t).strip().lower()
    return ALIASES_FOR_TEXT.get(normalized, normalized)

def to_tensor_norm(img_pil: Image.Image):
    arr = np.asarray(img_pil.convert("RGB")).astype(np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2,0,1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std  = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (x - mean) / std

def round_to_multiple(h, w, m=16):
    Hf = int((h + m - 1) // m) * m
    Wf = int((w + m - 1) // m) * m
    return Hf, Wf

def random_color_jitter(x, b= 0.2, c = 0.2, s = 0.2):
    if random.random() < 0.8:
        x = x + (2*random.random() - 1.0) * b
        mean = x.mean(dim=(2, 3), keepdim= True)
        x = (x-mean) * (1 + (2 * random.random() - 1.0) * c) + mean

        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        x = (x-gray) * (1 + ( 2 * random.random()-1.0) * s) + gray
    return x

def random_gaussian_blur(x):
    if random.random() < 0.25:
        k = random.choice([3, 5])
        x = F.avg_pool2d(x, k, stride= 1, padding=k // 2)
    return x

def random_scale_flip_crop(x, y, out_h, out_w, scale_min=0.6, scale_max=1.8):
    batch_size, channels, height, width = x.shape
    scale = random.uniform(scale_min, scale_max)
    new_h, new_w = max(1, int(height * scale)), max(1, int(width * scale))
    
    x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
    y = F.interpolate(y.unsqueeze(1).float(), size=(new_h, new_w), mode="nearest")
    y = y.squeeze(1).long()
    
    pad_h = max(0, out_h - new_h) 
    pad_w = max(0, out_w - new_w)

    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h))
        y = F.pad(y, (0, pad_w, 0, pad_h), value=0)
        new_h, new_w = x.shape[-2:]

    top = random.randint(0, max(0, new_h - out_h))
    left = random.randint(0, max(0, new_w - out_w))

    x = x[:, :, top:top+out_h, left:left+out_w]
    y = y[:, top:top+out_h, left:left+out_w]

    if random.random() < 0.5:
        x = torch.flip(x, dims=[-1])
        y = torch.flip(y, dims=[-1])
    
    return x, y

def compute_edge_ring(mask_long, band_px=3):
    e = torch.zeros_like(mask_long, dtype=torch.bool)
    e[:, 1:, :]  |= (mask_long[:, 1:, :]  != mask_long[:, :-1, :])
    e[:, :-1, :] |= (mask_long[:, :-1, :] != mask_long[:, 1:, :])
    e[:, :, 1:]  |= (mask_long[:, :, 1:]  != mask_long[:, :, :-1])
    e[:, :, :-1] |= (mask_long[:, :, :-1] != mask_long[:, :, 1:])

    band = e.unsqueeze(1).float()

    if band_px > 0:
        band = F.max_pool2d(band, kernel_size=2 * band_px+1, stride=1, padding=band_px)

    return band.clamp(0,1)

@torch.no_grad()
def _build_text_bank_for_class(name, clip_model, tokenizer, device, k_neg=12):
    name_canon = _canon(name)
    negs = _topk_confusables(name_canon, DEFAULT_DISTRACTOR_POOL, clip_model, tokenizer, device, k=k_neg)
    bank_names = [name_canon] + negs
    embs = encode_class_texts(bank_names, clip_model, tokenizer, device)
    return bank_names, embs

def _dice_loss(prob, target):
    eps = 1e-6
    intersection = (prob * target).sum(dim=(1, 2, 3))
    prob_sum = (prob * prob).sum(dim=(1, 2, 3))
    target_sum = (target * target).sum(dim=(1, 2, 3))
    
    dice_coeff = (2 * intersection) / (prob_sum + target_sum + eps)
    return 1 - dice_coeff.mean()

def oneshot_tune( ckpt_in, img_path, mask_path, class_name, ckpt_out,
    *, steps = 1000, lr = 3e-4, weight_decay = 1e-4, band_gamma = 2.0, device = "cuda"):

    device = torch.device("cuda" if (device=="cuda" and torch.cuda.is_available()) else "cpu")

    ck = torch.load(ckpt_in, map_location="cpu")
    dino_id = ck.get("dino_model_id", "facebook/dinov3-vitb16-pretrain-lvd1689m")
    clip_name = ck.get("clip_model", "ViT-L-14")
    clip_pt = ck.get("clip_pretrained", "laion2b_s32b_b82k")
    adapter_w = ck.get("config", {}).get("adapter_width", 2048)

    clip_model, _, _ = open_clip.create_model_and_transforms(clip_name, pretrained=clip_pt, device = device)
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(clip_name)
    clip_dim = clip_dim_of(clip_model)

    dino = DinoHF(dino_id, device=device)
    pixel_adapter = PixelAdapter(dino.hidden, clip_dim, width=adapter_w).to(device)
    pa_key = "ema_pixel_adapter" if ("ema_pixel_adapter" in ck) else "pixel_adapter"
    pixel_adapter.load_state_dict(ck[pa_key], strict=True)
    pixel_adapter.train()

    logit_scale = ck.get("logit_scale", torch.tensor(4.6052)) 
    logit_scale = logit_scale.to(device).clone().detach().requires_grad_(True)

    _, text_bank = _build_text_bank_for_class(class_name, clip_model, tokenizer, device, k_neg = 12)
    text_bank = F.normalize(text_bank, dim=-1).t().to(device) 

    img = Image.open(img_path).convert("RGB")
    mask_np = np.asarray(Image.open(mask_path))
    if mask_np.ndim == 3: 
        mask_np = mask_np[...,0]

    mask_np = (mask_np > 0).astype(np.uint8)

    x0 = to_tensor_norm(img).unsqueeze(0).to(device)
    m0 = torch.from_numpy(mask_np).to(device)[None,None].float()
    H, W = x0.shape[-2], x0.shape[-1]
    Hf, Wf = round_to_multiple(H, W, m=16)

    opt = torch.optim.AdamW([
        {"params": pixel_adapter.parameters(), "lr": lr, "weight_decay": weight_decay},
        {"params": [logit_scale], "lr": lr*0.25, "weight_decay": 0.0},
    ])

    w_bce = 1.0 
    w_dice = 0.5
    use_proto = True

    with torch.no_grad():
        xd = F.interpolate(x0, size=(Hf,Wf), mode="bilinear", align_corners=False)
        fmap = dino.features_bchw(xd)
        feat = F.normalize(pixel_adapter(fmap), dim=1) 
        m_down = F.interpolate(m0, size=feat.shape[-2:], mode="nearest")
        num = (feat * m_down).sum(dim=(2,3))
        den = m_down.sum().clamp_min(1.0)
        proto = F.normalize(num/den, dim=1).detach()

    for step in range(1, steps+1):
        pixel_adapter.train()

        x = x0.clone()
        m = m0.clone()
        x, m_long = random_scale_flip_crop(x, m.squeeze(1).long(), H, W, 0.6, 1.8)
        m = m_long.unsqueeze(1).float()
        x = random_color_jitter(x)
        x = random_gaussian_blur(x)

        xd = F.interpolate(x, size=( Hf, Wf), mode="bilinear", align_corners = False)
        fmap = dino.features_bchw(xd)
        pix = pixel_adapter(fmap)
        pix_n = F.normalize(pix, dim=1)

        logits_txt_s16 = torch.einsum("bdhw, dk-> bkhw", pix_n, text_bank) * logit_scale.exp()
        logits_txt = F.interpolate(logits_txt_s16, size=x.shape[-2:], mode="bilinear", align_corners=False)
        target_logit = logits_txt[:,0:1]

        if use_proto:
            proto_logit = torch.einsum("bdhw,bc->bhw", pix_n, proto) * logit_scale.exp()
            proto_logit = proto_logit.unsqueeze(1)
            target_logit = 0.5 * target_logit + 0.5 * proto_logit

        band = compute_edge_ring(m_long, band_px=3)
        weights = 1.0 + band_gamma * band

        bce_map = F.binary_cross_entropy_with_logits(target_logit, m, reduction="none")
        loss_bce = (bce_map * weights).sum() / (weights.sum() + 1e-6)

        prob = torch.sigmoid(target_logit).clamp(1e-6, 1-1e-6)
        loss_dice = _dice_loss(prob, m)

        loss = w_bce*loss_bce + w_dice*loss_dice

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pixel_adapter.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            ls = logit_scale.data.clamp(math.log(1.0), math.log(30.0))
            logit_scale.data.copy_(ls)

        if step % 50 == 0:
            print(f"step {step}/{steps} , loss={loss.item():.4f}")

    ck_out = dict(ck)
    ck_out["pixel_adapter"] = pixel_adapter.state_dict()
    ck_out["ema_pixel_adapter"] = pixel_adapter.state_dict()
    ck_out["logit_scale"] = logit_scale.detach().cpu()

    Path(ckpt_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck_out, ckpt_out)

    print(f"Saved tuned adapter to: {ckpt_out}")
    print("Class is now aligned for open-vocab inference with prompt:", class_name)
