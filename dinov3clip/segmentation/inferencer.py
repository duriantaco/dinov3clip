import os
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from PIL import Image

import open_clip
from transformers import AutoModel

CITYSCAPES_19 = [
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
    "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"
]
PALETTE_CS = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153),
    (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32)
]
TEMPLATES = [
    "a photo of a {}", "a photo of the {}", "{}", "a small {}", "a large {}",
    "a clean {}", "a close-up of a {}", "a street scene with {}"
]

class LayerNorm2d(nn.Module):
    def __init__(self, nc, eps= 1e-6): 
        super().__init__()
        self.ln = nn.LayerNorm(nc, eps=eps)

    def forward(self, x):
        x_hwc = x.permute(0, 2, 3, 1)
        normalized = self.ln(x_hwc)
        x_chw = normalized.permute(0, 3, 1, 2)
        
        return x_chw

class PixelAdapter(nn.Module):
    def __init__(self, in_dim, out_dim, width= 2048):
        super().__init__()
        self.conv1 = nn.Conv2d(in_dim, width, 1, bias= True)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(width, out_dim, 1, bias= True)
        self.ln = LayerNorm2d(out_dim)

    def forward(self, f):
        x = self.conv1(f)
        x = self.act(x)
        x = self.conv2(x)
        x = self.ln(x)
        return x

class BNHead(nn.Module):
    def __init__(self, in_dim, num_classes, each=384, mid=256, out_mid=128):
        super().__init__()
        self.br1 = nn.Sequential(nn.Conv2d(in_dim, each, 1, padding= 0, bias= False), 
                                 nn.BatchNorm2d(each), 
                                 nn.GELU())
        self.br2 = nn.Sequential(nn.Conv2d(in_dim, each, 3, padding= 1, bias= False), 
                                 nn.BatchNorm2d(each), 
                                 nn.GELU())
        self.br3 = nn.Sequential(nn.Conv2d(in_dim, each, 3, padding= 3, dilation= 3, bias= False), 
                                 nn.BatchNorm2d(each), 
                                 nn.GELU())
        self.br4 = nn.Sequential(nn.Conv2d(in_dim, each, 3, padding= 5, dilation= 5, bias= False), 
                                 nn.BatchNorm2d(each), 
                                 nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(each*4, mid, 1, bias= False), 
                                  nn.BatchNorm2d(mid), 
                                  nn.GELU())
        self.up   = nn.Sequential(nn.ConvTranspose2d(mid, out_mid, 2, 2), 
                                  nn.GELU(),
                                  nn.ConvTranspose2d(out_mid, out_mid, 2, 2), 
                                  nn.GELU())
        
        self.pred = nn.Conv2d(out_mid, num_classes, 1, bias=True)
        self.edge = nn.Conv2d(out_mid, 1, 1, bias=True)

    def forward(self, pix_s16):
        x = torch.cat([self.br1(pix_s16), self.br2(pix_s16), self.br3(pix_s16), self.br4(pix_s16)], dim=1)
        x = self.fuse(x)
        x = self.up(x)
        return self.pred(x), self.edge(x)

class DinoHF(nn.Module):
    def __init__(self, model_id, device= "cuda", hf_token= None):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_id, token=hf_token, trust_remote_code= True).to(device)
        self.model.eval().requires_grad_(False)
        self.hidden = getattr(self.model.config, "hidden_size", None)
        self.patch = getattr(self.model.config, "patch_size", 16)

    @torch.no_grad()
    def features_bchw(self, x):
        out  = self.model(pixel_values= x, return_dict= True)
        seq  = out.last_hidden_state
        spatial = seq[:, 1:]
        B, _, Hf, Wf = x.shape
        H, W = Hf // self.patch, Wf // self.patch
        fmap = spatial[:, :H * W].view(B, H, W, self.hidden)
        fmap = fmap.permute(0, 3, 1, 2).contiguous()
        return fmap

def clip_dim_of(model):
    if hasattr(model, "text_projection"): 
        return model.text_projection.shape[1]
    
    if hasattr(model, "embed_dim"): 
        return model.embed_dim
    
    return 768

@torch.no_grad()
def encode_class_texts(names, clip_model, tokenizer, device):

    embs = []

    for name in names:
        texts = []
        for template in TEMPLATES:
            formatted_text = template.format(name)
            texts.append(formatted_text)

        toks = tokenizer(texts).to(device)
        e = F.normalize(clip_model.encode_text(toks), dim=-1)
        e = e.mean(0, keepdim=True)
        e = F.normalize(e, dim=-1)
        embs.append(e)

    return torch.cat(embs, dim=0)

def to_tensor_norm(img_pil):
    arr = np.asarray(img_pil.convert("RGB")).astype(np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2,0,1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std  = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (x - mean) / std

def keep_aspect_min_side_round16(x, min_side):
    batch_size, channels, height, width = x.shape
    
    smaller_side = min(height, width)
    scale_factor = float(min_side) / float(smaller_side)
    
    scaled_height = int(round(height * scale_factor))
    scaled_width = int(round(width * scale_factor))
    
    final_height = ((scaled_height + 15) // 16) * 16
    final_width = ((scaled_width + 15) // 16) * 16
    
    return F.interpolate(x, size=(final_height, final_width), mode="bilinear", align_corners=False)

def colorize_mask(mask, palette):
    mask = mask.astype(np.uint8)
    h, w  = mask.shape
    out = np.zeros((h, w, 3), dtype= np.uint8)

    for i, (r, g, b) in enumerate(palette):
        out[mask==i] = (r, g, b)
    return Image.fromarray(out)

def overlay(img_rgb, mask_rgb, alpha=0.55):
    image_array = np.asarray(img_rgb).astype(np.float32)
    mask_array = np.asarray(mask_rgb).astype(np.float32)
    
    blended = (1 - alpha) * image_array + alpha * mask_array
    
    clamped = np.clip(blended, 0, 255)
    pixel_data = clamped.astype(np.uint8)
    
    return Image.fromarray(pixel_data)

def overlay_selected(img_rgb, pred_labels, chosen_ids, palette, alpha=0.55):
    image_array = np.asarray(img_rgb).astype(np.float32)
    
    color_overlay = np.zeros_like(image_array, dtype=np.float32)
    selection_mask = np.zeros((image_array.shape[0], image_array.shape[1]), dtype=bool)

    for class_id in chosen_ids:
        class_mask = (pred_labels == class_id)
        selection_mask |= class_mask
        
        red, green, blue = palette[class_id]
        color_overlay[class_mask] = (red, green, blue)

    mask_3d = selection_mask[..., None].astype(np.float32)
    
    blended = image_array * (1 - alpha * mask_3d) + color_overlay * (alpha * mask_3d)
    
    clamped = np.clip(blended, 0, 255)
    pixel_data = clamped.astype(np.uint8)
    
    return Image.fromarray(pixel_data)

@torch.no_grad()
def match_prompt_to_labels(prompts, label_names, clip_model, tokenizer, device):
    if isinstance(prompts, str):
        prompt_parts = prompts.split(",")
        cleaned_prompts = []

        for part in prompt_parts:
            cleaned = part.strip()
            if cleaned:
                cleaned_prompts.append(cleaned)
        prompts = cleaned_prompts

    p_tok = tokenizer(prompts).to(device)
    p_emb = F.normalize(clip_model.encode_text(p_tok), dim=-1)
    l_tok = tokenizer(label_names).to(device)
    l_emb = F.normalize(clip_model.encode_text(l_tok), dim=-1)
    sims = p_emb @ l_emb.t()
    keep_idx = sims.argmax(dim=1).unique(sorted=True)
    return keep_idx.tolist()

@torch.no_grad()
def segment_image(img_path, out_path, ckpt_path= None, *, alpha= 0.15,
    text_only= False, prompt= None, dino_min= 896, device= None, ema= True,
):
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
    bn_heads = nn.ModuleList([BNHead(clip_dim, 19, each=384).to(device)])

    if ema:
        pa_key = "ema_pixel_adapter"
        bh_key = "ema_bn_heads"
    else:
        pa_key = "pixel_adapter"
        bh_key = "bn_heads"

    pixel_adapter.load_state_dict(ckpt[pa_key], strict= True)

    bn_state = ckpt[bh_key]
    try:
        bn_heads.load_state_dict(bn_state, strict= True)
    except Exception:
        if isinstance(bn_state, dict):
            bn_heads[0].load_state_dict(bn_state, strict= False)
        else:
            bn_heads[0].load_state_dict(bn_state[0], strict= False)

    for m in [pixel_adapter, bn_heads]:
        m.eval()
    logit_scale = ckpt["logit_scale"].to(device)

    label_names = CITYSCAPES_19
    palette = PALETTE_CS
    text_embeds = encode_class_texts(label_names, clip_model, tokenizer, device)

    img = Image.open(img_path).convert("RGB")
    x = to_tensor_norm(img).unsqueeze(0).to(device)

    vx = keep_aspect_min_side_round16(x, dino_min)
    fmap = dino.features_bchw(vx)
    pix = pixel_adapter(fmap)

    logits_sup_s4, _ = bn_heads[0](pix)
    logits_sup = F.interpolate(logits_sup_s4, size=x.shape[-2:], mode= "bilinear", align_corners=False)

    pix_n = F.normalize(pix, dim= 1)
    cls_n = F.normalize(text_embeds, dim=-1).t()
    logits_txt_s16 = torch.einsum("bdhw, dk->bkhw", pix_n, cls_n) * logit_scale.exp()
    logits_txt = F.interpolate(logits_txt_s16, size= x.shape[-2:], mode= "bilinear", align_corners= False)

    if text_only:
        a = 1.0
    else:
        a = float(alpha)

    fused = (1.0 - a) * logits_sup + a * logits_txt

    pred_full = fused.argmax(1)

    if prompt:
        chosen = match_prompt_to_labels(prompt, label_names, clip_model, tokenizer, device)
        if len(chosen) > 0:
            K = fused.shape[1]
            keep = torch.zeros(K, dtype=torch.bool, device=fused.device)
            keep[torch.tensor(chosen, device=fused.device)] = True

            bg = fused[:, ~keep].logsumexp(dim=1, keepdim=True)
            chosen_logits = fused[:, keep]
            restricted = torch.cat([bg, chosen_logits], dim=1)

            probs = F.softmax(restricted, dim=1)
            # p_bg = probs[:, 0]
            p_chosen, idx_local = probs[:, 1:].max(dim=1) 

            THRESH = 0.60  
            mask = p_chosen > THRESH

            pred = torch.full_like(idx_local, fill_value= 255)
            chosen_t = torch.tensor(chosen, device=idx_local.device)
            pred[mask] = chosen_t[idx_local[mask]]

            pred_np = pred[0].detach()
            pred_np = pred_np.cpu().numpy()
            over = overlay_selected(img, pred_np, chosen, palette, alpha= 0.55)
        else:
            pred_np = pred_full[0].detach()
            pred_np = pred_np.cpu().numpy()
            mask_rgb = colorize_mask(pred_np, palette)
            over = overlay(img, mask_rgb, alpha= 0.55)
    else:
        pred_np = pred_full[0].detach().cpu().numpy()
        mask_rgb = colorize_mask(pred_np, palette)
        over = overlay(img, mask_rgb, alpha= 0.55)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    over.save(out_path)
    print(f"saved!")
    return out_path
