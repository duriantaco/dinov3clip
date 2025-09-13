import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import open_clip
from transformers import AutoModel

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
    def __init__(self, in_dim, out_dim, width=2048):
        super().__init__()
        self.conv1 = nn.Conv2d(in_dim, width, 1, bias=True)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(width, out_dim, 1, bias=True)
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
        self.br1 = nn.Sequential(nn.Conv2d(in_dim, each, 1, padding=0, bias=False), 
                                 nn.BatchNorm2d(each), 
                                 nn.GELU())
        self.br2 = nn.Sequential(nn.Conv2d(in_dim, each, 3, padding=1, bias=False), 
                                 nn.BatchNorm2d(each), 
                                 nn.GELU())
        self.br3 = nn.Sequential(nn.Conv2d(in_dim, each, 3, padding=3, dilation=3, bias=False), 
                                 nn.BatchNorm2d(each), 
                                 nn.GELU())
        self.br4 = nn.Sequential(nn.Conv2d(in_dim, each, 3, padding=5, dilation=5, bias=False), 
                                 nn.BatchNorm2d(each), 
                                 nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(each*4, mid, 1, bias=False), 
                                  nn.BatchNorm2d(mid), 
                                  nn.GELU())
        self.up   = nn.Sequential(nn.ConvTranspose2d(mid, out_mid, 2, 2), 
                                  nn.GELU(),
                                  nn.ConvTranspose2d(out_mid, out_mid, 2, 2), 
                                  nn.GELU())
        
        self.pred = nn.Conv2d(out_mid, num_classes, 1, bias=True)
        self.edge = nn.Conv2d(out_mid, 1, 1, bias=True)

    def forward(self, pix_s16):
        x = torch.cat([self.br1(pix_s16), self.br2(pix_s16), self.br3(pix_s16), self.br4(pix_s16)], dim= 1)
        x = self.fuse(x) 
        x = self.up(x)
        return self.pred(x), self.edge(x)

class DinoHF(nn.Module):
    def __init__(self, model_id, device="cuda", hf_token=None):
        super().__init__()

        self.model = AutoModel.from_pretrained(model_id, token=hf_token, trust_remote_code=True)
        self.hidden = getattr(self.model.config, "hidden_size", None)
        self.patch  = getattr(self.model.config, "patch_size", 16)

    def forward(self, _, **kwargs):
        raise NotImplementedError("features use only")

def clip_dim_of(model):
    if hasattr(model, "text_projection"): 
        return model.text_projection.shape[1]
    
    if hasattr(model, "embed_dim"): 
        return model.embed_dim
    
    return 768

def _count_params(module):
    total_params = 0
    trainable_params = 0
    total_bytes = 0
    
    for param in module.parameters():
        param_count = param.numel()
        param_size = param.element_size()
        
        total_params += param_count
        total_bytes += param_count * param_size
        
        if param.requires_grad:
            trainable_params += param_count
    
    return total_params, trainable_params, total_bytes

def _fmt_millions(x): 
    return f"{x/1e6:.2f}M"

def _fmt_size(bytes_):
    mib = bytes_ / (1024**2)

    return f"{mib:.1f} MiB"

def model_param_stats(ckpt_path, *, ema= True, device= "cpu"):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    dino_id = ckpt.get("dino_model_id", "facebook/dinov3-vitb16-pretrain-lvd1689m")
    clip_name= ckpt.get("clip_model", "ViT-L-14")
    clip_pt = ckpt.get("clip_pretrained", "laion2b_s32b_b82k")
    adapter_w= ckpt.get("config", {}).get("adapter_width", 2048)

    dino = DinoHF(dino_id, device=device)
    dino_backbone = dino.model
    dino_total, _, dino_bytes = _count_params(dino_backbone)


    clip_model, _, _ = open_clip.create_model_and_transforms(clip_name, pretrained= clip_pt, device= device)
    clip_model.eval().requires_grad_(False)
    clip_total, _, clip_bytes = _count_params(clip_model)

    clip_dim = clip_dim_of(clip_model)
    adapter = PixelAdapter(dino.hidden, clip_dim, width= adapter_w)
    head = BNHead(clip_dim, num_classes= 19, each= 384)

    if ema:
        pa_key = "ema_pixel_adapter"
        bh_key = "ema_bn_heads"
    else:
        pa_key = "pixel_adapter"
        bh_key = "bn_heads"

    adapter.load_state_dict(ckpt[pa_key], strict= True)

    bn_state = ckpt[bh_key]
    if isinstance(bn_state, dict):
        head.load_state_dict(bn_state, strict=False)
    else:
        head.load_state_dict(bn_state[0], strict=False)

    ad_total, _, ad_bytes = _count_params(adapter)
    hd_total, _, hd_bytes = _count_params(head)

    grand_total = dino_total + ad_total + hd_total
    grand_bytes = dino_bytes + ad_bytes + hd_bytes

    print(f"DINO backbone: {_fmt_millions(dino_total)}  ({_fmt_size(dino_bytes)})")
    print(f"PixelAdapter: {_fmt_millions(ad_total)}  ({_fmt_size(ad_bytes)})")
    print(f"BNHead (19 classes): {_fmt_millions(hd_total)}  ({_fmt_size(hd_bytes)})")
    print(f"TOTAL: {_fmt_millions(grand_total)}  ({_fmt_size(grand_bytes)})")
    print(f"CLIP model: {_fmt_millions(clip_total)}  ({_fmt_size(clip_bytes)})")

if __name__ == "__main__":

    import argparse
    ap = argparse.ArgumentParser("seg-stats")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--no-ema", action= "store_true", help= "use non-EMA weights")
    ap.add_argument("--device", choices= ["cpu","cuda"], default= "cpu")
    args = ap.parse_args()
    model_param_stats(args.ckpt, ema= not args.no_ema, device=args.device)
