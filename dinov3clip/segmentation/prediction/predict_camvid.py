import os, argparse, glob, random
import numpy as np
from PIL import Image
import torch, torch.nn.functional as F
import open_clip
from dinov3clip.segmentation.models import PixelAdapter, BNHead, DinoHF
from dinov3clip.segmentation.inference.utils import (to_tensor_norm, keep_aspect_min_side_round16, clip_dim_of, _extract_head_state_dict, make_palette_voc)

@torch.no_grad()
def load_model(ckpt_path, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    dino_id = ckpt.get("dino_model_id", "facebook/dinov3-vitb16-pretrain-lvd1689m")
    clip_name = ckpt.get("clip_model", "ViT-L-14")
    clip_pt = ckpt.get("clip_pretrained", "laion2b_s32b_b82k")
    adapter_w = ckpt.get("config", {}).get("adapter_width", 2048)

    clip_model, _, _ = open_clip.create_model_and_transforms(clip_name, pretrained=clip_pt, device=device)
    clip_model.eval().requires_grad_(False)
    clip_dim = clip_dim_of(clip_model)

    dino = DinoHF(dino_id, device=device)
    pixel_adapter = PixelAdapter(dino.hidden, clip_dim, width=adapter_w).to(device)

    if "ema_pixel_adapter" in ckpt:
        pixel_adapter.load_state_dict(ckpt["ema_pixel_adapter"], strict=True)
    else:
        pixel_adapter.load_state_dict(ckpt["pixel_adapter"], strict=True)
    pixel_adapter.eval()

    if "ema_bn_heads" in ckpt:
        bn_state = ckpt["ema_bn_heads"]
    else:
        bn_state = ckpt["bn_heads"]

    head = BNHead(clip_dim, 11, each=384).to(device)
    _, sub = _extract_head_state_dict(bn_state, 11)
    if sub is not None:
        head.load_state_dict(sub, strict=False)
    else:
        head.load_state_dict(bn_state, strict=False)
    head.eval()

    return dino, pixel_adapter, head

@torch.no_grad()
def predict_one(img_pil, dino, pixel_adapter, head, dino_min=896, device="cuda"):
    x = to_tensor_norm(img_pil).unsqueeze(0).to(device)

    def _pass(x_in, min_side):
        vx = keep_aspect_min_side_round16(x_in, min_side)
        fmap = dino.features_bchw(vx)
        pix  = pixel_adapter(fmap)
        logits_s4, _ = head(pix)
        return F.interpolate(logits_s4, size=x_in.shape[-2:], mode="bilinear", align_corners=False)

    bank = []
    for s in (0.75, 1.0, 1.25):
        ms = int(round(float(dino_min) * s))
        bank.append(_pass(x, ms))
    xf = torch.flip(x, dims=[-1])
    bank.append(torch.flip(_pass(xf, int(dino_min)), dims=[-1]))
    bank.append(_pass(x, int(max(dino_min, 1344))))
    fused = torch.stack(bank, dim=0).mean(0)

    pred = fused.argmax(1)[0].detach().cpu().numpy().astype(np.uint8)
    return pred

def find_camvid_images(camvid_root, list_file=None):
    candidates = [
        os.path.join(camvid_root, "CamVid_RGB"),
        os.path.join(camvid_root, "CamVidGray"),
        os.path.join(camvid_root, "images"),
        camvid_root,
    ]
    if list_file and os.path.isfile(list_file):
        with open(list_file, "r") as f:
            stems = []
            for line in f:
                stripped = line.strip()
                if stripped:
                    basename = os.path.basename(stripped)
                    stem = os.path.splitext(basename)[0]
                    stems.append(stem)

        img_paths = []
        for base in candidates:
            if os.path.isdir(base):
                for s in stems:
                    for ext in (".png", ".jpg", ".jpeg"):
                        p = os.path.join(base, s + ext)
                        if os.path.exists(p):
                            img_paths.append(p) 
                            break

        return sorted(set(img_paths))

    for base in candidates:
        if os.path.isdir(base):
            found = []
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                pattern_results = glob.glob(os.path.join(base, ext))
                found.extend(pattern_results)
            if found:
                return sorted(found)
    return []

def colorize_indexed(pred, palette):
 
    h, w = pred.shape
    out = np.zeros((h, w, 3), dtype=np.float32)
    for lab in np.unique(pred):
        if lab == 255:
            continue
        
        r, g, b = palette[int(lab) % len(palette)]
        m = (pred == lab)
        out[m] = (float(r), float(g), float(b))
    return out

def make_overlay(img_rgb_u8, pred_idx_u8, palette, alpha=0.55):

    color = colorize_indexed(pred_idx_u8, palette)
    imgf = img_rgb_u8.astype(np.float32)
    over = imgf * (1.0 - alpha) + color * alpha
    
    return np.clip(over, 0, 255).astype(np.uint8)

def save_pair_jpg(original_pil, overlay_u8, out_path):

    orig = np.asarray(original_pil.convert("RGB"))
    if overlay_u8.shape[:2] != orig.shape[:2]:
        overlay_u8 = np.array(Image.fromarray(overlay_u8).resize((orig.shape[1], orig.shape[0]), Image.BILINEAR))
    
    pair = np.concatenate([orig, overlay_u8], axis=1)
    Image.fromarray(pair).save(out_path, format="JPEG", quality=90, subsampling=1)

def main():
    ap = argparse.ArgumentParser("Predict CamVid")
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out",  required=True)
    ap.add_argument("--list")
    ap.add_argument("--dino-min", type=int, default=896)
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--vis-out", default=None)
    ap.add_argument("--vis-count", type=int, default=9)
    ap.add_argument("--alpha", type=float, default=0.55)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.vis_out:
        os.makedirs(args.vis_out, exist_ok=True)

    dino, pa, head = load_model(args.ckpt, device=args.device)
    palette = make_palette_voc(11)

    img_paths = find_camvid_images(args.root, args.list)
    if not img_paths:
        raise SystemExit("No CamVid images found. Point --root to the dataset and/or use --list.")

    saved_pred_paths = []
    for ip in img_paths:
        img = Image.open(ip).convert("RGB")
        pred = predict_one(img, dino, pa, head, dino_min=args.dino_min, device=args.device)
        
        stem = os.path.splitext(os.path.basename(ip))[0]
        pred_path = os.path.join(args.out, f"{stem}.png")
        Image.fromarray(pred, mode="L").save(pred_path)
        saved_pred_paths.append((ip, pred_path))

    print(f"Saved {len(saved_pred_paths)} predictions to {args.out}")

    if args.vis_out and len(saved_pred_paths) > 0:
        max_samples = min(args.vis_count, len(saved_pred_paths))
        sample = random.sample(saved_pred_paths, k=max_samples)

        for ip, pp in sample:
            orig = Image.open(ip).convert("RGB")
            pred = np.array(Image.open(pp))
            overlay = make_overlay(np.asarray(orig), pred, palette, alpha=float(args.alpha))
            out_jpg = os.path.join(args.vis_out, os.path.splitext(os.path.basename(ip))[0] + "_pair.jpg")
            save_pair_jpg(orig, overlay, out_jpg)
        print(f"Saved {len(sample)} JPG pairs to {args.vis_out}")

if __name__ == "__main__":
    main()
