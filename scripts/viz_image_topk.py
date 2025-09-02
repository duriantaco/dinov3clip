import os, argparse, math
from PIL import Image, ImageDraw, ImageFont
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import transforms
import open_clip
from transformers import AutoModel

def make_dino_tf(sz=224):
    return transforms.Compose([
        transforms.Resize((sz, sz), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

class Adapter(nn.Module):
    def __init__(self, in_dim, out_dim, width=0):
        super().__init__()
        if width and width > 0:
            self.net = nn.Sequential(
                nn.Linear(in_dim, width), 
                nn.GELU(),
                nn.Linear(width, out_dim), 
                nn.LayerNorm(out_dim),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, out_dim), 
                nn.LayerNorm(out_dim),
            )

    def forward(self, x): 
        return self.net(x)

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--texts", nargs="+", required=True)
    ap.add_argument("--out", default="viz_topk.png")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu")

    in_dim = ckpt["in_dim"]
    out_dim = ckpt["clip_dim"]
    dino_id = ckpt["dino_model_id"]
    sz = ckpt.get("dino_force_size", 224)
    clip_name = ckpt["clip_model"]
    clip_pre = ckpt["clip_pretrained"]

    state = ckpt["adapter"]
    has_wide = ("net.2.weight" in state)
    if has_wide:
        width = state["net.0.weight"].shape[0]
    else:
        width = 0

    clip_model, _, _ = open_clip.create_model_and_transforms(clip_name, pretrained=clip_pre, device=dev)
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(clip_name)

    dino = AutoModel.from_pretrained(dino_id, trust_remote_code=True, token=os.getenv("HF_TOKEN")).to(dev).eval()
    tf = make_dino_tf(sz)

    adapter = Adapter(in_dim, out_dim, width=width).to(dev)
    adapter = adapter.eval()
    adapter.load_state_dict(state, strict=True)

    toks = tokenizer(args.texts).to(dev)
    t = F.normalize(clip_model.encode_text(toks), dim=-1)

    img = Image.open(args.image).convert("RGB")
    px = tf(img).unsqueeze(0).to(dev)
    out = dino(pixel_values=px, return_dict=True)

    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        z = out.pooler_output
    else:
        z = out.last_hidden_state[:, 0]

    e = F.normalize(adapter(z), dim=-1)

    sims = (e @ t.t()).squeeze(0) 
    order = sims.argsort(descending=True).tolist()

    base_h = 384
    aspect = img.width / img.height
    new_w = int(base_h * aspect)
    img_resized = img.resize((new_w, base_h))

    panel_w = 520
    out_img = Image.new("RGB", (new_w + panel_w, base_h), (255,255,255))
    out_img.paste(img_resized, (0,0))
    draw = ImageDraw.Draw(out_img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
        font_b = ImageFont.truetype("DejaVuSans.ttf", 20)
    except:
        font = ImageFont.load_default()
        font_b = font

    margin = 16
    x0 = new_w + margin
    y = margin
    draw.text((x0, y), "Top-k prompts (cosine)", fill=(0,0,0), font=font_b); y += 28

    k = min(10, len(args.texts))
    for rank, idx in enumerate(order[:k], 1):
        score = float(sims[idx].item())
        bar_w = int((panel_w - 2*margin) * (max(-1.0, min(1.0, (score+1) / 2))))
        bx0, by0 = x0, y+16
        draw.rectangle([bx0, by0, bx0 + bar_w, by0 + 10], fill = (80,140,220))
        txt = f"{rank:2d}. {score:+.3f}  {args.texts[idx][:60]}"
        draw.text((x0, y), txt, fill=(0,0,0), font=font)
        y += 34

    out_img.save(args.out)
    print(f"saved {args.out}")

if __name__ == "__main__":
    main()
