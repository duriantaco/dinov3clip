# scripts/infer_adapter.py
import argparse, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
import open_clip
from transformers import AutoModel
from torch import nn

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--texts", nargs="+", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], required=True)
    ap.add_argument("--out", required=True, help="Path to save annotated prediction image (PNG/JPG)")
    ap.add_argument("--topk", type=int, default=3, help="How many labels to overlay")
    ap.add_argument("--softmax", action="store_true", help="Display softmax scores instead of cosine")
    return ap.parse_args()

class Adapter(nn.Module):
    def __init__(self, in_dim, out_dim, width=0):
        super().__init__()
        if width <= 0:
            self.net = nn.Sequential(nn.Linear(in_dim, out_dim), 
                                     nn.LayerNorm(out_dim))
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, width), 
                nn.GELU(),
                nn.Linear(width, out_dim), 
                nn.LayerNorm(out_dim)
            )
    def forward(self, x): 
        return self.net(x)

def _draw_overlay(img, lines, out_path):
    img = img.convert("RGBA")
    draw = ImageDraw.Draw(img)

    base_size = max(14, int(img.height * 0.035))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", base_size)
    except Exception:
        font = ImageFont.load_default()

    pad = max(6, base_size // 5)
    stroke_w = max(1, base_size // 10)

    widths, heights = [], []

    for t in lines:
        bbox = draw.textbbox((0,0), t, font=font, stroke_width=stroke_w)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        widths.append(w) 
        heights.append(h)

    box_w = max(widths) + 2 * pad
    box_h = sum(heights) + (len(lines)+1) * pad

    x0, y0 = pad, pad

    bg = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 128))
    img.alpha_composite(bg, (x0, y0))

    y = y0 + pad
    for i, t in enumerate(lines):
        draw.text((x0 + pad, y), t, font=font,
                  fill=(255, 255, 255, 255),
                  stroke_width=stroke_w, stroke_fill=(0, 0, 0, 255))
        y += heights[i] + pad

    img.convert("RGB").save(out_path)

@torch.no_grad()
def main():
    args = parse_args()
    dev = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    in_dim = ckpt["in_dim"]
    clip_dim = ckpt["clip_dim"]
    dino_id = ckpt["dino_model_id"]
    dino_size = ckpt.get("dino_force_size", 224)
    clip_name = ckpt["clip_model"]
    clip_pre = ckpt["clip_pretrained"]
    width = ckpt.get("config", {}).get("adapter_width", 0)

    clip_model, _, _ = open_clip.create_model_and_transforms(clip_name, pretrained=clip_pre, device=dev)
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(clip_name)

    dino = AutoModel.from_pretrained(dino_id, trust_remote_code=True).to(dev)
    dino = dino.eval()

    adapter = Adapter(in_dim, clip_dim, width=width).to(dev).eval()
    adapter.load_state_dict(ckpt["adapter"])

    toks = tokenizer(args.texts).to(dev)
    txt  = F.normalize(clip_model.encode_text(toks), dim=-1)

    tf = transforms.Compose([
        transforms.Resize((dino_size, dino_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ])
    img = Image.open(args.image).convert("RGB")
    px = tf(img).unsqueeze(0).to(dev)
    out = dino(pixel_values=px, return_dict=True)
    pooler = getattr(out, "pooler_output", None)

    if pooler is not None:
        z = pooler
    else:
        z = out.last_hidden_state[:, 0]

    img_emb = F.normalize(adapter(z), dim=-1)

    sims = (img_emb @ txt.t()).squeeze(0)
    if args.softmax:
        disp = F.softmax(sims, dim=0)
    else:
        disp = sims

    order = sims.argsort(descending=True).tolist()
    top = order[:max(1, args.topk)]

    print("\nImage:", args.image)
    for rank, idx in enumerate(top, 1):
        print(f"{rank:2d}. {disp[idx].item():+.4f}  {args.texts[idx]}")

    lines = []
    for i, idx in enumerate(top):
        rank = i + 1
        text = args.texts[idx]
        score = disp[idx].item()
        formatted_score = f"{score:.3f}"
        line = f"{rank}. {text}  ({formatted_score})"
        lines.append(line)

    _draw_overlay(img, lines, args.out)
    print(f"\nSaved annotated image -> {args.out}")

if __name__ == "__main__":
    main()