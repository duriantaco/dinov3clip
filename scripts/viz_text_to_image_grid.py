import os, argparse, random, math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm
import open_clip
from transformers import AutoModel

IMG_EXTS = {".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"}

def list_images(root, max_files=2000):
    paths = []
    r = Path(root)
    for p in r.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            paths.append(str(p))
    random.shuffle(paths)
    return paths[:max_files]

def make_dino_tf(sz=224):
    from torchvision import transforms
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
    ap.add_argument("--images", required=True, help="folder of images (recursively scanned)")
    ap.add_argument("--query", required=True)
    ap.add_argument("--out", default="viz_t2i_grid.png")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-images", type=int, default=1000)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--cols", type=int, default=4)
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

    dino = AutoModel.from_pretrained(dino_id, trust_remote_code=True, token=os.getenv("HF_TOKEN")).to(dev).eval() ## rmb to export your HF_token here
    tf = make_dino_tf(sz)
    adapter = Adapter(in_dim, out_dim, width=width).to(dev).eval()
    adapter.load_state_dict(state, strict=True)

    files = list_images(args.images, max_files=args.max_images)
    if len(files) == 0:
        raise SystemExit("No images found.")
    print(f"scoring {len(files)} images...")

    t = F.normalize(clip_model.encode_text(tokenizer([args.query]).to(dev)), dim=-1) 

    embs, keep = [], []
    # bs = 128
    bs = 256

    for i in tqdm(range(0, len(files), bs)):
        chunk = files[i:i+bs]
        ims = []
        for p in chunk:
            try:
                ims.append(tf(Image.open(p).convert("RGB")))
                keep.append(p)
            except:
                pass

        if not ims: 
            continue

        px = torch.stack(ims, 0).to(dev)
        out = dino(pixel_values=px, return_dict=True)
        pooler_output = getattr(out, "pooler_output", None)

        if pooler_output is not None:
            z = out.pooler_output
        else:
            z = out.last_hidden_state[:, 0]

        e = F.normalize(adapter(z), dim=-1).float().cpu()
        embs.append(e)
    img_embs = torch.cat(embs, 0)

    # print(f"kept {img_embs.size(0)} images after io")

    sims = (img_embs @ t.squeeze(0).cpu())
    top = torch.topk(sims, k=min(args.topk, sims.numel())).indices
    top = top.tolist()

    top_paths = []
    for i in top:
        top_paths.append(keep[i])

    top_scores = []
    for i in top:
        top_scores.append(float(sims[i]))

    cols = max(1, args.cols)
    rows = int(math.ceil(len(top_paths) / cols))
    cell = 256
    pad = 8
    W = cols * cell + (cols+1) * pad
    H = rows * cell + (rows+1) * pad + 40
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
        font_b = ImageFont.truetype("DejaVuSans.ttf", 20)
    except:
        font = ImageFont.load_default(); font_b = font

    draw.text((pad, pad), f'Query: "{args.query}"', fill=(0,0,0), font=font_b)

    y0 = pad + 30
    for idx, (p, sc) in enumerate(zip(top_paths, top_scores)):
        r = idx // cols; c = idx % cols
        x = pad + c*(cell + pad)
        y = y0 + r*(cell + pad)
        im = Image.open(p).convert("RGB")
        im = im.resize((cell, cell))
        canvas.paste(im, (x,y))
        draw.rectangle([x , y, x + cell, y + 22], fill=(0, 0, 0, 40))
        draw.text((x+6,y+3), f"#{idx+1}  {sc:+.3f}", fill=(255, 255, 255), font=font)

    canvas.save(args.out)
    print(f"saved {args.out}")

if __name__ == "__main__":
    main()
