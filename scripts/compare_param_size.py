import os, argparse
import torch
import torch.nn as nn
from transformers import AutoModel
import open_clip

def human(n_bytes):
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    i = 0
    x = float(n_bytes)
    while x >= 1024 and i < len(units)-1:
        x /= 1024.0
        i += 1
    return f"{x:.1f}{units[i]}"

def count_params(m):
    return sum(p.numel() for p in m.parameters())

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

def try_load_dino_params(dino_id, hf_token):
    try:
        m = AutoModel.from_pretrained(dino_id, token=hf_token, trust_remote_code=True)
        n = count_params(m)
        return n, None
    
    except Exception as e:
        return None 

def size_row(label, n_params, note =""):

    if n_params is None:
        return [label, "N/A", "N/A", "N/A", note]
    
    fp32 = n_params * 4
    fp16 = n_params * 2

    return [label, f"{n_params/1e6:.2f}M", human(fp32), human(fp16), note]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="adapter checkpoint (.pt)")
    ap.add_argument("--dino-id", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    ap.add_argument("--hf-token", default=os.getenv("HF_TOKEN"))
    ap.add_argument("--competitors", nargs="*", default=[
        "ViT-L-14:laion2b_s32b_b82k:OpenCLIP L/14 (laion2b)",
        "ViT-L-14:openai:CLIP L/14 (openai)",
        "ViT-H-14:laion2b_s32b_b79k:OpenCLIP H/14 (laion2b)",
        "ViT-B-16:laion2b_s34b_b88k:OpenCLIP B/16 (laion2b)",
        "ViT-B-16-SigLIP-384:webli:SigLIP B/16-384 (webli)",
        "EVA02-L-14:merged2b_s4b_b131k:EVA02 L/14",
        "MobileCLIP-B:datacompdr_lt:MobileCLIP-B",
    ], help="list of model triples model:pretrained:label")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    in_dim = ckpt["in_dim"]
    out_dim = ckpt["clip_dim"]
    width = ckpt.get("config", {}).get("adapter_width", 0)

    adapter = Adapter(in_dim, out_dim, width=width)
    adapter.load_state_dict(ckpt["adapter"], strict=True)
    n_adapter = count_params(adapter)

    n_dino, dino_err = try_load_dino_params(args.dino_id, args.hf_token)

    rows = []
    rows.append(["=== OUR COMPONENTS ===", "", "", "", ""])
    rows.append(size_row("Adapter (ours)", n_adapter, f"width={width}"))
    rows.append(size_row(f"DINOv3 image tower ({args.dino_id})", n_dino, dino_err))

    rows.append(["=== CLIP TEXT towers (for our pipeline) ===", "", "", "", ""])
    for triple in args.competitors:
        try:
            model_name, pretrained, label = triple.split(":")

        except ValueError:
            print(f"Bad --competitors item: {triple} (expected model:pretrained:label)")
            continue

        try:
            clip = open_clip.create_model(model_name, pretrained=None, device="cpu")

        except Exception:
            clip, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device="cpu")

        n_total = count_params(clip)
        n_img   = count_params(clip.visual) if hasattr(clip, "visual") else 0
        n_text  = n_total - n_img

        rows.append(size_row(f"{label} - TEXT ONLY", n_text))

    rows.append(["=== COMPETITOR MODELS ===", "", "", "", ""])
    for triple in args.competitors:
        model_name, pretrained, label = triple.split(":")
        try:
            clip = open_clip.create_model(model_name, pretrained=None, device="cpu")
        except Exception:
            clip, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device="cpu")
        n_total = count_params(clip)

        if hasattr(clip, "visual"):
            n_img = count_params(clip.visual)
        else:
            n_img = 0

        n_text = n_total - n_img
        rows.append(size_row(f"{label} - IMAGE", n_img))
        rows.append(size_row(f"{label} - TEXT",  n_text))
        rows.append(size_row(f"{label} - TOTAL", n_total))

    rows.append(["=== PIPELINE TOTALS ===", "", "", "", ""])
    for triple in args.competitors:
        model_name, pretrained, label = triple.split(":")
        try:
            clip = open_clip.create_model(model_name, pretrained=None, device="cpu")
        except Exception:
            clip, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device="cpu")
        n_total = count_params(clip)
        
        if hasattr(clip, "visual"):
            n_img = count_params(clip.visual)
        else:
            n_img = 0
        n_text = n_total - n_img

        if n_dino is not None:
            ours_total = n_dino + n_adapter + n_text
        else:
            ours_total = None

        rows.append(size_row(f"OURS (DINO + Adapter + {label} TEXT)", ours_total))
        rows.append(size_row(f"BASELINE (Full {label})", n_total))
        rows.append(["", "", "", "", ""])

    w = [52, 12, 12, 12, 40]
    header = ["Component", "Params", "fp32", "fp16", "Note/Err"]

    def line(cols):
        formatted_cols = []
        for i, c in enumerate(cols):
            col_str = str(c)
            padded_col = col_str.ljust(w[i])
            formatted_cols.append(padded_col)
        return "  ".join(formatted_cols)

    print(line(header))
    separator_row = []
    for h in header:
        dashes = "-" * len(h)
        separator_row.append(dashes)
    print(line(separator_row))

    for r in rows:
        print(line(r))

if __name__ == "__main__":
    main()
