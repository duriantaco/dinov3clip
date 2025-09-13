import argparse, json, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from torch import nn
import open_clip
from transformers import AutoModel
from subprocess import call

def _device(name):
    return torch.device("cuda") if (name == "cuda" and torch.cuda.is_available()) else torch.device("cpu")

def _tf(size):
    return transforms.Compose([
        transforms.Resize((size, size), antialias= True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

def _font(h):
    try: 
        return ImageFont.truetype("DejaVuSans.ttf", max(14, int(h * 0.035)))
    except Exception:
        return ImageFont.load_default()

def _overlay(img, lines, out_path):
    img = img.convert("RGBA")
    d = ImageDraw.Draw(img)
    font = _font(img.height)
    pad, stroke = 8, 2
    text_widths = []

    for t in lines:
        bbox = d.textbbox((0, 0), t, font=font, stroke_width=stroke)
        text_width = bbox[2]
        text_widths.append(text_width)
        max_text_width = max(text_widths)
        w = max_text_width + 2 * pad

    text_heights = []

    for t in lines:
        bbox = d.textbbox((0, 0), t, font= font, stroke_width= stroke)
        text_height = bbox[3]
        text_heights.append(text_height)
        total_text_height = sum(text_heights)
        num_lines = len(lines)
        h = total_text_height + (num_lines + 1) * pad

    bg = Image.new("RGBA", (w, h), (0, 0, 0, 160))
    img.alpha_composite(bg, (pad, pad))
    y = pad * 2

    for t in lines:
        d.text((pad * 2, y), t, font=font, fill=(255, 255, 255, 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
        y += d.textbbox((0, 0), t, font= font, stroke_width= stroke)[3] + pad

    img.convert("RGB").save(out_path)

class Adapter(nn.Module):
    def __init__(self, in_dim, out_dim, width= 0):

        super().__init__()
        if width and width > 0:

            self.net = nn.Sequential(nn.Linear(in_dim, width), 
                                     nn.GELU(),
                                     nn.Linear(width, out_dim), 
                                     nn.LayerNorm(out_dim))
        else:
            self.net = nn.Sequential(nn.Linear(in_dim, out_dim), 
                                     nn.LayerNorm(out_dim))
            
    def forward(self, x): 
        return self.net(x)

def _load(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    in_dim, clip_dim = ckpt["in_dim"], ckpt["clip_dim"]
    dino_id = ckpt["dino_model_id"]
    dino_size = ckpt.get("dino_force_size", 224)
    clip_name = ckpt["clip_model"]
    clip_pre = ckpt["clip_pretrained"]
    width = ckpt.get("config", {}).get("adapter_width", 0)

    clip_model, _, _ = open_clip.create_model_and_transforms(clip_name, pretrained= clip_pre, device= device)
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(clip_name)

    dino = AutoModel.from_pretrained(dino_id, trust_remote_code=True).to(device).eval()

    adapter = Adapter(in_dim, clip_dim, width=width)
    adapter.load_state_dict(ckpt["adapter"])
    adapter.to(device).eval()
    return dino, dino_size, clip_model, tokenizer, adapter

@torch.no_grad()
def _encode_image(dino, adapter, pil_img, size, device):
    px = _tf(size)(pil_img).unsqueeze(0).to(device)
    out = dino(pixel_values=px, return_dict= True)
    pooler_output = getattr(out, "pooler_output", None)

    if pooler_output is not None:
        pooled = out.pooler_output
    else:
        pooled = out.last_hidden_state[:, 0]

    return F.normalize(adapter(pooled), dim=-1)

@torch.no_grad()
def _encode_text(model, tok, texts, device):
    t = tok(texts).to(device)
    return F.normalize(model.encode_text(t), dim=-1)

TEMPLATES = [
    "a photo of a {}", "a photo of the {}", "a close-up of a {}", "{}",
    "a small {}", "a large {}", "a clean photo of a {}", "a dark photo of a {}"
]
@torch.no_grad()
def _encode_labels_with_templates(labels, model, tok, device):
    embs = []
    for lab in labels:
        prompts = []
        for tpl in TEMPLATES:
            prompt = tpl.format(lab)
            prompts.append(prompt)

        t = tok(prompts).to(device)
        e = model.encode_text(t)
        e = F.normalize(e, dim=-1).mean(dim=0, keepdim=True)
        embs.append(e)
        
    return F.normalize(torch.cat(embs, dim= 0), dim=-1)

def _default_vocab():
    return ["person", "man", "woman", "child", "car", "truck", "bus", "bicycle", "motorcycle",
            "road", "sidewalk", "building", "house", "window", "door", "tree", "grass", "sky",
            "traffic sign", "traffic light", "bench", "bridge", "river", "boat",
            "dog", "cat", "bird", "horse", "cow", "sheep", "table", "chair", "sofa", "bed","tv",
            "laptop", "cell phone", "bottle", "cup", "bowl", "plate", "fork", "knife", "spoon", "oven",
            "stove", "sink", "refrigerator", "microwave", "backpack", "umbrella", "handbag", "suitcase",
            "hat", "shoe", "clock", "book", "plant", "flower"]

def cmd_infer(ckpt, image, texts, device= "cuda", out= None, topk= 3, softmax= False, temp= 1.0):
    dev = _device(device)
    dino, size, clip_model, tokenizer, adapter = _load(ckpt, dev)
    img = Image.open(image).convert("RGB")
    img_emb = _encode_image(dino, adapter, img, size, dev)
    txt_emb = _encode_text(clip_model, tokenizer, texts, dev)

    sims = (img_emb @ txt_emb.t()).squeeze(0)

    if softmax:
        temperature = max(temp, 1e-6)
        disp = torch.softmax(sims / temperature, dim=0)
    else:
        disp = sims

    sorted_indices = sims.argsort(descending=True)
    order = sorted_indices.tolist()
    num_results = max(1, topk)
    order = order[:num_results]

    lines = []
    for i, j in enumerate(order):
        rank = i + 1
        text = texts[j]
        score = disp[j].item()
        line = f"{rank}. {text}  ({score:.3f})"
        lines.append(line)

    print("\n".join(lines))
    if out: _overlay(img, lines, out)

def cmd_label(ckpt, image, device= "cuda", classes_file= None, texts= None,
              out= None, topk= 3, softmax= False, temp= 1.0, min_score= 0.0):
    dev = _device(device)

    dino, size, clip_model, tokenizer, adapter = _load(ckpt, dev)

    if classes_file:
        file_content = Path(classes_file).read_text()
        all_lines = file_content.splitlines()

        labels = []

        for line in all_lines:
            stripped_line = line.strip()
            if stripped_line:
                labels.append(stripped_line)

    elif texts:      
        labels = texts

    else:            
        labels = _default_vocab()

    img = Image.open(image).convert("RGB")
    img_emb = _encode_image(dino, adapter, img, size, dev)
    txt_emb = _encode_labels_with_templates(labels, clip_model, tokenizer, dev)
    sims = (img_emb @ txt_emb.t()).squeeze(0)

    if softmax:
        temperature = max(temp, 1e-6)
        disp = torch.softmax(sims / temperature, dim=0)
    else:
        disp = sims

    idx = torch.nonzero(disp >= min_score, as_tuple= False).squeeze(1)
    
    if idx.numel() == 0: 
        idx = torch.arange(disp.numel(), device= disp.device)

    num_results = min(topk, idx.numel())
    top_indices_within_idx = disp[idx].topk(k= num_results).indices
    sel = idx[top_indices_within_idx].tolist()

    lines = []
    for i, j in enumerate(sel):
        rank = i + 1
        label = labels[j]
        score = disp[j].item()
        line = f"{rank}. {label}  ({score:.3f})"
        lines.append(line)

    print("\n".join(lines))

    if out: 
        _overlay(img, lines, out)

def cmd_eval_coco(ckpt, val_images, captions_json, device= "cuda", max_images= 5000):
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "eval_coco_retrieval.py"
    cmd = ["python", str(script),
           "--ckpt", ckpt,
           "--val-images", val_images,
           "--captions-json", captions_json,
           "--device", device,
           "--max-images", str(max_images)]
    
    print(">>", " ".join(cmd))
    raise SystemExit(call(cmd))
