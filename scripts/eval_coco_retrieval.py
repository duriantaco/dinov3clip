# eval_coco_retrieval.py
import os, json, argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

import open_clip
from transformers import AutoModel
from collections import defaultdict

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
    def forward(self, x): return self.net(x)

def get_first_element(item):
        return item[0]

def load_coco(val_images_dir, captions_json, max_images=5000):
    j = json.load(open(captions_json, "r"))

    id2file = {}
    for image in j["images"]:
        id2file[image["id"]] = image["file_name"]

    ann = j["annotations"]

    valid = []
    for im_id, fn in id2file.items():
        p = os.path.join(val_images_dir, fn)
        if os.path.exists(p):
            valid.append((im_id, p))

    valid.sort(key=get_first_element)

    if max_images > 0:
        valid = valid[:max_images]

    kept_image_ids = set()
    for img_id, _ in valid:
        kept_image_ids.add(img_id)

    image_paths = [path for _, path in valid]
    image_id_to_index = {}
    for index, (img_id, _) in enumerate(valid):
        image_id_to_index[img_id] = index

    captions = []
    caption_to_image_map = []

    for ann_entry in ann:
        img_id = ann_entry["image_id"]
        if img_id in kept_image_ids:
            captions.append(ann_entry["caption"])
            caption_to_image_map.append(image_id_to_index[img_id])

    return image_paths, captions, caption_to_image_map

def make_dino_transform(sz=224):
    return transforms.Compose([
        transforms.Resize((sz, sz), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ])

@torch.no_grad()
def embed_images(img_paths, dino_id, adapter, device, sz=224, batch=128):
    dino = AutoModel.from_pretrained(
        dino_id, token=os.getenv("HF_TOKEN"), trust_remote_code=True
    ).to(device).eval()

    tf = make_dino_transform(sz)
    embs = []

    for i in tqdm(range(0, len(img_paths), batch)):
        batch_paths = img_paths[i:i+batch]
        
        batch_images = []
        for path in batch_paths:
            img = Image.open(path).convert("RGB")
            batch_images.append(tf(img))
        
        pixel_values = torch.stack(batch_images, 0).to(device)
        
        dino_output = dino(pixel_values=pixel_values, return_dict=True)
        
        if hasattr(dino_output, "pooler_output") and dino_output.pooler_output is not None:
            features = dino_output.pooler_output
        else:
            features = dino_output.last_hidden_state[:, 0]
        
        adapted_features = adapter(features)
        normalized_embeddings = F.normalize(adapted_features, dim=-1).float().cpu()
    
        embs.append(normalized_embeddings)

    return torch.cat(embs, 0)

@torch.no_grad()
def embed_texts(texts, clip_model, tokenizer, device, batch=1024):
    embs = []
    for i in tqdm(range(0, len(texts), batch), desc="embed texts"):
        toks = tokenizer(texts[i:i+batch]).to(device)
        t = F.normalize(clip_model.encode_text(toks), dim=-1).float().cpu()
        embs.append(t)
    return torch.cat(embs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-images", required=True, help="path to COCO val2017 directory (with JPGs)")
    ap.add_argument("--captions-json", required=True, help="path to captions_val2017.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-images", type=int, default=5000)
    ap.add_argument("--img-batch", type=int, default=128)
    ap.add_argument("--txt-batch", type=int, default=1024)
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    in_dim = ckpt["in_dim"]
    clip_dim = ckpt["clip_dim"]
    dino_id = ckpt["dino_model_id"]
    dino_sz = ckpt.get("dino_force_size", 224)
    clip_name = ckpt["clip_model"]
    clip_pre = ckpt["clip_pretrained"]

    clip_model, _, _ = open_clip.create_model_and_transforms(
        clip_name, pretrained=clip_pre, device=dev
    )
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(clip_name)

    # print("file:", __file__)
    # print("ckpt:", args.ckpt)

    state = ckpt["adapter"]
    has_wide = ("net.2.weight" in state)
    if has_wide:
        inferred_width = state["net.0.weight"].shape[0]
    else:
        inferred_width = 0
    
    # print("inferred width:", inferred_width)
    # print("in_dim, clip_dim:", in_dim, clip_dim)

    # print(f"Adapter config - Width: {inferred_width}, Wide mode: {has_wide}")

    adapter = Adapter(in_dim, clip_dim, width=inferred_width).to(dev).eval()
    adapter.load_state_dict(state, strict=True)

    img_paths, caps_text, caps_img_idx = load_coco(
        args.val_images, args.captions_json, max_images=args.max_images
    )

    img_embs = embed_images(img_paths, dino_id, adapter, dev, sz=dino_sz, batch=args.img_batch)
    txt_embs = embed_texts(caps_text, clip_model, tokenizer, dev, batch=args.txt_batch)

    img2caps = defaultdict(list)
    for cap_idx, img_idx in enumerate(caps_img_idx):
        img2caps[img_idx].append(cap_idx)
    ground_truth_captions = []
    for i in range(len(img_paths)):
        captions_for_image = img2caps[i]
        ground_truth_captions.append(set(captions_for_image))

    k_values = (1,5,10)
    topk = max(k_values)

    image_to_text_hits = {}
    for k in k_values:
        image_to_text_hits[k] = 0

    txt_T = txt_embs.t()
    for i in tqdm(range(0, img_embs.size(0), 256)):
        sims = torch.matmul(img_embs[i:i+256], txt_T)
        top = torch.topk(sims, k=topk, dim=1).indices 
        for r, img_idx in enumerate(range(i, min(i+256, img_embs.size(0)))):
            top_row = top[r].tolist()
            gt = ground_truth_captions[img_idx]
            for k in k_values:
                found_match = False
                for t in top_row[:k]:
                    if t in gt:
                        found_match = True
                        break

                if found_match:
                    image_to_text_hits[k] += 1

    text_to_image_hits = {}
    for k in k_values:
        text_to_image_hits[k] = 0

    img_T = img_embs.t()
    for j in tqdm(range(0, txt_embs.size(0), 2048)):
        sims = torch.matmul(txt_embs[j:j+2048], img_T)
        top = torch.topk(sims, k=topk, dim=1).indices

        for r, cap_idx in enumerate(range(j, min(j+2048, txt_embs.size(0)))):
            top_row = top[r].tolist()
            gt_img = caps_img_idx[cap_idx]

            for k in k_values:
                if gt_img in top_row[:k]:
                    text_to_image_hits[k] += 1

    N = len(img_paths)
    M = len(caps_text)
    i2t = {f"i2t_R@{k}": 100.0 * image_to_text_hits[k] / N for k in k_values}
    t2i = {f"t2i_R@{k}": 100.0 * text_to_image_hits[k] / M for k in k_values}

    for k in k_values:
        print(f"image→text R@{k}: {i2t[f'i2t_R@{k}']:.2f}")
    for k in k_values:
        print(f"text→image R@{k}: {t2i[f't2i_R@{k}']:.2f}")

    mean_r1 = 0.5 * (i2t["i2t_R@1"] + t2i["t2i_R@1"])
    print(f"Mean R@1: {mean_r1:.2f}")


if __name__ == "__main__":
    main()
