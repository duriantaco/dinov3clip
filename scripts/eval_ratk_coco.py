import os, json, argparse
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
import open_clip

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

@torch.no_grad()
def embed_images(paths, preprocess, clip_model, dev, batch= 256):
    embs = []
    for i in tqdm(range(0, len(paths), batch)):
        start_idx = i
        end_idx = i + batch
        batch_paths = paths[start_idx:end_idx]

        processed_images = []
        for path in batch_paths:
            img = Image.open(path).convert("RGB")
            processed_img = preprocess(img)
            processed_images.append(processed_img)

        px = torch.stack(processed_images, 0).to(dev)
        e = F.normalize(clip_model.encode_image(px), dim=-1).float().cpu()
        embs.append(e)
    return torch.cat(embs, 0)

@torch.no_grad()
def embed_texts(texts, tokenizer, clip_model, dev, batch=1024):
    embs = []
    for i in tqdm(range(0, len(texts), batch), desc="embed texts"):
        toks = tokenizer(texts[i:i+batch]).to(dev)
        t = F.normalize(clip_model.encode_text(toks), dim=-1).float().cpu()
        embs.append(t)
    return torch.cat(embs, 0)

def recall_at_k(top_predictions, ground_truth, k_values=(1, 5, 10)):

    results = {}
    num_samples = len(top_predictions)
    
    if isinstance(ground_truth[0], set):
        for k in k_values:
            hits = 0
            for sample_idx in range(num_samples):
                predicted_top_k = top_predictions[sample_idx][:k]
                correct_answers = ground_truth[sample_idx]

                found_match = False
                for pred in predicted_top_k:
                    if pred in correct_answers:
                        found_match = True
                        break

                if found_match:
                    hits += 1

            results[f"R@{k}"] = 100.0 * hits / num_samples
    
    else:
        for k in k_values:
            hits = 0
            for sample_idx in range(num_samples):
                predicted_top_k = top_predictions[sample_idx][:k]
                correct_answer = ground_truth[sample_idx]
                if correct_answer in predicted_top_k:
                    hits += 1
            results[f"R@{k}"] = 100.0 * hits / num_samples
    
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="open_clip model name, e.g. 'ViT-L-14'")
    ap.add_argument("--pretrained", required=True, help="pretrained tag, e.g. 'openai' or a LAION tag")
    ap.add_argument("--val-images", required=True)
    ap.add_argument("--captions-json", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-images", type=int, default=5000)
    ap.add_argument("--img-batch", type=int, default=256)
    ap.add_argument("--txt-batch", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")

    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=dev
    )
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(args.model)

    img_paths, caps_text, caps_img_idx = load_coco(args.val_images, args.captions_json, max_images=args.max_images)
    print(f"Running eval on {args.model} ({args.pretrained})")
    print(f"Dataset.. {len(img_paths)} images, {len(caps_text)} captions")

    img_embs = embed_images(img_paths, preprocess, clip_model, dev, batch=args.img_batch)
    txt_embs = embed_texts(caps_text, tokenizer, clip_model, dev, batch=args.txt_batch)

    img2caps = defaultdict(list)
    for cap_idx, img_idx in enumerate(caps_img_idx):
        img2caps[img_idx].append(cap_idx)

    ground_truth_captions = []
    for img_index in range(len(img_paths)):
        captions_for_image = img2caps[img_index]
        ground_truth_captions.append(set(captions_for_image))

    i2t_topidx = []
    txt_T = txt_embs.t()

    for i in tqdm(range(0, img_embs.size(0), 256), desc="i2t sims"):
        sims = torch.matmul(img_embs[i:i+256], txt_T)
        i2t_topidx.extend(torch.topk(sims, k=args.topk, dim=1).indices.tolist())

    i2t = recall_at_k(i2t_topidx, ground_truth_captions, ks=(1,5,10))

    t2i_topidx = []
    img_T = img_embs.t()

    for j in tqdm(range(0, txt_embs.size(0), 2048), desc="t2i sims"):
        sims = torch.matmul(txt_embs[j:j+2048], img_T)
        t2i_topidx.extend(torch.topk(sims, k=args.topk, dim=1).indices.tolist())

    t2i = recall_at_k(t2i_topidx, caps_img_idx, ks=(1,5,10))

    print(f"image -> text: R@1 {i2t['R@1']:.2f}  R@5 {i2t['R@5']:.2f}  R@10 {i2t['R@10']:.2f}")
    print(f"text -> image: R@1 {t2i['R@1']:.2f}  R@5 {t2i['R@5']:.2f}  R@10 {t2i['R@10']:.2f}")
    
    mean_r1 = 0.5*(i2t['R@1'] + t2i['R@1'])
    print(f"Mean R@1: {mean_r1:.2f}")

if __name__ == "__main__":
    main()