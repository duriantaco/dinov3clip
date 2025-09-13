import os, math, json, random, csv
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

import open_clip
from transformers import AutoModel

def gpu_check():
    import torch
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU count:", torch.cuda.device_count())
        i = torch.cuda.current_device()
        print("Current GPU:", torch.cuda.get_device_name(i))
        x = torch.randn(512, 512, device="cuda")
        y = (x @ x.t()).sum().item()
        print("CUDA compute: OK")
    else:
        print("Running on CPU")

@dataclass
class Cfg:
    coco_train_images = "/data_1/coco_data/images/train2017"
    coco_train_captions_json = "/data_1/coco_data/annotations/captions_train2017.json"

    coco_val_images = "/data_1/coco_data/images/val2017"
    coco_val_captions_json = "/data_1/coco_data/annotations/captions_val2017.json"
    max_train_images= -1
    max_val_images = 1000 

    unlabeled_roots = [
        "/data_1/camvid/data/camvid/CamVid_RGB", 
    ]
    use_unlabeled = True 
    unlabeled_batch_ratio = 0.5

    clip_model= "ViT-L-14"
    clip_pretrained = "laion2b_s32b_b82k"
    dino_model_id = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    dino_force_size = 224
    adapter_width = 2048
    ckpt_in = "checkpoints/adapter.pt"  
    device = "cuda" 

    epochs = 20
    batch_size = 256
    workers = 24
    prefetch = 4
    lr = 1e-3
    weight_decay = 1e-4
    warmup_ratio = 0.05
    grad_clip = 1.0
    seed = 1337

    loss_type = "nce"
    lambda_caption = 1.0
    lambda_distill_paired = 0.1
    lambda_distill_unlabeled = 0.1  
    multi_positive = False
    max_caps_per_img = 2 

    out_dir = "checkpoints_pairs"
    csv_log = "checkpoints_pairs/train_log.csv"
    log_every = 100
    eval_every = 2000 
    quick_eval_batch_img = 256
    quick_eval_batch_txt = 2048

CFG = Cfg()

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def _seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def make_dino_tf(sz=224):
    return transforms.Compose([
        transforms.Resize((sz, sz), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

def load_coco_pairs(images_dir, captions_json, max_images= -1):
    with open(captions_json, "r") as f:
        data = json.load(f)
    
    id_to_filename = {}

    for image_info in data["images"]:
        id_to_filename[image_info["id"]] = image_info["file_name"]
    
    captions_by_image = defaultdict(list)
    for annotation in data["annotations"]:
        image_id = annotation["image_id"]
        caption = annotation["caption"]
        captions_by_image[image_id].append(caption)
    
    pairs = []

    for image_id, filename in id_to_filename.items():
        image_path = os.path.join(images_dir, filename)
        captions = captions_by_image[image_id]
        
        if os.path.exists(image_path) and len(captions) > 0:
            pairs.append((image_path, captions))
    
    pairs.sort()
    
    if max_images > 0:
        pairs = pairs[:max_images]
    
    return pairs

def list_unlabeled_images(roots):
    if not roots: 
        return []
    
    out = []
    for r in roots:
        if not r: 
            continue

        r = Path(r)
        if not r.exists(): 
            continue

        for p in r.rglob("*"):
            if p.suffix.lower() in IMG_EXTS:
                out.append(str(p))

    random.shuffle(out)
    return out

class PairedDataset(Dataset):
    def __init__(self, items, clip_preprocess, dino_tf, multi_pos= False, max_caps_per_img= 2):
        self.items = items
        self.clip_preprocess = clip_preprocess
        self.dino_tf = dino_tf
        self.multi_pos = multi_pos
        self.max_caps_per_img = max_caps_per_img
        
        if not self.multi_pos:
            self.view = []
            for image_path, captions in self.items:
                self.view.append((image_path, None))
        else:
            self.view = []
            for image_path, captions in self.items:
                num_caps = min(self.max_caps_per_img, len(captions))
                for cap_index in range(num_caps):
                    self.view.append((image_path, cap_index))
        
        self._caps = {}
        for image_path, captions in self.items:
            self._caps[image_path] = captions

    def __len__(self): 
        return len(self.view)

    def __getitem__(self, i):
        image_path, caption_index = self.view[i]
        
        image = Image.open(image_path).convert("RGB")
        clip_image = self.clip_preprocess(image)
        dino_image = self.dino_tf(image)
        
        captions = self._caps[image_path]
        if caption_index is None:
            text = random.choice(captions)
        else:
            text = captions[caption_index]
        
        return clip_image, dino_image, text, image_path

class UnlabeledDataset(Dataset):
    def __init__(self, paths, clip_preprocess, dino_tf):
        self.paths = paths
        self.clip_preprocess = clip_preprocess
        self.dino_tf = dino_tf

    def __len__(self): 
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        img = Image.open(p).convert("RGB")
        return self.clip_preprocess(img), self.dino_tf(img), p

def make_paired_loader(items, clip_preprocess, dino_tf, batch, workers, prefetch, multi_pos, max_caps_per_img):
    dataset = PairedDataset(items, clip_preprocess, dino_tf, multi_pos, max_caps_per_img)
    
    def collate_batch(batch_items):
        clip_images = []
        dino_images = []
        texts = []
        paths = []
        
        for clip_img, dino_img, text, path in batch_items:
            clip_images.append(clip_img)
            dino_images.append(dino_img)
            texts.append(text)
            paths.append(path)
        
        clip_batch = torch.stack(clip_images, dim=0)
        dino_batch = torch.stack(dino_images, dim=0)
        
        return clip_batch, dino_batch, texts, paths
    
    loader = DataLoader(
        dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(workers > 0),
        prefetch_factor=prefetch,
        collate_fn=collate_batch
    )
    
    return loader

def make_unl_loader(paths, clip_preprocess, dino_tf, batch, workers, prefetch):
    if len(paths) == 0: 
        return None
    
    ds = UnlabeledDataset(paths, clip_preprocess, dino_tf)

    def collate(batch):
        clip_imgs, dino_pxs, paths = zip(*batch)
        return torch.stack(clip_imgs,0), torch.stack(dino_pxs,0), list(paths)
    
    return DataLoader(
        ds, batch_size=batch, shuffle=True, num_workers= workers, pin_memory= True,
        drop_last= True, persistent_workers=(workers>0), prefetch_factor= prefetch, collate_fn= collate
    )

class DinoHF(nn.Module):
    def __init__(self, model_id, hf_token= None, device= "cuda"):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_id, token= hf_token, trust_remote_code= True)
        self.model.to(device).eval().requires_grad_(False)
        self.hidden = getattr(self.model.config, "hidden_size", None)

    @torch.no_grad()
    def forward(self, pixel_values):
        out = self.model(pixel_values=pixel_values, return_dict=True)
        if getattr(out, "pooler_output", None) is not None:
            return out.pooler_output
        return out.last_hidden_state[:,0]

class Adapter(nn.Module):
    def __init__(self, in_dim, out_dim, width= 2048):
        super().__init__()
        if width and width > 0:
            self.net = nn.Sequential(
                nn.Linear(in_dim, width), 
                nn.GELU(),
                nn.Linear(width, out_dim), 
                nn.LayerNorm(out_dim),
            )
        else:
            self.net = nn.Sequential(nn.Linear(in_dim, out_dim), 
                                     nn.LayerNorm(out_dim))
            
        self._logit_scale = nn.Parameter(torch.tensor(4.6052))

    @property
    def logit_scale(self): 
        return self._logit_scale
    
    def forward(self, x): 
        return self.net(x)

@torch.no_grad()
def encode_clip_img(clip_model, x):
    e = clip_model.encode_image(x)
    return F.normalize(e, dim=-1)

@torch.no_grad()
def quick_eval(img_paths, caps_text, caps_img_idx,
               dino, adapter, clip_model, tokenizer, device,
               dino_size, img_batch= 256, txt_batch= 2048):
    
    transform = make_dino_tf(dino_size)
    
    image_embeddings = []
    for start_idx in range(0, len(img_paths), img_batch):
        end_idx = start_idx + img_batch
        batch_paths = img_paths[start_idx:end_idx]
        
        batch_images = []
        for path in batch_paths:
            image = Image.open(path).convert("RGB")
            transformed = transform(image)
            batch_images.append(transformed)
        
        pixel_batch = torch.stack(batch_images, dim=0).to(device)
        
        dino_features = dino(pixel_batch)
        adapted_features = adapter(dino_features)
        normalized_embeddings = F.normalize(adapted_features, dim=-1)
        cpu_embeddings = normalized_embeddings.float().cpu()
        image_embeddings.append(cpu_embeddings)
    
    image_embeddings = torch.cat(image_embeddings, dim=0)
    
    text_embeddings = []
    for start_idx in range(0, len(caps_text), txt_batch):
        end_idx = start_idx + txt_batch
        batch_texts = caps_text[start_idx:end_idx]
        
        tokens = tokenizer(batch_texts).to(device)
        clip_embeddings = clip_model.encode_text(tokens)
        normalized_embeddings = F.normalize(clip_embeddings, dim=-1)
        cpu_embeddings = normalized_embeddings.float().cpu()
        text_embeddings.append(cpu_embeddings)
    
    text_embeddings = torch.cat(text_embeddings, dim=0)
    
    image_to_captions = defaultdict(list)
    for caption_idx, image_idx in enumerate(caps_img_idx):
        image_to_captions[image_idx].append(caption_idx)
    
    ground_truth_captions = []
    for i in range(len(img_paths)):
        ground_truth_captions.append(set(image_to_captions[i]))
    
    recall_values = (1, 5, 10)
    max_k = max(recall_values)
    image_to_text_hits = {}

    for k in recall_values:
        image_to_text_hits[k] = 0
    
    text_embeddings_transposed = text_embeddings.t()
    
    for start_idx in range(0, image_embeddings.size(0), 256):
        end_idx = start_idx + 256
        batch_img_embs = image_embeddings[start_idx: end_idx]
        
        similarities = batch_img_embs @ text_embeddings_transposed
        top_indices = torch.topk(similarities, k= max_k, dim= 1).indices
        
        for batch_row, global_img_idx in enumerate(range(start_idx, min(end_idx, image_embeddings.size(0)))):
            ground_truth = ground_truth_captions[global_img_idx]
            predicted_indices = top_indices[batch_row].tolist()
            
            for k in recall_values:
                top_k_predictions = predicted_indices[:k]
                
                found_match = False
                for pred_idx in top_k_predictions:
                    if pred_idx in ground_truth:
                        found_match = True
                        break
    
    if found_match:
        image_to_text_hits[k] += 1

    text_to_image_hits = {}
    for k in recall_values:
        text_to_image_hits[k] = 0

    image_embeddings_transposed = image_embeddings.t()
    
    for start_idx in range(0, text_embeddings.size(0), 2048):
        end_idx = start_idx + 2048
        batch_text_embs = text_embeddings[start_idx: end_idx]
        
        similarities = batch_text_embs @ image_embeddings_transposed
        top_indices = torch.topk(similarities, k=max_k, dim=1).indices
        
        for batch_row, global_cap_idx in enumerate(range(start_idx, min(end_idx, text_embeddings.size(0)))):
            ground_truth_image = caps_img_idx[global_cap_idx]
            predicted_indices = top_indices[batch_row].tolist()
            
            for k in recall_values:
                top_k_predictions = predicted_indices[:k]
                if ground_truth_image in top_k_predictions:
                    text_to_image_hits[k] += 1
    
    num_images = len(img_paths)
    num_captions = len(caps_text)
    
    image_to_text_metrics = {}
    for k in recall_values:
        recall_percent = 100.0 * image_to_text_hits[k] / num_images
        image_to_text_metrics[f"i2t_R@{k}"] = recall_percent
    
    text_to_image_metrics = {}
    for k in recall_values:
        recall_percent = 100.0 * text_to_image_hits[k] / num_captions
        text_to_image_metrics[f"t2i_R@{k}"] = recall_percent
    
    mean_recall_at_1 = 0.5 * (image_to_text_metrics["i2t_R@1"] + text_to_image_metrics["t2i_R@1"])
    
    return image_to_text_metrics, text_to_image_metrics, mean_recall_at_1

def load_val_subset(val_images_dir, captions_json, max_images=1000):
    with open(captions_json, "r") as f:
        data = json.load(f)
    
    id_to_filename = {}
    for image_info in data["images"]:
        id_to_filename[image_info["id"]] = image_info["file_name"]
    
    valid_images = []
    for image_id, filename in id_to_filename.items():
        image_path = os.path.join(val_images_dir, filename)
        if os.path.exists(image_path):
            valid_images.append((image_id, image_path))
    
    valid_images.sort(key=lambda item: item[0])
    
    if max_images > 0:
        valid_images = valid_images[:max_images]
    
    valid_image_ids = set()
    image_paths = []
    image_id_to_index = {}
    
    for index, (image_id, path) in enumerate(valid_images):
        valid_image_ids.add(image_id)
        image_paths.append(path)
        image_id_to_index[image_id] = index
    
    caption_texts = []
    caption_image_indices = []
    
    for annotation in data["annotations"]:
        image_id = annotation["image_id"]
        if image_id in valid_image_ids:
            caption_texts.append(annotation["caption"])
            caption_image_indices.append(image_id_to_index[image_id])
    
    return image_paths, caption_texts, caption_image_indices

def train(cfg):
    gpu_check()
    _seed_all(cfg.seed)
    device = torch.device("cuda" if (cfg.device=="cuda" and torch.cuda.is_available()) else "cpu")

    clip_model, clip_tf, _ = open_clip.create_model_and_transforms(
        cfg.clip_model, pretrained=cfg.clip_pretrained, device=device
    )
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(cfg.clip_model)
    clip_dim = getattr(clip_model.visual, "output_dim", None)

    if clip_dim is None:
        with torch.no_grad():
            clip_dim = int(clip_model.encode_image(torch.zeros(1, 3, 224, 224, device=device)).shape[-1])

    dino = DinoHF(cfg.dino_model_id, hf_token=os.getenv("HF_TOKEN"), device=device)
    with torch.no_grad():
        in_dim = int(dino(torch.zeros(1, 3, cfg.dino_force_size, cfg.dino_force_size, device=device)).shape[-1])

    adapter = Adapter(in_dim, clip_dim, width=cfg.adapter_width).to(device)

    if cfg.ckpt_in and Path(cfg.ckpt_in).is_file():
        ckpt = torch.load(cfg.ckpt_in, map_location="cpu")
        state = ckpt["adapter"]
        has_wide = ("net.2.weight" in state)

        if has_wide:
            infer_w = state["net.0.weight"].shape[0]
        else:
            infer_w = 0

        if infer_w != cfg.adapter_width:
            adapter = Adapter(in_dim, clip_dim, width=infer_w).to(device)

        adapter.load_state_dict(state, strict=True)

    dino_tf = make_dino_tf(cfg.dino_force_size)
    paired_items = load_coco_pairs(cfg.coco_train_images, cfg.coco_train_captions_json, cfg.max_train_images)
    paired_loader = make_paired_loader( paired_items, clip_tf, dino_tf, cfg.batch_size, cfg.workers, cfg.prefetch,
        cfg.multi_positive, cfg.max_caps_per_img
    )

    unlabeled_paths = []
    if cfg.use_unlabeled:
        unlabeled_paths = list_unlabeled_images(cfg.unlabeled_roots)
        if len(unlabeled_paths) == 0:
            print("no unlabeled roots found")

    unlabeled_loader = None
    if cfg.use_unlabeled and len(unlabeled_paths) > 0:
        unlabeled_loader = make_unl_loader(
            unlabeled_paths, clip_tf, dino_tf, 
            cfg.batch_size, cfg.workers, cfg.prefetch
        )

    unlabeled_iterator = None
    if unlabeled_loader is not None:
        unlabeled_iterator = iter(unlabeled_loader)

    val_img_paths, val_caps_text, val_caps_img_idx = load_val_subset(
        cfg.coco_val_images, cfg.coco_val_captions_json, cfg.max_val_images
    )

    opt = torch.optim.AdamW(adapter.parameters(), lr= cfg.lr, weight_decay= cfg.weight_decay)
    total_steps = max(1, len(paired_loader) * cfg.epochs)
    warm = max(1, int(cfg.warmup_ratio * total_steps))

    def lr_lambda(step):
        if step < warm:
            warmup_progress = (step + 1) / warm
            return warmup_progress
        
        remaining_steps = total_steps - warm
        if remaining_steps <= 0:
            remaining_steps = 1
        
        cosine_progress = (step - warm) / remaining_steps
        cosine_progress = max(0.0, min(1.0, cosine_progress))
        
        return 0.5 * (1.0 + math.cos(math.pi * cosine_progress))
    
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    Path(cfg.out_dir).mkdir(parents= True, exist_ok= True)
    csv_path = Path(cfg.csv_log); csv_path.parent.mkdir(parents= True, exist_ok= True)
    csv_file = open(csv_path, "w", newline="")
    cw = csv.writer(csv_file)
    cw.writerow(["step", "epoch", "loss", "loss_distill_pair", "loss_caption", "loss_distill_unlab",
                 "temp", "lr", "i2t_R1", "t2i_R1"])

    step = 0
    for ep in range(1, cfg.epochs+1):
        adapter.train()
        pbar = tqdm(paired_loader, desc=f"epoch {ep}/{cfg.epochs}")
        for clip_img, dino_px, texts, _ in pbar:
            step += 1
            clip_img = clip_img.to(device, non_blocking=True)
            dino_px  = dino_px.to(device, non_blocking=True)

            tokens = tokenizer(texts).to(device)
            txt = F.normalize(clip_model.encode_text(tokens), dim=-1)

            teacher_img = encode_clip_img(clip_model, clip_img)

            with torch.no_grad():
                z = dino(dino_px)
            student = F.normalize(adapter(z), dim=-1)

            loss_distill_pair = (1.0 - (student * teacher_img).sum(-1)).mean()

            logit_scale = adapter.logit_scale.exp()
            logits_i2t = logit_scale * (student @ txt.t())
            logits_t2i = logit_scale * (txt @ student.t())

            if cfg.loss_type == "nce":
                labels = torch.arange(logits_i2t.size(0), device=device)
                loss_i2t = F.cross_entropy(logits_i2t, labels)
                loss_t2i = F.cross_entropy(logits_t2i, labels)
                loss_caption = 0.5*(loss_i2t + loss_t2i)

            else:
                targets = torch.zeros_like(logits_i2t)
                batch_size = targets.size(0)
                diagonal_indices = torch.arange(batch_size, device=device)
                targets[diagonal_indices, diagonal_indices] = 1.0

                loss_bce_i2t = F.binary_cross_entropy_with_logits(logits_i2t, targets)
                loss_bce_t2i = F.binary_cross_entropy_with_logits(logits_t2i, targets.t())
                loss_caption = 0.5 * (loss_bce_i2t + loss_bce_t2i)

            loss_distill_unlab = torch.tensor(0.0, device=device)

            if unlabeled_iterator is not None and random.random() < cfg.unlabeled_batch_ratio:
                try:
                    clip_u, dino_u, _ = next(unlabeled_iterator)
                except StopIteration:
                    unlabeled_iterator = iter(unlabeled_loader)
                    clip_u, dino_u, _ = next(unlabeled_iterator)

                clip_u = clip_u.to(device, non_blocking= True)
                dino_u = dino_u.to(device, non_blocking= True)
                timg_u = encode_clip_img(clip_model, clip_u)

                with torch.no_grad():
                    z_u = dino(dino_u)

                stud_u = F.normalize(adapter(z_u), dim=-1)
                loss_distill_unlab = (1.0 - (stud_u * timg_u).sum(-1)).mean()

            loss = cfg.lambda_caption*loss_caption + cfg.lambda_distill_paired * loss_distill_pair + cfg.lambda_distill_unlabeled * loss_distill_unlab

            opt.zero_grad(set_to_none= True)

            loss.backward()

            if cfg.grad_clip and cfg.grad_clip>0:
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), cfg.grad_clip)

            opt.step()
            sched.step()

            pbar.set_postfix(loss=f"{loss.item():.4f}", temp=f"{float(logit_scale.item()):.1f}")

            if step % cfg.log_every == 0:
                cw.writerow([step, ep, float(loss.item()),
                             float(loss_distill_pair.item()),
                             float(loss_caption.item()),
                             float(loss_distill_unlab.item()),
                             float(logit_scale.item()),
                             opt.param_groups[0]["lr"], "", ""])
                csv_file.flush()

            if cfg.eval_every and (step % cfg.eval_every == 0):
                adapter.eval()

                i2t, t2i, _ = quick_eval(
                    val_img_paths, val_caps_text, val_caps_img_idx,
                    dino, adapter, clip_model, tokenizer, device,
                    cfg.dino_force_size, cfg.quick_eval_batch_img, cfg.quick_eval_batch_txt
                )
                cw.writerow([step, ep, "", "", "", "", float(adapter.logit_scale.exp().item()),
                             opt.param_groups[0]["lr"], i2t["i2t_R@1"], t2i["t2i_R@1"]])
                csv_file.flush()
                adapter.train()

        out_ckpt = Path(cfg.out_dir)/"adapter.pt"
        adapter_state = {}
        for key, value in adapter.state_dict().items():
            if "logit_scale" not in key:
                adapter_state[key] = value

        checkpoint = {
            "adapter": adapter_state,
            "in_dim": in_dim,
            "clip_dim": clip_dim,
            "dino_model_id": cfg.dino_model_id,
            "dino_force_size": cfg.dino_force_size,
            "clip_model": cfg.clip_model,
            "clip_pretrained": cfg.clip_pretrained,
            "config": {
                "adapter_width": cfg.adapter_width,
                "epoch": ep
            }
        }

        torch.save(checkpoint, out_ckpt)
        print(f"save {out_ckpt}")

    csv_file.close()
    print("training complete.")

if __name__ == "__main__":
    train(CFG)
