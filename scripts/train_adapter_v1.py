import os, math, random, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

import open_clip
from torchvision import transforms
from transformers import AutoModel

DATA_ROOTS = [
    "/path/to/cityscapes/leftImg8bit",
    "/path/to/cityscape/cityscapes/gtFine",
    "/path/to/coco_data/images/train2017",
]
OUT = "checkpoints/adapter.pt"

EPOCHS = 5
BATCH_SIZE = 256
WORKERS = 24
PREFETCH = 4
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_ACCUM = 1
ADAPTER_WIDTH = 2048
WARMUP_RATIO = 0.05
GRAD_CLIP = 1.0
SEED = 1337

CLIP_MODEL = "ViT-L-14"
CLIP_PRETRAINED = "laion2b_s32b_b82k"

USE_HF_BACKBONE = True
DINO_MODEL_ID  = "facebook/dinov3-vitb16-pretrain-lvd1689m"
HF_TOKEN = os.getenv("HF_TOKEN", None)
DINO_FORCE_SIZE = 224  

IMG_EXTS = {".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"}

def list_images_from_dirs(roots):
    paths = []
    for r in roots:
        r = Path(r)
        if not r.exists(): 
            continue
        for p in r.rglob("*"):
            if "gtfine" in str(p).lower():
                continue
            if p.suffix.lower() in IMG_EXTS:
                paths.append(str(p))
    random.shuffle(paths)
    return paths

class ImgDataset(Dataset):
    def __init__(self, paths, clip_preprocess):
        self.paths = paths; self.clip_preprocess = clip_preprocess
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        p = self.paths[i]
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            return self.__getitem__(random.randrange(len(self.paths)))
        return self.clip_preprocess(img), img

def make_collate_fn(dino_tf):
    def collate(batch):
        clip_tensors, pil_imgs = zip(*batch)
        clip_batch = torch.stack(clip_tensors, 0)
        dino_px = []
        
        for img in pil_imgs:
            dino_px.append(dino_tf(img))
        dino_px = torch.stack(dino_px, 0)

        return clip_batch, dino_px
    return collate

class DinoPooled(nn.Module):
    def __init__(self, model_id, hf_token=None):
        super().__init__()
        self.model = AutoModel.from_pretrained(
            model_id,
            token=hf_token,
            trust_remote_code=True,
        )
        self.hidden = getattr(self.model.config, "hidden_size", None)

    @torch.no_grad()
    def forward(self, pixel_values):
        out = self.model(pixel_values=pixel_values, return_dict=True)
        
        has_pooler = hasattr(out, "pooler_output")
        if has_pooler and out.pooler_output is not None:
            return out.pooler_output
        
        cls_token = out.last_hidden_state[:, 0]
        return cls_token
    
class DinoHubWrapper(nn.Module):
    def __init__(self, repo_dir, backbone, weights_path, device):
        super().__init__()
        m = torch.hub.load(repo_dir, backbone, source="local", weights=weights_path)
        self.model = m.eval().to(device)

    @torch.no_grad()
    def forward(self, x):
        y = self.model(x)
        if isinstance(y, (list, tuple)): y = y[0]
        if isinstance(y, dict):
            if "pooler_output" in y: 
                y = y["pooler_output"]

            elif "last_hidden_state" in y: 
                y = y["last_hidden_state"][:, 0]

        if isinstance(y, torch.Tensor):
            if y.dim() == 4:
                y = y.mean(dim=(2,3))
            elif y.dim() == 3:
                y = y[:, 0]
        return y

class Adapter(nn.Module):
    def __init__(self, in_dim, out_dim, width=0):
        super().__init__()
        if width <= 0:
            self.net = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, width),
                nn.GELU(),
                nn.Linear(width, out_dim),
                nn.LayerNorm(out_dim),
            )

    def forward(self, x): 
        return self.net(x)

def _seed_all(seed):
    random.seed(seed); 
    torch.manual_seed(seed); 
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def _amp_setup():
    if not torch.cuda.is_available():
        return {
            'enabled': False,
            'device_type': 'cpu',
            'dtype': torch.float16,
            'use_scaler': False
        }
    
    major_version, minor_version = torch.cuda.get_device_capability()
    has_modern_gpu = major_version >= 8
    
    if has_modern_gpu:
        data_type = torch.bfloat16
        needs_scaler = False
    else:
        data_type = torch.float16
        needs_scaler = True
    
    return {
        'enabled': True,
        'device_type': 'cuda',
        'dtype': data_type,
        'use_scaler': needs_scaler
    }

def encode_clip_img(clip_model, x):
    with torch.no_grad():
        e = clip_model.encode_image(x)
        e = F.normalize(e, dim=-1)
    return e

def make_dino_transform(sz=224):
    return transforms.Compose([
        transforms.Resize((sz, sz), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

def make_collate_fn(dino_tf):

    def collate(batch):
        clip_tensors, pil_imgs = zip(*batch)
        clip_batch = torch.stack(clip_tensors, dim=0)
        dino_px = []

        for img in pil_imgs:
            dino_px.append(dino_tf(img))

        dino_px = torch.stack(dino_px, 0)

        return clip_batch, dino_px
    
    return collate

def main():
    _seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained= CLIP_PRETRAINED, device= device
    )

    clip_model.eval().requires_grad_(False)
    clip_dim = getattr(clip_model.visual, "output_dim", None)

    if clip_dim is None:
        dummy = torch.zeros(1, 3, 224, 224, device= device)
        
        with torch.no_grad(): 
            clip_dim = int(clip_model.encode_image(dummy).shape[-1])

    dino_tf = make_dino_transform(DINO_FORCE_SIZE)
    dino = DinoPooled(DINO_MODEL_ID, hf_token=HF_TOKEN).to(device).eval()
    dino = dino.requires_grad_(False)

    with torch.no_grad():
        in_dim = int(dino(torch.zeros(1,3,DINO_FORCE_SIZE,DINO_FORCE_SIZE, device=device)).shape[-1])

    adapter = Adapter(in_dim, clip_dim, width=ADAPTER_WIDTH).to(device)

    all_paths = list_images_from_dirs(DATA_ROOTS)
    # print(f"Found {len(all_paths):,} images.")
    # if len(all_paths) < 1000: 
    #     print("too few images. training may be unstable.")

    dataset = ImgDataset(all_paths, clip_preprocess)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=WORKERS,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(WORKERS > 0),
        prefetch_factor=PREFETCH,
        collate_fn=make_collate_fn(dino_tf),
    )

    opt = torch.optim.AdamW(adapter.parameters(), lr= LR, weight_decay= WEIGHT_DECAY)
    total_opt_steps = max(1, (len(loader) * EPOCHS + GRAD_ACCUM - 1) // GRAD_ACCUM)
    warmup_steps = max(1, int(WARMUP_RATIO * total_opt_steps))
    
    def lr_lambda(step):

        if step < warmup_steps: 
            return float(step + 1) / float(max(1, warmup_steps))
        
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))

        return 0.5 * (1.0 + math.cos(math.pi * prog))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    amp = _amp_setup()
    scaler = torch.amp.GradScaler(enabled=amp["use_scaler"])

    global_step = 0
    
    for epoch in range(1, EPOCHS + 1):
        adapter.train()
        pbar = tqdm(loader, desc=f"epoch {epoch}")
        loss_avg = 0.0

        for i, (clip_img, dino_px) in enumerate(pbar, start=1):
            clip_img = clip_img.to(device, non_blocking=True)
            dino_px = dino_px.to(device, non_blocking=True)

            with torch.autocast(device_type=amp["device_type"], dtype=amp["dtype"], enabled=amp["enabled"]):
                teacher = encode_clip_img(clip_model, clip_img)  
                
                with torch.no_grad():
                    z = dino(dino_px)
                
                student = F.normalize(adapter(z), dim= -1)
                loss = 1.0 - (student * teacher).sum(dim= -1)
                loss = loss.mean()

            if amp["use_scaler"]:
                scaler.scale(loss / GRAD_ACCUM).backward()
            else:
                (loss / GRAD_ACCUM).backward()

            global_step += 1
            if (global_step % GRAD_ACCUM) == 0:
                if GRAD_CLIP and GRAD_CLIP > 0:
                    if amp["use_scaler"]: scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), GRAD_CLIP)

                if amp["use_scaler"]:
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                
                scheduler.step()
                opt.zero_grad(set_to_none=True)

            loss_avg = (loss_avg * (i - 1) + loss.item()) / i
            pbar.set_postfix(loss= f"{loss_avg:.4f}", lr= f"{opt.param_groups[0]['lr']:.2e}")

        Path(OUT).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "adapter": adapter.state_dict(),
            "in_dim": in_dim,
            "clip_dim": clip_dim,
            "dino_model_id": DINO_MODEL_ID,
            "dino_force_size": DINO_FORCE_SIZE,
            "clip_model": CLIP_MODEL,
            "clip_pretrained": CLIP_PRETRAINED,
            "config": {
                "epochs": EPOCHS, 
                "batch_size": BATCH_SIZE, 
                "lr": LR,
                "weight_decay": WEIGHT_DECAY, 
                "grad_accum": GRAD_ACCUM,
                "adapter_width": ADAPTER_WIDTH, 
                "warmup_ratio": WARMUP_RATIO,
                "workers": WORKERS, 
                "prefetch": PREFETCH, 
                "force_size": DINO_FORCE_SIZE
            }
        }, OUT)
        print(f"Saved {OUT}")

if __name__ == "__main__":
    main()