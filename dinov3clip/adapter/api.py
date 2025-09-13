import os, math, yaml, torch, torch.nn.functional as F
from tqdm import tqdm
import open_clip
from huggingface_hub import hf_hub_download
from PIL import Image

from .model import Adapter, DinoHF, make_dino_transform, amp_setup, encode_clip_img
from .data import list_images_from_dirs, build_loader

def _lr_schedule(total_steps, warmup_ratio):
    warmup_steps = max(1, int(warmup_ratio * total_steps))
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return lr_lambda

def train_adapter(cfg):
    if isinstance(cfg, str):
        with open(cfg, "r") as f: 
            cfg = yaml.safe_load(f)

    data_roots = cfg["data_roots"]
    out = cfg.get("out", "checkpoints/adapter.pt")
    epochs = int(cfg.get("epochs", 5))
    batch_size = int(cfg.get("batch_size", 256))
    workers = int(cfg.get("workers", 24))
    prefetch = int(cfg.get("prefetch", 4))
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    grad_accum = int(cfg.get("grad_accum", 1))
    adapter_width = int(cfg.get("adapter_width", 2048))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.05))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    seed = int(cfg.get("seed", 1337))
    clip_model = cfg.get("clip_model", "ViT-L-14")
    clip_pretrained = cfg.get("clip_pretrained", "laion2b_s32b_b82k")
    dino_model_id = cfg["dino_model_id"]
    dino_force_size = int(cfg.get("dino_force_size", 224))
    hf_token = os.getenv("HF_TOKEN", None)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip, _, clip_pre = open_clip.create_model_and_transforms(
        clip_model, pretrained=clip_pretrained, device=device
    )
    clip.eval().requires_grad_(False)
    clip_dim = getattr(clip.visual, "output_dim", None)
    if clip_dim is None:
        with torch.no_grad(): 
            dummy_input = torch.zeros(1, 3, 224, 224, device=device)
            clip_output = clip.encode_image(dummy_input)
            clip_dim = int(clip_output.shape[-1])

    dino_tf = make_dino_transform(dino_force_size)
    dino = DinoHF(dino_model_id, hf_token=hf_token, device=device)
    with torch.no_grad():
        dummy_input = torch.zeros(1, 3, dino_force_size, dino_force_size, device=device)
        dino_output = dino(dummy_input)
        in_dim = int(dino_output.shape[-1])

    adapter = Adapter(in_dim, clip_dim, width=adapter_width).to(device)

    paths = list_images_from_dirs(data_roots)
    print(f"Found {len(paths):,} images.")
    loader = build_loader(paths, clip_pre, dino_tf, batch_size, workers, prefetch)

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, (len(loader) * epochs + grad_accum - 1) // grad_accum)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, _lr_schedule(total_steps, warmup_ratio))
    amp = amp_setup()
    scaler = torch.cuda.amp.GradScaler(enabled=amp["use_scaler"])

    global_step = 0
    for ep in range(1, epochs + 1):
        adapter.train()
        pbar = tqdm(loader, desc=f"epoch {ep}")
        ema = 0.0
        for i, (clip_img, dino_px) in enumerate(pbar, 1):
            clip_img = clip_img.to(device, non_blocking=True)
            dino_px = dino_px.to(device, non_blocking=True)

            with torch.autocast(device_type=amp["device_type"], dtype=amp["dtype"], enabled=amp["enabled"]):
                teacher = encode_clip_img(clip, clip_img)
                
                with torch.no_grad(): 
                    z = dino(dino_px)
                    
                student = torch.nn.functional.normalize(adapter(z), dim=-1)
                loss = 1.0 - (student * teacher).sum(dim=-1).mean()

            if amp["use_scaler"]: 
                scaler.scale(loss / grad_accum).backward()
            else: 
                (loss / grad_accum).backward()

            global_step += 1
            if (global_step % grad_accum) == 0:
                if amp["use_scaler"]: 
                    scaler.unscale_(opt)

                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), grad_clip)

                if amp["use_scaler"]: 
                    scaler.step(opt)
                    scaler.update()
                else: 
                    opt.step()
                sch.step() 
                opt.zero_grad(set_to_none=True)

            ema = (ema * (i - 1) + loss.item()) / i
            pbar.set_postfix(loss=f"{ema:.4f}", lr=f"{opt.param_groups[0]['lr']:.2e}")

        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        torch.save({
            "adapter": adapter.state_dict(),
            "in_dim": in_dim, 
            "clip_dim": clip_dim,
            "dino_model_id": dino_model_id, 
            "dino_force_size": dino_force_size,
            "clip_model": clip_model, 
            "clip_pretrained": clip_pretrained,
            "config": {**cfg}
        }, out)

        print(f"Saved {out}")

def infer_image(ckpt_path, image_path, texts, device = "cuda"):

    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    in_dim, clip_dim = ckpt["in_dim"], ckpt["clip_dim"]
    dino_id, dino_size = ckpt["dino_model_id"], ckpt.get("dino_force_size", 224)
    clip_name, clip_pre = ckpt["clip_model"], ckpt["clip_pretrained"]
    width = ckpt.get("config", {}).get("adapter_width", 0)

    clip, _, _ = open_clip.create_model_and_transforms(clip_name, pretrained=clip_pre, device=dev)
    clip.eval().requires_grad_(False)
    tok = open_clip.get_tokenizer(clip_name)

    dino = DinoHF(dino_id, device=dev)
    tf = make_dino_transform(dino_size)

    adapter = Adapter(in_dim, clip_dim, width=width).to(dev).eval()
    adapter.load_state_dict(ckpt["adapter"])

    t = torch.nn.functional.normalize(clip.encode_text(tok(texts).to(dev)), dim=-1)

    px = tf(Image.open(image_path).convert("RGB")).unsqueeze(0).to(dev)
    z = dino(px)
    img = torch.nn.functional.normalize(adapter(z), dim=-1)

    sims = (img @ t.t()).squeeze(0)
    return list(zip(texts, sims.tolist()))

def infer_image_pretrained(adapter_repo_or_path, image_path, texts, device = "cuda"):
    path = adapter_repo_or_path
    if os.path.isdir(path):
        for name in ("adapter.safetensors", "adapter.pt"):
            p = os.path.join(path, name)
            if os.path.exists(p): 
                path = p
                break

    if not os.path.exists(path):
        path = hf_hub_download(repo_id=adapter_repo_or_path, filename="adapter.safetensors", local_files_only=False)

    return infer_image(path, image_path, texts, device)
