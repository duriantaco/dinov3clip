# scripts/segmentation/train_seg.py

import os, math, csv, random
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm

import open_clip
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from dinov3clip.segmentation.datasets import CityscapesSeg, CamVidSeg, CITYSCAPES_19, CAMVID_11, CITYSCAPES_IGNORE
from dinov3clip.segmentation.losses import lovasz_softmax_flat, clone_as_teacher, ema_update
from dinov3clip.segmentation.models import PixelAdapter, BNHead, DinoHF, init_pixel_adapter_from_retrieval

@dataclass
class Cfg:
    use_cityscapes = True
    use_camvid = True

    cs_leftImg8bit = "/data_1/cityscape/cityscapes/leftImg8bit"
    cs_gtFine = "/data_1/cityscape/cityscapes/gtFine"
    cs_force_size = 512

    camvid_root = "/data_1/camvid/data/camvid"
    # camvid_force_size = 512

    clip_model = "ViT-L-14"
    clip_pretrained = "laion2b_s32b_b82k"
    dino_model_id = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    dino_force_size = 448
    adapter_width = 2048
    ckpt_retrieval_adapter = "/data_1/dinov3clip/scripts/checkpoints_pairs/adapter_ep20.pt"

    device = "cuda"
    seed = 1337
    epochs = 30
    batch_size = 4
    workers = 4
    lr = 3e-4
    weight_decay = 1e-4
    warmup_ratio = 0.05
    grad_clip = 1.0

    cs_force_size = 896 
    camvid_force_size = 896

    out_dir = "checkpoints_textseg_ema_v1"
    csv_log = "checkpoints_textseg/train_log.csv"
    vis_dir = "checkpoints_textseg/val_vis"
    eval_every_steps = 500

    fuse_alpha = 0.5
    text_loss_weight = 0.3
    learn_temp = True

    kd_enable = True
    kd_weight = 1.0
    kd_temp = 2.0
    ema_decay = 0.999
    ema_eval = True

    # cs_force_size = 1024
    dino_force_size = 896
    fuse_alpha = 0.15

    refine_weight = 0.50
    edge_weight   = 0.4
    lovasz_weight = 0.1

CFG = Cfg()

TEMPLATES = [
    "a photo of a {}", "a photo of the {}", "{}", "a small {}", "a large {}",
    "a clean {}", "a close-up of a {}", "a street scene with {}"
]

def gpu_check():
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU count:", torch.cuda.device_count())
        i = torch.cuda.current_device()
        print("Current GPU:", torch.cuda.get_device_name(i))
        x = torch.randn(512, 512, device="cuda")
        _ = (x @ x.t()).sum().item()
        print("CUDA compute: OK")
    else:
        print("Running on CPU")

def seed_all(seed: int):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

@torch.no_grad()
def encode_class_texts(class_names, clip_model, tokenizer, device):
    embs = []

    for name in class_names:
        texts = []
        for t in TEMPLATES:
            formatted_text = t.format(name)
            texts.append(formatted_text)

        toks = tokenizer(texts).to(device)
        e = clip_model.encode_text(toks)
        e = F.normalize(e, dim=-1).mean(0, keepdim=True)
        e = F.normalize(e, dim=-1)
        embs.append(e)
    return torch.cat(embs, dim=0)

@torch.no_grad()
def match_prompt_to_labels(prompts, label_names, clip_model, tokenizer, device, topk=None):
    if isinstance(prompts, str): 
        prompts = [prompts]

    p_tok = tokenizer(prompts).to(device)
    p_emb = F.normalize(clip_model.encode_text(p_tok), dim=-1)
    l_tok = tokenizer(label_names).to(device)
    l_emb = F.normalize(clip_model.encode_text(l_tok), dim=-1)
    sims = p_emb @ l_emb.t()
    scores = sims.max(dim=0).values
    order = torch.argsort(scores, descending=True).tolist()

    if topk is not None: 
        order = order[:topk]

    return order, scores.detach().cpu().tolist()

PALETTE_CS = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153),
    (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32)
]
PALETTE_CAM = [
    (128, 128, 128), (128, 0, 0), (192, 192, 128), (128, 64, 128), (0, 0, 192), (128, 128, 0),
    (192, 128, 128), (64, 64, 128), (64, 0, 128), (64, 64, 0), (0, 128, 192)
]

def colorize(mask, palette):
    mask = mask.detach().cpu().numpy().astype('uint8')
    h, w = mask.shape
    out = Image.new("RGB", (w, h))
    pix = out.load()
    for y in range(h):
        for x in range(w):
            c = mask[y, x]
            if c >= len(palette):
                pix[x, y] = (0, 0, 0)
            else:
                pix[x, y] = palette[c]
    return out

def save_vis(img_tensor, pred_mask, heat=None, out_path="vis.png", palette=None):
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    img = img_tensor.detach().cpu().clamp(0, 1)
    img = (img.permute(1, 2, 0).numpy() * 255).astype('uint8')
    img = Image.fromarray(img)

    if palette is None: 
        palette = PALETTE_CS

    mask_img = colorize(pred_mask, palette)
    W = img.width + mask_img.width
    H = max(img.height, mask_img.height)

    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    canvas.paste(img, (0, 0)) 
    canvas.paste(mask_img, (img.width, 0))

    if heat is not None:
        h = (heat.detach().cpu().numpy() * 255).astype('uint8')
        h = Image.fromarray(h).convert("L").resize((mask_img.width, mask_img.height), Image.BILINEAR).convert("RGB")

        W2 = canvas.width + h.width
        big = Image.new("RGB", (W2, H), (0, 0, 0))
        big.paste(canvas, (0, 0))
        big.paste(h, (canvas.width, 0))
        canvas = big
    canvas.save(out_path)

def round_to_multiple(h, w, m= 16):
    Hf = int((h + m - 1) // m) * m
    Wf = int((w + m - 1) // m) * m
    return Hf, Wf

def compute_edge_ground_truth(labels, ignore_index):
    yi = labels.clone()
    mask_valid = (yi != ignore_index)
    edges = torch.zeros_like(yi, dtype=torch.bool)

    ## up down neighbours
    edges[:, 1:, :] |= (yi[:, 1:, :] != yi[:, :-1, :]) & mask_valid[:, 1:, :] & mask_valid[:, :-1, :]
    edges[:, :-1, :] |= (yi[:, :-1, :] != yi[:, 1:, :]) & mask_valid[:, :-1, :] & mask_valid[:, 1:, :]
    
    ## left right neighbors
    edges[:, :, 1:] |= (yi[:, :, 1:] != yi[:, :, :-1]) & mask_valid[:, :, 1:] & mask_valid[:, :, :-1]
    edges[:, :, :-1] |= (yi[:, :, :-1] != yi[:, :, 1:]) & mask_valid[:, :, :-1] & mask_valid[:, :, 1:]
    
    return edges

def compute_edge_loss_weight(edge_ground_truth):
    edge_ratio = edge_ground_truth.mean().clamp(min=1e-6)
    pos_weight = ((1 - edge_ratio) / edge_ratio).clamp(1.0, 40.0)
    return pos_weight

def train():
    cfg = CFG
    gpu_check()
    seed_all(cfg.seed)
    device = torch.device("cuda" if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu")

    clip_model, _, _ = open_clip.create_model_and_transforms(cfg.clip_model, pretrained=cfg.clip_pretrained, device=device)
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(cfg.clip_model)

    if hasattr(clip_model, "text_projection"):
        clip_dim = clip_model.text_projection.shape[1]
    else:
        if hasattr(clip_model, "embed_dim"):
            clip_dim = clip_model.embed_dim
        else:
            clip_dim = 768

    dino = DinoHF(cfg.dino_model_id, hf_token=os.getenv("HF_TOKEN"), device=device)

    train_sets, val_sets = [], []
    if cfg.use_cityscapes:
        train_sets.append(CityscapesSeg(cfg.cs_leftImg8bit, cfg.cs_gtFine, split= "train",
                                        force_min_side=cfg.cs_force_size, is_val= False))
        
        val_sets.append(CityscapesSeg(cfg.cs_leftImg8bit, cfg.cs_gtFine, split= "val",
                                      force_min_side=cfg.cs_force_size, is_val= True))
        
    if cfg.use_camvid:
        train_sets.append(CamVidSeg(cfg.camvid_root, split= "train",
                                    force_min_side=cfg.camvid_force_size, is_val= False))
        
        val_sets.append(CamVidSeg(cfg.camvid_root, split= "val",
                                  force_min_side=cfg.camvid_force_size, is_val= True))

    class_names_all, num_classes_all, ignore_idx_all, palettes_all = [], [], [], []

    if cfg.use_cityscapes:
        class_names_all.append(CITYSCAPES_19) 
        num_classes_all.append(19)
        ignore_idx_all.append(CITYSCAPES_IGNORE)
        palettes_all.append(PALETTE_CS)

    if cfg.use_camvid:
        class_names_all.append(CAMVID_11)
        num_classes_all.append(11)
        ignore_idx_all.append(255) 
        palettes_all.append(PALETTE_CAM)

    trains = []
    for ds in train_sets:
        train_loader = DataLoader(
            ds, 
            batch_size=cfg.batch_size, 
            shuffle=True,
            num_workers=cfg.workers,
            pin_memory=True, 
            drop_last=True
        )
        trains.append(train_loader)

    vals = []
    for ds in val_sets:
        val_loader = DataLoader(
            ds, 
            batch_size=1, 
            shuffle=False, 
            num_workers=max(2, cfg.workers // 2),
            pin_memory=True, 
            drop_last=False
        )
        vals.append(val_loader)

    pixel_adapter = PixelAdapter(dino.hidden, clip_dim, width= cfg.adapter_width).to(device)
    init_pixel_adapter_from_retrieval(pixel_adapter, cfg.ckpt_retrieval_adapter, dino.hidden, clip_dim)

    logit_scale = nn.Parameter(torch.tensor(4.6052, device= device))

    bn_heads = nn.ModuleList()

    for k in num_classes_all:
        bn_head = BNHead(in_dim= clip_dim, num_classes= k, each= 384).to(device)
        bn_heads.append(bn_head)

    teacher_adapter = clone_as_teacher(pixel_adapter)
    teacher_bn = clone_as_teacher(bn_heads)

    text_embeds_all = []
    for names in class_names_all:
        text_embeds = encode_class_texts(names, clip_model, tokenizer, device)
        text_embeds_all.append(text_embeds)

    opt_params = []
    opt_params += list(pixel_adapter.parameters())
    opt_params += list(bn_heads.parameters())
    if cfg.learn_temp:
        opt_params += [logit_scale]

    opt = torch.optim.AdamW(opt_params, lr= cfg.lr, weight_decay= cfg.weight_decay)

    steps_per_epoch = 0
    for train_loader in trains:
        steps_per_epoch += len(train_loader)

    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warm = max(1, int(cfg.warmup_ratio * total_steps))

    def lr_lambda(step):
        if step < warm:
            return float(step + 1) / float(warm)
        
        prog = float(step - warm) / float(max(1, total_steps - warm))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents= True, exist_ok= True)
    vis_dir = Path(cfg.vis_dir) 
    vis_dir.mkdir(parents= True, exist_ok=True)
    csv_path = Path(cfg.csv_log)
    csv_path.parent.mkdir(parents= True, exist_ok= True)

    fcsv = open(csv_path, "w", newline="")
    cw = csv.writer(fcsv)
    cw.writerow(["step", "epoch", "dataset", "loss", "lr", "mIoU", "mAcc", "pAcc", "BF1", "BPrec", "BRec"])

    step = 0

    for ep in range(1, cfg.epochs + 1):
        pixel_adapter.train()
        # pixel_classifier.train()
        for m in bn_heads: 
            m.train()

        iters = []
        for dl in trains:
            iters.append(iter(dl))

        finished = [False] * len(trains)

        total_batches = 0
        for dl in trains:
            total_batches += len(dl)

        pbar = tqdm(total=total_batches, desc=f"epoch {ep}/{cfg.epochs}")

        while not all(finished):
            for dsi in range(len(trains)):
                if finished[dsi]:
                    continue
                
                batch = None
                try:
                    batch = next(iters[dsi])
                except StopIteration:
                    finished[dsi] = True
                
                if batch is None:
                    continue

                x, y, _ = batch

                step += 1
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                # K = num_classes_all[dsi]
                ignore_index = ignore_idx_all[dsi]
                class_emb = text_embeds_all[dsi].to(device)

                with torch.no_grad():
                    _, _, Himg, Wimg = x.shape
                    Hf, Wf = round_to_multiple(Himg, Wimg, m= 16)
                    x_dino = F.interpolate(x, size=(Hf, Wf), mode= "bilinear", align_corners= False)
                    fmap = dino.features_bchw(x_dino)

                pix = pixel_adapter(fmap)

                logits_sup_s1, edge_logit_s1 = bn_heads[dsi](pix)
                logits_sup_up = F.interpolate(logits_sup_s1, size=y.shape[-2:], mode= "bilinear", align_corners= False)
                loss_sup = F.cross_entropy(logits_sup_up, y, ignore_index=ignore_index)

                pix_n = F.normalize(pix, dim= 1)
                cls_n = F.normalize(class_emb, dim=-1).t()
                sim = torch.einsum("bdhw, dk-> bkhw", pix_n, cls_n)

                logits_txt = sim * logit_scale.exp()
                logits_txt_up = F.interpolate(logits_txt, size=y.shape[-2:], mode= "bilinear", align_corners= False)
                loss_txt = F.cross_entropy(logits_txt_up, y, ignore_index=ignore_index)

                with torch.no_grad():
                    edges = compute_edge_ground_truth(y, ignore_index)
                    edge_gt = edges.unsqueeze(1).float()
                    edge_gt = F.max_pool2d(edge_gt, kernel_size=3, stride=1, padding=1)
                    pos_weight = compute_edge_loss_weight(edge_gt)

                edge_up = F.interpolate(edge_logit_s1, size=y.shape[-2:], mode= "bilinear", align_corners= False)
                loss_edge = F.binary_cross_entropy_with_logits(edge_up, edge_gt, pos_weight=pos_weight)

                if cfg.lovasz_weight > 0:
                    loss_lovasz = cfg.lovasz_weight * lovasz_softmax_flat(F.softmax(logits_sup_up, dim=1), y, ignore_index)
                else:
                    loss_lovasz = torch.tensor(0., device=y.device)

                loss = loss_sup + cfg.edge_weight * loss_edge + cfg.text_loss_weight * loss_txt + loss_lovasz

                if cfg.kd_enable:
                    with torch.no_grad():
                        pix_t = teacher_adapter(fmap)
                        t_s1, _ = teacher_bn[dsi](pix_t)
                        t_up = F.interpolate(t_s1, size=y.shape[-2:], mode= "bilinear", align_corners=False)

                    Tt = cfg.kd_temp
                    mask = (y != ignore_index).float()
                    t_prob = F.softmax(t_up / Tt, dim=1)
                    s_logp = F.log_softmax(logits_sup_up / Tt, dim=1)

                    kd_map = F.kl_div(s_logp, t_prob, reduction="none").sum(1)
                    kd_val = (kd_map * mask).sum() / mask.sum().clamp_min(1.0)
                    kd_val = kd_val * (Tt * Tt)

                    loss = loss + cfg.kd_weight * kd_val

                opt.zero_grad(set_to_none= True)
                loss.backward()
                if cfg.grad_clip and cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(opt_params, cfg.grad_clip)

                opt.step()
                sched.step()

                ema_update(pixel_adapter, teacher_adapter, cfg.ema_decay)
                # ema_update(pixel_classifier, teacher_classifier, cfg.ema_decay)
                ema_update(bn_heads, teacher_bn, cfg.ema_decay)

                pbar.update(1)
                pbar.set_postfix(loss=f"{loss.item():.4f}", temp=f"{float(logit_scale.exp().item()):.1f}")

                if step == 1:
                    assert logits_sup_up.shape[-2:] == y.shape[-2:], "BNHead must output HxW"
                    assert edge_up.shape[-2:] == y.shape[-2:], "Edge head must output HxW"

        pbar.close()

        ckpt_path = Path(cfg.out_dir) / f"pixel_adapter_ema_ep{ep}.pt"
        torch.save({
            "pixel_adapter": pixel_adapter.state_dict(),
            # "pixel_classifier": pixel_classifier.state_dict(), 
            "bn_heads": bn_heads.state_dict(),
            "logit_scale": logit_scale.detach().cpu(),
            "in_dim": dino.hidden,
            "clip_dim": clip_dim,
            "dino_model_id": cfg.dino_model_id,
            "clip_model": cfg.clip_model,
            "clip_pretrained": cfg.clip_pretrained,
            "ema_pixel_adapter": teacher_adapter.state_dict(),
            # "ema_pixel_classifier": teacher_classifier.state_dict(),
            "ema_bn_heads": teacher_bn.state_dict(),
            "config": {
                "adapter_width": cfg.adapter_width,
                "epoch": ep,
                "fuse_alpha": cfg.fuse_alpha,
                "text_loss_weight": cfg.text_loss_weight
            }
        }, ckpt_path)
        print(f"saved {ckpt_path}")

    fcsv.close()
    print("training complete")

if __name__ == "__main__":
    train()
