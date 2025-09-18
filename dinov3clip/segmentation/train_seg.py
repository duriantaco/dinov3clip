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

# from dinov3clip.segmentation.datasets import CityscapesSeg, CamVidSeg, CITYSCAPES_19, CAMVID_11, CITYSCAPES_IGNORE
from dinov3clip.segmentation.datasets import (
    CityscapesSeg, CamVidSeg, PascalVocSeg, PASCAL_VOC_21,
    CITYSCAPES_19, CAMVID_11, CITYSCAPES_IGNORE
)

from dinov3clip.segmentation.losses import lovasz_softmax_flat, clone_as_teacher, ema_update
from dinov3clip.segmentation.models import PixelAdapter, BNHead, DinoHF, init_pixel_adapter_from_retrieval

def seg_collate_pad(batch, ignore_index=255):
    xs, ys, ps = zip(*batch)
    H = max(t.shape[-2] for t in xs)
    W = max(t.shape[-1] for t in xs)

    def pad_img(x):
        c,h,w = x.shape
        pad = (0, W - w, 0, H - h)
        return F.pad(x, pad, value=0.0)

    def pad_mask(y):
        h,w = y.shape
        pad = (0, W - w, 0, H - h)
        return F.pad(y, pad, value=ignore_index)

    xs = torch.stack([pad_img(x) for x in xs], dim=0)
    ys = torch.stack([pad_mask(y) for y in ys], dim=0)
    return xs, ys, list(ps)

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
    # lr = 1e-4
    weight_decay = 1e-4
    warmup_ratio = 0.05
    grad_clip = 1.0

    cs_force_size = 896 
    camvid_force_size = 896

    out_dir = "checkpoints_cs_cv_voc_ep12"
    csv_log = "checkpoints_cs_cv_voc_ep12/train_log.csv"
    vis_dir = "checkpoints_cs_cv_voc_ep12/val_vis"
    eval_every_steps = 500

    fuse_alpha = 0.5
    text_loss_weight = 0.10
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

    # use_cocostuff = True
    # coco_root = "/data_2/cocostuff" 
    # coco_force_size = 896
    # coco_k = 182 
    # coco_labelnames_txt = "/data_2/cocostuff/labels.txt"
    # coco_max_items_train = 10000 
    # coco_max_items_val = 1000

    # coco_shard_size = 2000
    # coco_shard_index = 0
    # coco_use_lst = False

    pascal_root = "/data_2/voc/VOC2012_train_val/VOC2012_train_val"
    use_pascal = True
    pascal_force_size = 896

CFG = Cfg()

TEMPLATES = [
    "a photo of a {}", "a photo of the {}", "{}", "a small {}", "a large {}",
    "a clean {}", "a close-up of a {}", "a street scene with {}"
]

ALIASES_FOR_TEXT = {
    # CamVid -> Cityscapes wording
    "pavement": "sidewalk",
    "signsymbol": "traffic sign",
    "pedestrian": "person",
    "bicyclist": "bicycle",
    # Pascal VOC spellings -> common terms
    "aeroplane": "airplane",
    "motorbike": "motorcycle",
    "diningtable": "dining table",
    "pottedplant": "potted plant",
    "tvmonitor": "television",
    # Cityscapes broad bucket
    "terrain": "ground",
}
def normalize_label_for_text(name):
    return ALIASES_FOR_TEXT.get(name.lower(), name)

# def _load_label_names(txt_path, K):
#     if not (txt_path and Path(txt_path).is_file()):
#         return [f"class_{i}" for i in range(K)]
#     labels = []
#     for line in Path(txt_path).read_text().splitlines():
#         ln = line.strip()
#         if not ln:
#             continue
#         if ":" in ln:
#             ln = ln.split(":", 1)[1].strip()
#         labels.append(ln)
#     if labels and labels[0].lower() in {"unlabeled", "unlabelled"}:
#         labels = labels[1:]
#     if len(labels) < K:
#         raise ValueError(f"{txt_path}: need {K} names, got {len(labels)}")
#     return labels[:K]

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
    random.seed(seed); 
    torch.manual_seed(seed); 
    torch.cuda.manual_seed_all(seed)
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

def make_palette_voc(n: int):
    palette = []
    for j in range(n):
        lab = j; r = g = b = 0; i = 0
        while lab:
            r |= (lab & 1) << (7 - i)
            g |= ((lab >> 1) & 1) << (7 - i)
            b |= ((lab >> 2) & 1) << (7 - i)
            lab >>= 3; i += 1
        palette.append((r, g, b))
    return palette

PALETTE_VOC = make_palette_voc(21)

def colorize(mask, palette, ignore_index=255):
    mask = mask.detach().cpu().numpy().astype('uint8')
    h, w = mask.shape
    out = Image.new("RGB", (w, h))
    pix = out.load()

    for y in range(h):
        for x in range(w):
            c = int(mask[y, x])
            if c == ignore_index:
                pix[x, y] = (30, 30, 30)
            elif c >= len(palette):
                pix[x, y] = (255, 0, 255)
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
    
    if getattr(cfg, "use_pascal", False):
        train_sets.append(PascalVocSeg(cfg.pascal_root, split="train",
                                    force_min_side=cfg.pascal_force_size, is_val=False))
        val_sets.append(PascalVocSeg(cfg.pascal_root, split="val",
                                    force_min_side=cfg.pascal_force_size, is_val=True))

    
    # if cfg.use_cocostuff:
    #     train_sets.append(CocoStuffSeg(cfg.coco_root, split="train",
    #                                     force_min_side=cfg.coco_force_size, K=cfg.coco_k,
    #                                     is_val=False, shard_index=cfg.coco_shard_index, shard_size=cfg.coco_shard_size,
    #                                     use_lst=cfg.coco_use_lst))
    #                                    #max_items=cfg.coco_max_items_train))
        
    #     val_sets.append(CocoStuffSeg(cfg.coco_root, split="val",
    #                                 force_min_side=cfg.coco_force_size, K=cfg.coco_k,
    #                                 is_val=True, shard_index=None, shard_size=None, use_lst=cfg.coco_use_lst))
    #                                 #max_items=cfg.coco_max_items_val))

    class_names_all, num_classes_all, ignore_idx_all, palettes_all = [], [], [], []

    text_loss_weights = []
    if cfg.use_cityscapes:
        text_loss_weights.append(1.0)
    if cfg.use_camvid:
        text_loss_weights.append(1.0)
    if cfg.use_pascal:
        text_loss_weights.append(1.0)
    # if cfg.use_cocostuff:
    #     text_loss_weights.append(1.0)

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

    if cfg.use_pascal:
        class_names_all.append(PASCAL_VOC_21)
        num_classes_all.append(21)
        ignore_idx_all.append(255)
        palettes_all.append(PALETTE_VOC)

    # if cfg.use_cocostuff:
    #     class_names_all.append(_load_label_names(cfg.coco_labelnames_txt, cfg.coco_k))
    #     num_classes_all.append(cfg.coco_k)
    #     ignore_idx_all.append(255)
    #     palettes_all.append(make_palette_voc(cfg.coco_k))

    trains = []
    for ds in train_sets:
        train_loader = DataLoader(
            ds, 
            batch_size=cfg.batch_size, 
            shuffle=True,
            num_workers=cfg.workers,
            pin_memory=True, 
            drop_last=True,
            collate_fn=seg_collate_pad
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
            drop_last=False,
            collate_fn=seg_collate_pad
        )
        vals.append(val_loader)

    pixel_adapter = PixelAdapter(dino.hidden, clip_dim, width= cfg.adapter_width).to(device)
    init_pixel_adapter_from_retrieval(pixel_adapter, cfg.ckpt_retrieval_adapter, dino.hidden, clip_dim)

    logit_scale = nn.Parameter(torch.tensor(4.6052, device= device))

    bn_heads = nn.ModuleList()

    for k in num_classes_all:
        bn_head = BNHead(in_dim= clip_dim, num_classes= k, each= 384).to(device)
        bn_heads.append(bn_head)

    ckpt_resume = "/data_1/dinov3clip/dinov3clip/segmentation/pixel_adapter_ema_ep30.pt"
    if Path(ckpt_resume).is_file():
        ck = torch.load(ckpt_resume, map_location="cpu")
        if "ema_pixel_adapter" in ck: pixel_adapter.load_state_dict(ck["ema_pixel_adapter"], strict=False)
        elif "pixel_adapter" in ck: pixel_adapter.load_state_dict(ck["pixel_adapter"], strict=False)
        old = ck.get("ema_bn_heads", ck.get("bn_heads", None))
        if old is not None:
            for i, head in enumerate(bn_heads):
                sub = {k.split(".",1)[1]: v for k,v in old.items() if k.startswith(f"{i}.")}
                if sub: head.load_state_dict(sub, strict=False)
        if "logit_scale" in ck: logit_scale.data.copy_(ck["logit_scale"].to(device))
        print(f"Using adapter checkpoint: {ckpt_resume}")


    teacher_adapter = clone_as_teacher(pixel_adapter)
    teacher_bn = clone_as_teacher(bn_heads)


    teacher_adapter = clone_as_teacher(pixel_adapter)
    teacher_bn = clone_as_teacher(bn_heads)

    text_embeds_all = []
    for names in class_names_all:
        names_for_text = [normalize_label_for_text(n) for n in names]
        text_embeds = encode_class_texts(names_for_text, clip_model, tokenizer, device)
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

                loss = (loss_sup + cfg.edge_weight * loss_edge + text_loss_weights[dsi] * cfg.text_loss_weight * loss_txt + loss_lovasz)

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

        ckpt_path = Path(cfg.out_dir) / f"pixel_adapter_ema_ep_with_coco_{ep}.pt"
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
