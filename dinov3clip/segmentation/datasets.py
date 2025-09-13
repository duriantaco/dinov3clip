
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
import torch
import random
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

CITYSCAPES_19 = [
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
    "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"
]
CITYSCAPES_IGNORE = 255

CITYSCAPES_TRAINID_MAP = np.full(256, 255, dtype=np.uint8)
for lid, tid in [
    (7, 0), (8, 1), (11, 2), (12, 3), (13, 4), (17, 5), (19, 6), (20, 7),
    (21, 8), (22, 9), (23,10), (24,11), (25,12), (26,13), (27,14), (28,15),
    (31,16), (32,17), (33,18),
]:
    CITYSCAPES_TRAINID_MAP[lid] = tid

CAMVID_11 = [
    "sky", "building", "pole", "road", "pavement", "tree", "signsymbol", "fence",
    "car", "pedestrian", "bicyclist"
]
CAMVID_IGNORE = 255 

def pil_loader(p):
    with Image.open(p) as im:
        return im.convert("RGB")

def pil_mask_loader(p):
    with Image.open(p) as im:
        return im.copy()

def _resize_keep_aspect(im, short_side, interp):
    w, h = im.size
    if h < w:
        new_h = short_side
        new_w = int(round(w * short_side / h))
    else:
        new_w = short_side
        new_h = int(round(h * short_side / w))
    new_w = max(16, ((new_w + 15) // 16) * 16)
    new_h = max(16, ((new_h + 15) // 16) * 16)
    return im.resize((new_w, new_h), interp)

class CityscapesSeg(Dataset):
    def __init__(self, left_dir, gt_dir, split= "train", force_min_side= 512, is_val= False):
        left_dir = Path(left_dir) / split
        gt_dir = Path(gt_dir) / split
        self.force = force_min_side
        self.is_val = is_val
        self.items = []

        for city in sorted(left_dir.iterdir()):
            if not city.is_dir(): 
                continue

            for p in city.glob("*_leftImg8bit.png"):
                rel = p.relative_to(left_dir)
                mask = gt_dir / rel.parent / rel.name.replace("_leftImg8bit.png", "_gtFine_labelIds.png")

                if mask.exists():
                    self.items.append((str(p), str(mask)))

        assert len(self.items) > 0, f"Cityscapes split={split} has no items."

        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    def __len__(self): 
        return len(self.items)

    def __getitem__(self, i):
        ip, mp = self.items[i]
        img = pil_loader(ip)
        mask = pil_mask_loader(mp)

        img = _resize_keep_aspect(img,  self.force, Image.BILINEAR)
        mask = _resize_keep_aspect(mask, self.force, Image.NEAREST)

        if not self.is_val and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        x = self.to_tensor(img)
        x = self.norm(x)

        mask_np = np.array(mask, dtype=np.uint8)
        mask_np = CITYSCAPES_TRAINID_MAP[mask_np]
        y = torch.from_numpy(mask_np).long()
        return x, y, ip

class CamVidSeg(Dataset):
    def __init__(self, root, split= "train", force_min_side= 512, is_val= False):
        root = Path(root)
        self.force = force_min_side
        self.is_val = is_val
        items = []
        lst = root / f"{split}.lst"

        if lst.exists():
            f = open(lst, "r")
            content = f.read()
            f.close()

            content = content.strip()
            lines = content.split('\n')

            for line in lines:
                a, b = line.split()
                items.append((str((root / a).resolve()), str((root / b).resolve())))
        else:
            img_dir = root / "CamVid_RGB"
            mask_dir = root / "CamVid_Label"
            image_files = []

            for file_path in img_dir.rglob("*"):
                file_ext = file_path.suffix.lower()
                if file_ext in IMG_EXTS:
                    image_files.append(file_path)

            image_files.sort()

            for image_path in image_files:
                mask_name = image_path.with_suffix(".png").name
                mask_path = mask_dir / mask_name
                if mask_path.exists():
                    items.append((str(image_path), str(mask_path)))

        assert len(items) > 0, "CamVid has no items."

        if not lst.exists():
            k = int(0.9 * len(items))
            if split == "train":
                items = items[:k]
            else:
                items = items[k:]

        self.items = items
        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    def __len__(self): 
        return len(self.items)

    def __getitem__(self, i):
        ip, mp = self.items[i]
        img = pil_loader(ip)
        mask = pil_mask_loader(mp)

        img = _resize_keep_aspect(img,  self.force, Image.BILINEAR)
        mask = _resize_keep_aspect(mask, self.force, Image.NEAREST)

        if not self.is_val and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        x = self.to_tensor(img); x = self.norm(x)

        mask_np = np.array(mask, dtype= np.uint8)
        mask_np[mask_np == 11] = 255
        y = torch.from_numpy(mask_np).long()
        return x, y, ip