import random, torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader

IMG_EXTS = {".jpg", ".jpeg", ".JPEG", ".png", ".bmp", ".webp"}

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
        self.paths = paths 
        self.clip_preprocess = clip_preprocess
    
    def __len__(self): 
        return len(self.paths)
    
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

        for im in pil_imgs:
            transformed = dino_tf(im)
            dino_px.append(transformed)
        dino_px = torch.stack(dino_px, 0)

        return clip_batch, dino_px
    return collate

def build_loader(paths, clip_preprocess, dino_tf, batch, workers, prefetch, pin= True):
    ds = ImgDataset(paths, clip_preprocess)

    return DataLoader(
        ds, 
        batch_size=batch, 
        shuffle=True,
        num_workers=workers, 
        pin_memory=pin, 
        drop_last=True,
        persistent_workers=(workers > 0), 
        prefetch_factor=prefetch,
        collate_fn=make_collate_fn(dino_tf),
    )
