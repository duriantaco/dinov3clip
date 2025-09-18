# dinov3clip/segmentation/aug_ops.py
from __future__ import annotations
from PIL import Image, ImageFilter, ImageDraw, ImageOps
from torchvision import transforms
import random

def _round_to_multiple(v, m = 16):
    return max(m, ((int(v) + m - 1) // m) * m)

def _compute_target_wh(orig_w, orig_h, short_side):
    if orig_h < orig_w:
        new_h = short_side
        new_w = int(round(orig_w * short_side / orig_h))
    else:
        new_w = short_side
        new_h = int(round(orig_h * short_side / orig_w))
    return _round_to_multiple(new_w, 16), _round_to_multiple(new_h, 16)

def _resize_keep_aspect_pair(img, mask, short):
    if img.height < img.width:
        nh = short
        nw = int(round(img.width * short / img.height))
    else:
        nw = short
        nh = int(round(img.height * short / img.width))
    nw = _round_to_multiple(nw, 16); nh = _round_to_multiple(nh, 16)

    return img.resize((nw, nh), Image.BILINEAR), mask.resize((nw, nh), Image.NEAREST)

def _crop_or_pad_to(img, mask, tw, th, ignore_index):
    w, h = img.size
    pl = max(0, (tw - w)//2)
    pt = max(0, (th - h)//2)
    pr = max(0, tw - (w + pl)) 
    pb = max(0, th - (h + pt))
    if pl or pt or pr or pb:
        canvas_img = Image.new("RGB", (w+pl+pr, h+pt+pb), (0,0,0))
        canvas_msk = Image.new("L", (w+pl+pr, h+pt+pb), ignore_index)
        canvas_img.paste(img, (pl, pt)); canvas_msk.paste(mask, (pl, pt))
        img, mask = canvas_img, canvas_msk
        w, h = img.size
        
    if w > tw or h > th:
        x0 = 0 if w == tw else random.randint(0, w - tw)
        y0 = 0 if h == th else random.randint(0, h - th)
        img = img.crop((x0, y0, x0+tw, y0+th))
        mask = mask.crop((x0, y0, x0+tw, y0+th))
    return img, mask

def _color_jitter(img, p=0.8, b=0.4, c=0.4, s=0.2, h=0.05):
    if random.random() < p:
        img = transforms.ColorJitter(brightness=b, contrast=c, saturation=s, hue=h)(img)
    return img

def _gray(img, p=0.1):
    if random.random() < p:
        img = ImageOps.grayscale(img).convert("RGB")
    return img

def _blur(img, p=0.2, rmin=0.1, rmax=2.0):
    if random.random() < p:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(rmin, rmax)))
    return img

def _cutout(img, p=0.3, holes=(1,2), rel_size=(0.05, 0.15)):
    if random.random() >= p:
        return img
    
    draw = ImageDraw.Draw(img)
    W, H = img.size
    n = random.randint(holes[0], holes[1])

    for _ in range(n):
        rw = int(W * random.uniform(*rel_size))
        rh = int(H * random.uniform(*rel_size))
        x0 = random.randint(0, max(0, W - rw))
        y0 = random.randint(0, max(0, H - rh))
        draw.rectangle([x0, y0, x0+rw, y0+rh], fill=(0,0,0))
    return img

def augment_pair(img: Image.Image, mask: Image.Image, *,
                 short_side,
                 ignore_index = 255,
                 scale=(0.9, 1.1),
                 hflip_prob = 0.5,
                 color_prob = 0.8,
                 gray_prob = 0.1,
                 blur_prob = 0.2,
                 cutout_prob = 0.3):

    s = random.uniform(scale[0], scale[1])
    img, mask = _resize_keep_aspect_pair(img, mask, max(16, int(round(short_side * s))))

    if random.random() < hflip_prob:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

    img = _color_jitter(img, p=color_prob)
    img = _gray(img, p=gray_prob)
    img = _blur(img, p=blur_prob)
    img = _cutout(img, p=cutout_prob)

    tw, th = _compute_target_wh(img.size[0], img.size[1], short_side)
    img, mask = _crop_or_pad_to(img, mask, tw, th, ignore_index=ignore_index)
    return img, mask
