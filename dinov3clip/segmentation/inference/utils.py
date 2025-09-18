import torch
import torch.nn.functional as F
import numpy as np
from dinov3clip.segmentation.inference.constants import ALIASES_FOR_TEXT

def _canonize_term(t):
    cleaned = t.strip().lower()
    if cleaned in ALIASES_FOR_TEXT:
        return ALIASES_FOR_TEXT[cleaned]
    else:
        return cleaned
        
def clip_dim_of(model):
    if hasattr(model, "text_projection"): 
        return model.text_projection.shape[1]
    
    if hasattr(model, "embed_dim"): 
        return model.embed_dim
    
    return 768

def to_tensor_norm(img_pil):
    arr = np.asarray(img_pil.convert("RGB")).astype(np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2,0,1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std  = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (x - mean) / std

def keep_aspect_min_side_round16(x, min_side):
    batch_size, channels, height, width = x.shape
    
    smaller_side = min(height, width)
    scale_factor = float(min_side) / float(smaller_side)
    
    scaled_height = int(round(height * scale_factor))
    scaled_width = int(round(width * scale_factor))
    
    final_height = ((scaled_height + 15) // 16) * 16
    final_width = ((scaled_width + 15) // 16) * 16
    
    return F.interpolate(x, size=(final_height, final_width), mode="bilinear", align_corners=False)

def sort_by_int(s):
    return int(s)

def _extract_head_state_dict(state_dict, wanted_num_classes):
    prefixes = []
    for k in state_dict.keys():
        if '.' in k:
            first_part = k.split('.', 1)[0]
            if first_part.isdigit():
                prefixes.append(first_part)
    
    prefixes = list(set(prefixes))
    prefixes.sort(key=sort_by_int)

    for pref in prefixes:
        wkey = f"{pref}.pred.weight"
        if wkey in state_dict and getattr(state_dict[wkey], "shape", [None])[0] == wanted_num_classes:
            sub = {k.split('.', 1)[1]: v
                   for k, v in state_dict.items()
                   if k.startswith(f"{pref}.")}
            return int(pref), sub

    if "pred.weight" in state_dict and getattr(state_dict["pred.weight"], "shape", [None])[0] == wanted_num_classes:
        return None, state_dict

    return None, None

def make_palette_voc(n):
    pal = []
    for j in range(n):
        lab = j; r = g = b = 0; i = 0
        while lab:
            r |= (lab & 1) << (7 - i)
            g |= ((lab >> 1) & 1) << (7 - i)
            b |= ((lab >> 2) & 1) << (7 - i)
            lab >>= 3; i += 1
        pal.append((r, g, b))
    return pal