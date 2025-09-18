import os, glob
from pathlib import Path
from dinov3clip.segmentation.inference.inferencer import ( segment_image, segment_image_open_vocab,
    CITYSCAPES_19, CAMVID_11, PASCAL_VOC_21, ALIASES_FOR_TEXT
)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

def _is_image(p):
    return Path(p).suffix.lower() in IMG_EXTS

def _to_vocab(prompt):
    if prompt is None:
        return None
    
    if isinstance(prompt, dict):
        if len(prompt) > 0:
            return prompt
        else:
            return None
    
    if isinstance(prompt, (list, tuple)):
        valid_items = []
        for item in prompt:
            item_str = str(item)
            cleaned = item_str.strip()
            if cleaned:
                valid_items.append(cleaned)
        
        if valid_items:
            return valid_items
        else:
            return None
    
    prompt_str = str(prompt).strip()
    if not prompt_str:
        return None

    comma_parts = []
    for part in prompt_str.split(","):
        cleaned_part = part.strip()
        comma_parts.append(cleaned_part)

    if len(comma_parts) == 1:
        space_parts = prompt_str.split()
        parts_to_use = space_parts
    else:
        parts_to_use = comma_parts

    final_parts = []
    for part in parts_to_use:
        if part:
            final_parts.append(part)

    if final_parts:
        return final_parts
    else:
        return None

def _canon(s):
    cleaned = str(s).strip().lower()
    if cleaned in ALIASES_FOR_TEXT:
        return ALIASES_FOR_TEXT[cleaned]
    else:
        return cleaned

all_names = CITYSCAPES_19 + CAMVID_11 + PASCAL_VOC_21
KNOWN = set()
for n in all_names:
    canonized = _canon(n)
    KNOWN.add(canonized)
    
def seg(input_path, out=None, ckpt=None, *, prompt=None, thresh=None, ema=True, min_side=1024, device=None):
    input_path = str(input_path)
    vocab = _to_vocab(prompt)
    
    def _can_use_pretrained_heads(vocab_dict):
        if vocab_dict is None:
            return True
        
        if isinstance(vocab_dict, dict):
            tokens = list(vocab_dict.keys())
        else:
            tokens = list(vocab_dict)
        
        if len(tokens) == 0:
            return True
        
        for token in tokens:
            canonized = _canon(token)
            if canonized not in KNOWN:
                return False
        return True

    if os.path.isdir(input_path):
        if out:
            output_dir = Path(out)
        else:
            parent = Path(input_path).parent
            folder_name = Path(input_path).name
            output_dir = parent / (folder_name + "_seg")
        
        image_files = []
        for ext in IMG_EXTS:
            search_pattern = os.path.join(input_path, "**", f"*{ext}")
            found_files = glob.glob(search_pattern, recursive=True)
            image_files.extend(found_files)
        
        image_files = sorted(image_files)

        files_written = 0
        for image_file in image_files:
            relative_path = os.path.relpath(image_file, input_path)
            name_without_ext = os.path.splitext(relative_path)[0]
            output_file = output_dir / f"{name_without_ext}_seg.png"
            output_file.parent.mkdir(parents=True, exist_ok=True)

            if _can_use_pretrained_heads(vocab):
                segment_image(image_file, str(output_file), ckpt_path=ckpt, prompt=prompt, 
                            dino_min=min_side, device=device, ema=ema, thresh=thresh)
            else:
                segment_image_open_vocab(
                    image_file, str(output_file), vocab,
                    ckpt_path=ckpt, thresh=thresh, ema=ema, dino_min=min_side, device=device
                )
            files_written += 1
        
        print(f"wrote {files_written} masks to {output_dir}")
        return str(output_dir)
    
    if not _is_image(input_path):
        raise ValueError(f"Not an image file: {input_path}")

    if out:
        output_path = out
    else:
        input_stem = Path(input_path).stem
        output_path = str(Path(input_path).with_name(input_stem + "_seg.png"))
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    if prompt is None:
        segment_image(
            input_path, output_path,
            ckpt_path=ckpt, prompt=None,
            dino_min=min_side, device=device, ema=ema, thresh=thresh
        )
    elif _can_use_pretrained_heads(vocab):
        segment_image(
            input_path, output_path,
            ckpt_path=ckpt, prompt=prompt,
            dino_min=min_side, device=device, ema=ema, thresh=thresh
        )
    else:
        segment_image_open_vocab(
            input_path, output_path, vocab,
            ckpt_path=ckpt, thresh=thresh, ema=ema, dino_min=min_side, device=device
        )

    print(f"saved {output_path}")
    return output_path