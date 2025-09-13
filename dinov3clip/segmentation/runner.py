import os, glob
from pathlib import Path
from dinov3clip.segmentation.inferencer import segment_image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

def _is_image(p):
    return Path(p).suffix.lower() in IMG_EXTS

def seg(input_path, out= None, ckpt= None, *, prompt= None):

    input_path = str(input_path)

    if os.path.isdir(input_path):
        if out:
            outdir = out
        else:
            input_file = Path(input_path)
            parent_dir = input_file.parent
            original_name = input_file.name
            seg_dir_name = original_name + "_seg"
            outdir = parent_dir / seg_dir_name

        outdir = Path(outdir)
        images = []

        for ext in IMG_EXTS:
            images.extend(glob.glob(os.path.join(input_path, "**", f"*{ext}"), recursive= True))
        images = sorted(images)

        wrote = 0

        for ip in images:
            rel = os.path.relpath(ip, input_path)
            noext = os.path.splitext(rel)[0]
            op = outdir / f"{noext}_seg.png"
            op.parent.mkdir(parents= True, exist_ok= True)
            segment_image(ip, str(op), ckpt_path= ckpt, prompt= prompt)
            wrote += 1

        print(f"wrote {wrote} mask to {outdir}")
        return str(outdir)

    if not _is_image(input_path):
        raise ValueError(f"Not a image file: {input_path}")

    if out:
        out_path = out
        
    else:
        input_file = Path(input_path)
        parent_dir = input_file.parent
        original_name = input_file.stem
        seg_filename = original_name + "_seg.png"
        out_path = str(parent_dir / seg_filename)

    Path(out_path).parent.mkdir(parents= True, exist_ok= True)
    segment_image(input_path, out_path, ckpt_path=ckpt, prompt=prompt)
    print(f"saved {out_path}")
    return out_path
