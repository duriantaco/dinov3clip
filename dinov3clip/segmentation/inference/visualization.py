import numpy as np
from PIL import Image, ImageDraw, ImageFont

def colorize_mask(mask, palette):
    mask = mask.astype(np.uint8)
    h, w  = mask.shape
    out = np.zeros((h, w, 3), dtype= np.uint8)

    for i, (r, g, b) in enumerate(palette):
        out[mask==i] = (r, g, b)
    return Image.fromarray(out)

def overlay(img_rgb, mask_rgb, alpha=0.55):
    image_array = np.asarray(img_rgb).astype(np.float32)
    mask_array = np.asarray(mask_rgb).astype(np.float32)
    
    blended = (1 - alpha) * image_array + alpha * mask_array
    
    clamped = np.clip(blended, 0, 255)
    pixel_data = clamped.astype(np.uint8)
    
    return Image.fromarray(pixel_data)

def overlay_selected(img_rgb, pred_labels, chosen_ids, palette, alpha=0.55):
    image_array = np.asarray(img_rgb).astype(np.float32)
    
    color_overlay = np.zeros_like(image_array, dtype=np.float32)
    selection_mask = np.zeros((image_array.shape[0], image_array.shape[1]), dtype=bool)

    for class_id in chosen_ids:
        class_mask = (pred_labels == class_id)
        selection_mask |= class_mask
        
        red, green, blue = palette[class_id]
        color_overlay[class_mask] = (red, green, blue)

    mask_3d = selection_mask[..., None].astype(np.float32)
    
    blended = image_array * (1 - alpha * mask_3d) + color_overlay * (alpha * mask_3d)
    
    clamped = np.clip(blended, 0, 255)
    pixel_data = clamped.astype(np.uint8)
    
    return Image.fromarray(pixel_data)

def _draw_class_labels(canvas: Image.Image, pred_np, names, palette, min_pixels=300, font_size=None):

    draw = ImageDraw.Draw(canvas)
    W, H = canvas.size

    if font_size is None:
        font_size = max(20, min(80, int(0.04 * min(W, H))))

    font = ImageFont.load_default()

    for cid in np.unique(pred_np):
        if cid == 255:
            continue
        mask = (pred_np == cid)
        if mask.sum() < min_pixels:
            continue

        ys, xs = np.nonzero(mask)
        cy = int(np.mean(ys)); cx = int(np.mean(xs))
        label = names[int(cid)]

        palette_index = int(cid) % len(palette)
        color = palette[palette_index]
        fill_color = []
        for c in color:
            fill_color.append(int(c))
        fill_color = tuple(fill_color)

        stroke_width = max(2, font_size // 10)

        draw.text((cx, cy), label,
                fill=fill_color,
                font=font,
                stroke_width=stroke_width,
                stroke_fill=(0, 0, 0))

    return canvas

def overlay_from_pred(img_rgb, pred_np, palette, alpha=0.55, ignore=255):
    img = np.asarray(img_rgb).astype(np.float32)
    out = img.copy()

    for cid, color in enumerate(palette):
        m = (pred_np == cid)

        if not np.any(m):
            continue
        col = np.array(color, dtype=np.float32)
        out[m] = img[m] * (1.0 - alpha) + col * alpha
        
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

def overlay_confidence(img_rgb, idx_np, conf_np, palette, *, alpha_min=0.15, alpha_max=0.80, ignore=255):
    img = np.asarray(img_rgb).astype(np.float32)
    h, w = idx_np.shape

    color_img = np.zeros_like(img)
    for cid, color in enumerate(palette):
        m = (idx_np == cid)
        if np.any(m):
            color_img[m] = np.array(color, dtype=np.float32)

    conf = np.clip(conf_np, 0.0, 1.0).astype(np.float32)
    alpha = alpha_min + (alpha_max - alpha_min) * conf
    alpha3 = alpha[..., None]

    valid = (idx_np != ignore)
    out = img.copy()
    out[valid] = img[valid] * (1.0 - alpha3[valid]) + color_img[valid] * alpha3[valid]

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
