import os, argparse, numpy as np
from PIL import Image

IGNORE = 255

def load_mask(path):
    mask_array = np.array(Image.open(path))
    if mask_array.ndim != 2:
        return None
    if mask_array.dtype != np.uint8:
        return None
    return mask_array

def fast_hist(true, pred, K, ignore_index=IGNORE):
    m = (true != ignore_index)
    t = true[m].astype(np.int64)
    p = pred[m].astype(np.int64)
    v = (t >= 0) & (t < K)
    t = t[v]
    p = p[v]

    combined = K * t + p
    counts = np.bincount(combined, minlength=K*K)
    histogram = counts.reshape(K, K)
    return histogram

def metrics_from_hist(H):
    tp = np.diag(H)
    fp = H.sum(0) - tp
    fn = H.sum(1) - tp
    den = tp + fp + fn
    iou = np.where(den > 0, tp / np.maximum(den, 1), np.nan)
    miou = float(np.nanmean(iou))
    pixacc = float(tp.sum() / max(H.sum(), 1))
    freq = H.sum(1) / max(H.sum(), 1)
    fwiou = float(np.nansum(freq * iou))
    
    return miou, iou, pixacc, fwiou

def read_list(lst_path):
    with open(lst_path, "r") as f:
        ids = []
        for line in f:
            stripped = line.strip()
            if stripped:
                basename = os.path.basename(stripped)
                stem = os.path.splitext(basename)[0]
                ids.append(stem)
    return ids

def main():
    ap = argparse.ArgumentParser("CamVid mIoU")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--K", type=int, default=11)
    ap.add_argument("--list")
    args = ap.parse_args()

    if args.list and os.path.isfile(args.list):
        stems = set(read_list(args.list))
    else:
        stems = set()
        for filename in os.listdir(args.gt):
            if filename.endswith(".png"):
                stem = os.path.splitext(filename)[0]
                stems.add(stem)

    H = np.zeros((args.K, args.K), dtype=np.int64)
    matched, missing = 0, []

    for s in sorted(stems):
        g = os.path.join(args.gt, f"{s}.png")
        p = os.path.join(args.pred, f"{s}.png")
        if not os.path.exists(g):
            continue

        if not os.path.exists(p):
            alt = os.path.join(args.pred, f"{s}_labelIds.png")
            if os.path.exists(alt):
                p = alt
            else:
                missing.append(s)
                continue

        gt = load_mask(g)
        pr = load_mask(p)
        if pr.shape != gt.shape:
            pr = np.array(Image.fromarray(pr).resize(gt.shape[::-1], Image.NEAREST))
        H += fast_hist(gt, pr, args.K)
        matched += 1

    if matched == 0:
        raise SystemExit("No matching predictions found. Check filenames and --pred path.")

    miou, percls, pixacc, fwiou = metrics_from_hist(H)
    print(f"images={matched}  mIoU={miou:.4f}  pixelAcc={pixacc:.4f}  fwIoU={fwiou:.4f}")
    print("per-class IoU:", np.array2string(percls, precision=4, suppress_small=True))
    if missing:
        shown_missing = missing[:10]
        print(f"Missing {len(missing)} predictions (showing up to 10): {shown_missing}")

if __name__ == "__main__":
    main()
