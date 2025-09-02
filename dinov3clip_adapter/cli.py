import argparse
from .commands import cmd_infer, cmd_label, cmd_eval_coco

def main():
    p = argparse.ArgumentParser("dinov3clip")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("infer")
    pi.add_argument("--ckpt", required=True)
    pi.add_argument("--image", required=True)
    pi.add_argument("--texts", nargs="+", required=True)
    pi.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    pi.add_argument("--out")
    pi.add_argument("--topk", type=int, default=3)
    pi.add_argument("--softmax", action="store_true")
    pi.add_argument("--temp", type=float, default=1.0)

    pl = sub.add_parser("label")
    pl.add_argument("--ckpt", required=True)
    pl.add_argument("--image", required=True)
    pl.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    pl.add_argument("--classes-file")
    pl.add_argument("--texts", nargs="+")
    pl.add_argument("--out")
    pl.add_argument("--topk", type=int, default=3)
    pl.add_argument("--softmax", action="store_true")
    pl.add_argument("--temp", type=float, default=1.0)
    pl.add_argument("--min-score", type=float, default=0.0)

    pe = sub.add_parser("eval-coco")
    pe.add_argument("--ckpt", required=True)
    pe.add_argument("--val-images", required=True)
    pe.add_argument("--captions-json", required=True)
    pe.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    pe.add_argument("--max-images", type=int, default=5000)

    args = p.parse_args()

    if args.cmd == "infer":
        cmd_infer(args.ckpt, args.image, args.texts, args.device, args.out, args.topk, args.softmax, args.temp)

    elif args.cmd == "label":
        cmd_label(args.ckpt, args.image, args.device, args.classes_file, args.texts, args.out, args.topk, args.softmax, args.temp, args.min_score)
    
    else: 
        cmd_eval_coco(args.ckpt, args.val_images, args.captions_json, args.device, args.max_images)
