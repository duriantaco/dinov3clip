import argparse
from dinov3clip.adapter.commands import cmd_infer, cmd_label, cmd_eval_coco
from dinov3clip.segmentation.runner import seg as seg_cmd
import torch
from pathlib import Path

def _resolve_ckpt(user_ckpt, default_file):
    if user_ckpt:
        return user_ckpt
    pkg = Path(__file__).resolve().parents[1] / default_file
    if pkg.is_file():
        return str(pkg)
    
    root = Path(__file__).resolve().parents[1] / default_file
    return str(root)

def _auto_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def infer_cmd(ns):
    return cmd_infer(
        ckpt= ns.ckpt,
        image= ns.image,
        texts= ns.texts,
        device= ns.device,
        out= ns.out,
        topk= ns.topk,
        softmax= ns.softmax,
        temp= ns.temp,
    )

def label_cmd(ns):
    return cmd_label(
        ckpt= ns.ckpt,
        image= ns.image,
        device= ns.device,
        classes_file= ns.classes_file,
        texts= ns.texts,
        out= ns.out,
        topk= ns.topk,
        softmax= ns.softmax,
        temp= ns.temp,
        min_score= ns.min_score,
    )

def eval_coco_cmd(ns):
    return cmd_eval_coco(
        ckpt= ns.ckpt,
        val_images= ns.val_images,
        captions_json= ns.captions_json,
        device= ns.device,
        max_images= ns.max_images,
    )

def score_cmd(ns):
    ckpt_path = _resolve_ckpt(ns.ckpt, "adapter.pt")
    
    device = ns.device
    if device is None:
        device = _auto_device()
    
    topk = ns.topk
    if topk is None:
        topk = 3
    
    temp = ns.temp
    if temp is None:
        temp = 1.0
    
    softmax = bool(ns.softmax)
    
    args = argparse.Namespace(
        ckpt= ckpt_path,
        image= ns.image,
        texts= ns.texts,
        device= device,
        out= ns.out,
        topk= topk,
        softmax= softmax,
        temp= temp,
    )
    
    return args

def tag_cmd(ns):
    ckpt_path = _resolve_ckpt(ns.ckpt, "adapter.pt")
    
    device = ns.device
    if device is None:
        device = _auto_device()
    
    topk = ns.topk
    if topk is None:
        topk = 5
    
    temp = ns.temp
    if temp is None:
        temp = 0.02
    
    min_score = ns.min_score
    if min_score is None:
        min_score = 0.0
    
    softmax = bool(ns.softmax)
    
    args = argparse.Namespace(
        ckpt= ckpt_path,
        image= ns.image,
        device= device,
        classes_file= ns.classes_file,
        texts= ns.texts,
        out= ns.out,
        topk= topk,
        softmax= softmax,
        temp= temp,
        min_score=min_score,
    )
    
    return cmd_label(args)

def handle_seg_command(ns):
    res = seg_cmd(ns.input, ns.out, ns.ckpt, prompt=ns.prompt, thresh=ns.thresh)
    return res
    
def build_parser():
    p = argparse.ArgumentParser("dinov3clip")
    sub = p.add_subparsers(dest= "cmd", required= True)

    pi = sub.add_parser("infer", help= "score image vs texts")
    pi.add_argument("--ckpt", required= True)
    pi.add_argument("--image", required= True)
    pi.add_argument("--texts", nargs="+", required= True)
    pi.add_argument("--device", choices= ["cuda","cpu"], default= "cuda")
    pi.add_argument("--out")
    pi.add_argument("--topk", type= int, default= 3)
    pi.add_argument("--softmax", action= "store_true")
    pi.add_argument("--temp", type= float, default= 1.0)
    pi.set_defaults(func= infer_cmd)

    pl = sub.add_parser("label", help= " open-vocab labelling")
    pl.add_argument("--ckpt", required= True)
    pl.add_argument("--image", required= True)
    pl.add_argument("--device", choices= ["cuda","cpu"], default= "cuda")
    pl.add_argument("--classes-file")
    pl.add_argument("--texts", nargs="+")
    pl.add_argument("--out")
    pl.add_argument("--topk", type= int, default= 3)
    pl.add_argument("--softmax", action= "store_true")
    pl.add_argument("--temp", type= float, default= 1.0)
    pl.add_argument("--min-score", type= float, default= 0.0)
    pl.set_defaults(func= label_cmd)

    pe = sub.add_parser("eval-coco", help= "evaluate on COCO retrieval")
    pe.add_argument("--ckpt", required= True)
    pe.add_argument("--val-images", required= True)
    pe.add_argument("--captions-json", required= True)
    pe.add_argument("--device", choices= ["cuda","cpu"], default= "cuda")
    pe.add_argument("--max-images", type=int, default= 5000)
    pe.set_defaults(func= eval_coco_cmd)

    ps = sub.add_parser("score")
    ps.add_argument("image")
    ps.add_argument("texts", nargs= "+")
    ps.add_argument("--ckpt")
    ps.add_argument("--out")
    ps.add_argument("--device", choices= ["cuda","cpu"])
    ps.add_argument("--topk", type= int)
    ps.add_argument("--softmax", action= "store_true")
    ps.add_argument("--temp", type= float)
    ps.set_defaults(func= score_cmd)

    pt = sub.add_parser("tag", help= "simple open-vocab labelling")
    pt.add_argument("image")
    pt.add_argument("--classes-file")
    pt.add_argument("--texts", nargs= "+")
    pt.add_argument("--ckpt") 
    pt.add_argument("--out")
    pt.add_argument("--device", choices= ["cuda","cpu"])
    pt.add_argument("--topk", type= int)
    pt.add_argument("--softmax", action= "store_true")
    pt.add_argument("--temp", type= float)
    pt.add_argument("--min-score", type= float)
    pt.set_defaults(func= tag_cmd)

    sg = sub.add_parser("seg", help= "seg an image or entire dir")
    sg.add_argument("input")
    sg.add_argument("--out") 
    sg.add_argument("--ckpt")
    sg.add_argument("--prompt", help='Comma or space separated classes, e.g. "car" or "car, bus, person"')
    sg.add_argument("--thresh", type=float, help="Confidence threshold in [0,1]; if omitted, adaptive quantile is used.")

    sg.set_defaults(func= handle_seg_command)

    return p

def main():
    ns = build_parser().parse_args()
    return ns.func(ns)
