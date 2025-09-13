import torch
import copy

def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jacc = 1. - inter / union.clamp(min=1.)

    if gt_sorted.numel() > 1:
        jacc[1:] = jacc[1:] - jacc[:-1]

    return jacc

def lovasz_softmax_flat(probs, labels, ignore_index= 255):
    B,K,H,W = probs.shape
    probs = probs.permute(0,2,3,1).contiguous().view(-1, K)
    labels = labels.view(-1)
    valid = labels != ignore_index

    if valid.sum() == 0: 
        return probs.sum()*0.0
    
    probs = probs[valid] 
    labels = labels[valid]
    losses=[]

    for c in range(K):
        fg = (labels==c).float()

        if fg.sum()==0: 
            continue

        pc = probs[:, c]
        errors = (fg - pc).abs()
        err_sorted, perm = torch.sort(errors, descending= True)
        fg_sorted = fg[perm]
        grad = _lovasz_grad(fg_sorted)
        loss = torch.dot(err_sorted, grad)
        losses.append(loss)

    if losses:
        return torch.stack(losses).mean()
    else:
        return probs.sum() * 0.0

def fast_hist(true, pred, num_classes, ignore_index= 255):
    true = true.view(-1)
    pred = pred.view(-1)
    mask = (true != ignore_index)
    true = true[mask]
    pred = pred[mask].clamp(0, num_classes - 1)
    idx = true * num_classes + pred
    hist = torch.bincount(idx, minlength= num_classes * num_classes).reshape(num_classes, num_classes).float()
    return hist

def compute_scores(hist):
    diagonal = torch.diag(hist)
    union = hist.sum(1) + hist.sum(0) - diagonal
    iu = diagonal / torch.clamp(union, min=1.0)
    miou = torch.nanmean(iu)
    
    ### pixel accuracy
    correct_pixels = diagonal.sum()
    total_pixels = hist.sum()
    acc = correct_pixels / torch.clamp(total_pixels, min=1.0)
    
    ### per class accuracy
    class_totals = hist.sum(1)
    acc_cls = diagonal / torch.clamp(class_totals, min=1.0)
    macc = torch.nanmean(acc_cls)
    
    miou_val = miou.item()
    macc_val = macc.item()
    acc_val = acc.item()
    iu_list = iu.detach().cpu().tolist()
    
    return miou_val, macc_val, acc_val, iu_list

def clone_as_teacher(module):
    t = copy.deepcopy(module).eval()

    for p in t.parameters():
        p.requires_grad = False
    return t

@torch.no_grad()
def ema_update(student, teacher, decay):
    ts = teacher.state_dict()
    ss = student.state_dict()
    for k in ts.keys():
        t = ts[k]
        s = ss[k]
        if torch.is_floating_point(t):
            t.mul_(decay).add_(s.detach(), alpha=1.0 - decay)
        else:
            t.copy_(s)