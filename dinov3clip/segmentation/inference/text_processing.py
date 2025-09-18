import torch
import torch.nn.functional as F
from dinov3clip.segmentation.inference.constants import TEMPLATES
from dinov3clip.segmentation.inference.utils import _canonize_term

@torch.no_grad()
def _best_label_space(prompts, clip_model, tokenizer, available_sets, device):
    if prompts is None:
        return None
    
    if isinstance(prompts, str):
        parts = prompts.replace(",", " ").split()
        stripped_parts = []
        for s in parts:
            cleaned = s.strip()
            if cleaned:
                stripped_parts.append(cleaned)
        toks = stripped_parts
    else:
        toks = []
        for p in prompts:
            p_str = str(p).strip()
            if p_str:
                toks.append(p_str)
    
    if len(toks) == 0:
        return None
    
    canonized_toks = []
    for p in toks:
        canonized_toks.append(_canonize_term(p))
    toks = canonized_toks

    p_emb = F.normalize(clip_model.encode_text(tokenizer(toks).to(device)), dim=-1)

    bestK, bestScore = None, -1.0
    for K, names in available_sets.items():
        names_norm = []
        for n in names:
            names_norm.append(_canonize_term(n))

        l_emb = F.normalize(clip_model.encode_text(tokenizer(names_norm).to(device)), dim=-1)
        sims = p_emb @ l_emb.t()
        score = sims.max(dim=1).values.mean().item()
        
        if score > bestScore:
            bestK, bestScore = K, score
    return bestK

@torch.no_grad()
def build_text_bank(vocab, clip_model, tokenizer, device, templates=TEMPLATES):

    if isinstance(vocab, dict):
        canon_names = list(vocab.keys())

        embs = []
        for name in canon_names:
            phrases = []
            aliases = vocab[name] if isinstance(vocab[name], (list, tuple)) else []
            for raw in [name] + list(aliases):
                for t in templates:
                    phrases.append(t.format(raw))
                    
            toks = tokenizer(phrases).to(device)
            e = F.normalize(clip_model.encode_text(toks), dim=-1)
            e = F.normalize(e.mean(0, keepdim=True), dim=-1)
            embs.append(e)
        canon_embs = torch.cat(embs, dim=0)
    else:
        canon_names = list(vocab)

        embs = []
        for name in canon_names:
            phrases = []
            for t in templates:
                formatted = t.format(name)
                phrases.append(formatted)

            toks = tokenizer(phrases).to(device)
            e = F.normalize(clip_model.encode_text(toks), dim=-1)
            e = F.normalize(e.mean(0, keepdim=True), dim=-1)
            embs.append(e)
        canon_embs = torch.cat(embs, dim=0)
    return canon_names, canon_embs

@torch.no_grad()
def encode_class_texts(names, clip_model, tokenizer, device):

    embs = []
    for name in names:
        texts = []
        for template in TEMPLATES:
            formatted_text = template.format(name)
            texts.append(formatted_text)

        toks = tokenizer(texts).to(device)
        e = F.normalize(clip_model.encode_text(toks), dim=-1)
        e = e.mean(0, keepdim=True)
        e = F.normalize(e, dim=-1)
        embs.append(e)

    return torch.cat(embs, dim=0)

@torch.no_grad()
def match_prompt_to_labels(prompts, label_names, clip_model, tokenizer, device):
    if isinstance(prompts, str):
        prompt_parts = prompts.split(",")
        cleaned_prompts = []

        for part in prompt_parts:
            cleaned = part.strip()
            if cleaned:
                cleaned_prompts.append(cleaned)
        prompts = cleaned_prompts

    p_tok = tokenizer(prompts).to(device)
    p_emb = F.normalize(clip_model.encode_text(p_tok), dim=-1)
    l_tok = tokenizer(label_names).to(device)
    l_emb = F.normalize(clip_model.encode_text(l_tok), dim=-1)
    sims = p_emb @ l_emb.t()
    keep_idx = sims.argmax(dim=1).unique(sorted=True)
    return keep_idx.tolist()

@torch.no_grad()
def _topk_confusables(target, pool, clip_model, tokenizer, device, k=12):
    target = _canonize_term(target)
    cand = []
    for x in pool:
        canon_x = _canonize_term(x)
        if canon_x != target:
            cand.append(canon_x)
    
    if len(cand) == 0:
        return []
    
    target_tokens = tokenizer([target]).to(device)
    q = clip_model.encode_text(target_tokens)
    q = F.normalize(q, dim=-1)
    
    cand_tokens = tokenizer(cand).to(device)
    C = clip_model.encode_text(cand_tokens)
    C = F.normalize(C, dim=-1)
    
    sims = q @ C.t()
    sims = sims.squeeze(0)
    
    order = torch.argsort(sims, descending=True)
    top_k = min(k, len(cand))
    order = order[:top_k]
    order = order.tolist()
    
    result = []
    for i in order:
        result.append(cand[i])
    return result
