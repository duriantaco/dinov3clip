import os, torch, torch.nn as nn, torch.nn.functional as F
from torchvision import transforms
from transformers import AutoModel

class Adapter(nn.Module):
    def __init__(self, in_dim, out_dim, width=0):
        super().__init__()

        if width <= 0:
            self.net = nn.Sequential(nn.Linear(in_dim, out_dim), 
                                     nn.LayerNorm(out_dim))
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, width), 
                nn.GELU(),
                nn.Linear(width, out_dim), 
                nn.LayerNorm(out_dim)
            )

    def forward(self, x): 
        return self.net(x)

class DinoHF(nn.Module):
    def __init__(self, model_id, hf_token= None, device = "cuda"):
        super().__init__()

        #self.model = AutoModel.from_pretrained(model_id, token=hf_token, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(model_id, token=hf_token, trust_remote_code=True)
        self.model.to(device).eval().requires_grad_(False)
        hidden = getattr(self.model.config, "hidden_size", None)
        
        if hidden is not None:
            self.out_dim = hidden
        else:
            self.out_dim = None

    @torch.no_grad()
    def forward(self, pixel_values):
        out = self.model(pixel_values=pixel_values, return_dict=True)
        
        if getattr(out, "pooler_output", None) is not None:
            z = out.pooler_output
        else:
            z = out.last_hidden_state[:, 0]
        return z

def make_dino_transform(size = 224):
    return transforms.Compose([
        transforms.Resize((size, size), antialias= True), #smooooth 
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

def amp_setup():
    if not torch.cuda.is_available():
        return {
            'enabled': False,
            'device_type': 'cpu',
            'dtype': torch.float16,
            'use_scaler': False
        }
    
    # major_version, minor_version = torch.cuda.get_device_capability()
    major_version, _ = torch.cuda.get_device_capability()

    has_modern_gpu = major_version >= 8
    
    if has_modern_gpu:
        data_type = torch.bfloat16
        needs_scaler = False
    else:
        data_type = torch.float16
        needs_scaler = True
    
    return {
        'enabled': True,
        'device_type': 'cuda',
        'dtype': data_type,
        'use_scaler': needs_scaler
    }

def encode_clip_img(clip_model, x):
    with torch.no_grad():
        e = clip_model.encode_image(x)
        e = F.normalize(e, dim=-1)
    return e
