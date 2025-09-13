from transformers import AutoModel
from pathlib import Path
import torch
import torch.nn as nn

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps= 1e-6):
        super().__init__()

        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.ln(x)
        return x.permute(0, 3, 1, 2)

class PixelAdapter(nn.Module):
    def __init__(self, in_dim, out_dim, width= 2048):
        super().__init__()

        self.has_width = width and width > 0
        
        if self.has_width:
            self.conv1 = nn.Conv2d(in_dim, width, kernel_size=1, bias=True)
            self.act = nn.GELU()
            self.conv2 = nn.Conv2d(width, out_dim, kernel_size=1, bias=True)
        
        else:
            self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=True)
        
        self.ln = LayerNorm2d(out_dim)

    def forward(self, feat_bchw):

        if self.has_width:
            y = self.conv1(feat_bchw) 
            y = self.act(y)
            y = self.conv2(y)

        else:
            y = self.conv(feat_bchw)

        return self.ln(y)

class BNHead(nn.Module):
    def __init__(self, in_dim, num_classes, each= 256, mid= 256, out_mid= 128):
        super().__init__()
        
        self.br1 = nn.Sequential(nn.Conv2d(in_dim, each, 1, padding=0, bias=False),
                                 nn.BatchNorm2d(each), nn.GELU())
        self.br2 = nn.Sequential(nn.Conv2d(in_dim, each, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(each), nn.GELU())
        self.br3 = nn.Sequential(nn.Conv2d(in_dim, each, 3, padding=3, dilation=3, bias=False),
                                 nn.BatchNorm2d(each), nn.GELU())
        self.br4 = nn.Sequential(nn.Conv2d(in_dim, each, 3, padding=5, dilation=5, bias=False),
                                 nn.BatchNorm2d(each), nn.GELU())

        self.fuse = nn.Sequential(
            nn.Conv2d(each * 4, mid, 1, bias= False),
            nn.BatchNorm2d(mid),
            nn.GELU()
        )

        self.up = nn.Sequential(
            nn.ConvTranspose2d(mid, out_mid, 2, 2),
            nn.GELU(),
            nn.ConvTranspose2d(out_mid, out_mid, 2, 2),
            nn.GELU(),
        )

        self.pred = nn.Conv2d(out_mid, num_classes, 1, bias=True)
        self.edge = nn.Conv2d(out_mid, 1, 1, bias= True)

    def forward(self, pix_s16):

        b1 = self.br1(pix_s16)
        b2 = self.br2(pix_s16)
        b3 = self.br3(pix_s16)
        b4 = self.br4(pix_s16)

        x = torch.cat([b1, b2, b3, b4], dim=1)
        x = self.fuse(x)
        x = self.up(x)

        return self.pred(x), self.edge(x)

class PixelClassifier(nn.Module):
    def __init__(self, in_dim, num_classes_list):
        super().__init__()

        self.heads = nn.ModuleList()

        for num_classes in num_classes_list:
            head = nn.Conv2d(in_dim, num_classes, kernel_size=1, bias= True)
            self.heads.append(head)

    def forward(self, pix_bchw, dataset_index):
        return self.heads[dataset_index](pix_bchw)

def init_pixel_adapter_from_retrieval(pixel_adapter, ckpt_path, in_dim, out_dim):
    if not ckpt_path or not Path(ckpt_path).is_file():
        print("no retrieval adapter ckpt found")
        return
    
    ckpt = torch.load(ckpt_path, map_location= "cpu")
    state = ckpt.get("adapter", {})

    if ("net.0.weight" in state) and ("net.2.weight" in state):
        w1, b1 = state["net.0.weight"], state["net.0.bias"]
        w2, b2 = state["net.2.weight"], state["net.2.bias"]
        w1_second_dim = w1.shape[1]
        w2_first_dim = w2.shape[0]

        if w1_second_dim != in_dim or w2_first_dim != out_dim:
            raise AssertionError("adapter dims mismatch.")
        
        with torch.no_grad():
            pixel_adapter.conv1.weight.copy_(w1.unsqueeze(-1).unsqueeze(-1))
            pixel_adapter.conv1.bias.copy_(b1)
            pixel_adapter.conv2.weight.copy_(w2.unsqueeze(-1).unsqueeze(-1))
            pixel_adapter.conv2.bias.copy_(b2)
    else:
        print(" retrieval adapter missing 2 layer weights")

class DinoHF(nn.Module):
    def __init__(self, model_id, hf_token=None, device="cuda"):
        super().__init__()
        
        self.model = AutoModel.from_pretrained(model_id, token=hf_token, trust_remote_code=True)
        self.model.to(device).eval().requires_grad_(False)
        self.hidden = getattr(self.model.config, "hidden_size", None)
        self.patch_size = getattr(self.model.config, "patch_size", 16)
        self.num_register_tokens = int(getattr(self.model.config, "num_register_tokens", 0))
        
        self.debug_once = False
        self._printed = False

    @torch.no_grad()
    def features_bchw(self, pixel_values):
        # B, C, Hf, Wf = pixel_values.shape
        B, _, Hf, Wf = pixel_values.shape

        out = self.model(pixel_values=pixel_values, return_dict=True)
        seq = out.last_hidden_state
        tokens_wo_cls = seq[:, 1:]
        
        H = Hf // self.patch_size
        W = Wf // self.patch_size
        spatial = tokens_wo_cls[:, : H * W]
        fmap = spatial.view(B, H, W, self.hidden).permute(0, 3, 1, 2).contiguous()
        # if self.debug_once and not self._printed:
        #     print(f"in={Hf} x {Wf} patch={self.patch_size} -> fmap={fmap.shape} (grid={H} x {W})")
        #     self._printed = True
        return fmap