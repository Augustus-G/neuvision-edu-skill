"""Inference and training graph for the ink student. Imported on request only."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F


def conv(cin, cout, size=3):
    return nn.Sequential(nn.Conv2d(cin, cout, size, padding=size//2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Decoder(nn.Module):
    """Fuse fine edges with pen/print context; reconstruct logits by subpixel shuffle."""
    def __init__(self):
        super().__init__()
        self.deep = nn.Sequential(conv(1024,128,1), conv(128,96), conv(96,96))
        self.lat8 = conv(512,64,1)
        self.b8 = nn.Sequential(conv(160,80), conv(80,64))
        self.lat4 = conv(256,32,1)
        self.b4 = nn.Sequential(conv(96,48), conv(48,48))
        self.lat2 = conv(64,16,1)
        self.up = nn.Sequential(nn.Conv2d(48,96,1), nn.PixelShuffle(2))
        self.b2 = nn.Sequential(conv(40,24), nn.Conv2d(24,4,1), nn.PixelShuffle(2))

    def forward(self, x2, x4, x8, x16):
        x = self.deep(x16)
        x = self.b8(torch.cat((F.interpolate(x,scale_factor=2),self.lat8(x8)),dim=1))
        x = self.b4(torch.cat((F.interpolate(x,scale_factor=2),self.lat4(x4)),dim=1))
        return self.b2(torch.cat((self.up(x),self.lat2(x2)),dim=1))


class InkStudent(nn.Module):
    """Frozen first three ResNet stages, plus a small learnable decoder."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleDict()
        def add(key, cin, cout, k=1, stride=1):
            self.encoder[key.replace(".","_")] = nn.Conv2d(cin,cout,k,stride,k//2)
        add("conv1",3,64,7,2)
        cin = 64
        for layer,count in enumerate((3,4,6),1):
            channels = 32*(2**layer)
            for i in range(count):
                d = 2 if i==0 and layer>1 else 1
                p = f"layer{layer}.{i}."
                add(p+"conv1",cin,channels)
                add(p+"conv2",channels,channels,3,d)
                add(p+"conv3",channels,4*channels)
                if i==0:
                    add(p+"downsample.0",cin,4*channels,1,d)
                cin = channels*4
        self.encoder.requires_grad_(False)
        self.decoder = Decoder()

    def inherit(self, teacher):
        with torch.no_grad():
            for key,module in self.encoder.items():
                for field in ("weight","bias"):
                    param = teacher.params["encoder."+key.replace("_",".")+"."+field]
                    getattr(module,field).copy_(param)

    def forward(self,x):
        enc=self.encoder
        x = enc["conv1"](x).relu_()
        levels = [x]
        x = F.max_pool2d(x,3,2,1)
        for layer,count in enumerate((3,4,6),1):
            for i in range(count):
                p = f"layer{layer}_{i}_"
                skip = enc[p+"downsample_0"](x) if i==0 else x
                x = enc[p+"conv1"](x).relu_()
                x = enc[p+"conv2"](x).relu_()
                x = (enc[p+"conv3"](x)+skip).relu_()
            levels.append(x)
        return self.decoder(*levels)


def save_student(net, path: Path):
    from safetensors.torch import save_file
    state = {k:v.detach().to("cpu",torch.float16 if v.is_floating_point() else v.dtype).contiguous()
             for k,v in net.state_dict().items()}
    temp = path.with_suffix(".writing")
    save_file(state,str(temp))
    temp.replace(path)


def read_student(path: Path, device):
    from safetensors.torch import load_file
    dtype = torch.float16 if device=="cuda" else torch.float32
    with torch.device("meta"):
        net = InkStudent()
    net.load_state_dict(load_file(str(path)),strict=True,assign=True)
    return net.to(device=device,dtype=dtype,memory_format=torch.channels_last).eval()
