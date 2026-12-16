"""Native CPU FP32 oracle. Only definitions from the supplied model entry are loaded."""
import ast, inspect, math, os
from pathlib import Path
from typing import *
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import Parameter, init
from torch.nn import functional as F

HID_DIM, NUM_FREQ_DOWN = 48, 128
USE_LAYERNORM_VOSA_OP = USE_LSTMCELL3_FUSION_OP = False
source = Path(__file__).with_name("model.py")
tree = ast.parse(source.read_text(encoding="utf-8-sig"))
tree.body = [n for n in tree.body if (
    isinstance(n, ast.ClassDef) and n.name not in ("FP16IOWrapper","LSTMCell3_Conv_T2")
    or isinstance(n, ast.FunctionDef) and n.name in ("conver_state","conver_state_ref","df_features_8")
)]
exec(compile(tree,str(source),"exec"))
del tree

def build_hfdual_model_wounitnorm_ref():
    return CompressedoSpatialNetMappingOnnx_wounitnorm_ref(hidden_dim=48,nfreq=256)

def convert(net, state):
    # Same partition as the original checkpoint loader. No torch.load during import.
    state={k:v for k,v in state.items() if "stft_obj" not in k}
    ref={k:v for k,v in state.items() if "_ref" in k and "oSpatialNetx6_v1_ref1" not in k}
    main={k:v for k,v in state.items() if "_ref" not in k or "oSpatialNetx6_v1_ref1." in k}
    r=conver_state_ref(net.spnet_ref.state_dict(),ref)
    main.update({"spnet_ref."+k:v for k,v in r.items()})
    return conver_state(net.state_dict(),main)

@torch.no_grad()
def make_model(checkpoint=None, seed=42):
    checkpoint=checkpoint or os.environ.get("VOICE_CKPT")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net=CompressedoSpatialNetMappingOnnx(hidden_dim=48,nfreq=256)
        if checkpoint:
            for p in net.parameters():
                p.fill_(float("nan"))
            state=torch.load(checkpoint,map_location="cpu",weights_only=True)
            state=state.get("model",state.get("state_dict",state))
            state={k.removeprefix("net1."):v for k,v in state.items()}
            if set(state)!=set(net.state_dict()):
                state=convert(net,state)
            net.load_state_dict(state,strict=True)
        else:
            for cell in net.modules():
                if isinstance(cell,LSTMCell3):
                    for p in cell.parameters():
                        p.uniform_(-1/math.sqrt(96),1/math.sqrt(96))
    for name,p in net.named_parameters():
        if not torch.isfinite(p).all():
            raise ValueError("Uninitialized or non-finite parameter: "+name)
    return model_spnet_df(net).float().eval().requires_grad_(False)

names = tuple(inspect.signature(model_spnet_df.forward).parameters)[1:]
def inputs(B,seed=42):
    g=torch.Generator().manual_seed(seed)
    args=[torch.randn(B,2,2,257,generator=g) for _ in range(4)]
    args.append(torch.randn(B,128,1,1,generator=g))
    for name in names[5:]:
        if name.startswith("enc_state"):
            x=torch.zeros(B,48,4,128)
        elif name.startswith("u_unit"):
            x=torch.from_numpy(np.linspace(.001,.0001,257)).float().repeat(B,1,1,1)
        elif name.startswith("fb0"):
            x=torch.zeros(B,48,2,256)
        elif "conv_state" in name or "ssm_state" in name:
            x=torch.zeros(B,128,96)
        else:
            raise KeyError(name)
        args.append(x)
    return tuple(args)

if __name__=="__main__":
    torch.set_num_threads(2)
    m=make_model()
    print("parameters",sum(p.numel() for p in m.parameters()),"input count",len(names))
    for B in (1,2):
        args=inputs(B)
        for t in range(3):
            y=m(*args)
            assert len(y)==len(args)-4 and tuple(y[0].shape)==(B,2,2,256)
            assert all(torch.isfinite(v).all() for v in y)
            assert all(v.shape==w.shape for v,w in zip(y[1:],args[5:]))
            print(B,t,len(y),y[0].norm().item())
            args=inputs(B,43+t)[:4]+args[4:5]+tuple(y[1:])
