import torch

def pack_stream(xs):
    return torch.cat([torch.nn.functional.pad(x,(0,7)).flatten(1) for x in xs[:4]]+
                     [xs[4].flatten(1)], dim=1).contiguous()

def pack_state(states):
    def physical(x):
        if x.shape[-1]==257:
            return torch.nn.functional.pad(x,(0,7))
        if x.ndim==4:
            return x.permute(0,2,3,1)
        return x
    return torch.cat([physical(x).flatten(1) for x in states],dim=1).contiguous()
