"""Eight nonzero initial states, different spectrum levels, two new frames per request."""
import os,sys
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
from pathlib import Path
import torch,gold
from layout import pack_state,pack_stream
torch.set_num_threads(2)
root=Path(sys.argv[1]);root.mkdir(exist_ok=False)
(root/'w.bin').symlink_to(Path(sys.argv[2]).resolve(strict=True))
model=gold.make_model(Path('voice_static_seed42.pt'))
rng=torch.Generator().manual_seed(868)
init=gold.inputs(8,913)
states=tuple(s if s.shape[-1]==257 else .2*torch.randn(s.shape,generator=rng) for s in init[5:])
pack_state(states).numpy().tofile(root/'s.bin')
levels=torch.tensor([.01,.05,.1,.5,1.,2.,5.,10.]).reshape(8,1,1,1)
with torch.inference_mode():
    for j in range(16):
        d=root if j==0 else root/str(j)
        if j:d.mkdir()
        xs=tuple(a*levels for a in gold.inputs(8,913+j)[:4])+init[4:5]+states
        y=model(*xs)
        assert all(torch.isfinite(a).all() for a in y)
        states=tuple(y[1:])
        pack_stream(xs).numpy().tofile(d/'x.bin')
        y[0].contiguous().numpy().tofile(d/'y.bin')
        pack_state(states).numpy().tofile(d/'next.bin')
