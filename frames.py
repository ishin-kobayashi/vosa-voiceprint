import torch,sys,gold
from pathlib import Path
from layout import pack_state,pack_stream
torch.set_num_threads(2)
B,T=map(int,sys.argv[1:3]);d=Path(sys.argv[3])
model=gold.make_model()
args=gold.inputs(B)
for i in range(T):
    sub=d/str(i) if i else d
    sub.mkdir(exist_ok=True,parents=True)
    y=model(*args)
    for name,data in [('x',pack_stream(args)),('y',y[0]),('next',pack_state(y[1:]))]:
        data.contiguous().numpy().tofile(sub/(name+'.bin'))
    if not i:pack_state(args[5:]).numpy().tofile(d/'s.bin')
    args=gold.inputs(B,43+i)[:4]+args[4:5]+tuple(y[1:])
