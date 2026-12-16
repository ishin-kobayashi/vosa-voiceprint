"""Freeze and verify deterministic, untrained SpatialNet weights."""
import os
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"]="0"
import hashlib
from pathlib import Path
import torch, gold
torch.set_num_threads(2)
os.environ.pop("VOICE_CKPT",None)
path=Path('voice_static_seed42.pt')
if path.exists():raise SystemExit(f"{path} already exists")
m=gold.make_model(seed=42)
params=m.net1.state_dict()
torch.save({"model":params,"seed":42,"trained":False,"architecture":"SpatialNet voiceprint with 11 blocks"},path)
restored=gold.make_model(path)
for name,t in restored.net1.state_dict().items():
    torch.testing.assert_close(t,params[name],rtol=0,atol=0)
print("untrained, seed=42",sum(p.numel() for p in m.parameters()))
digest=hashlib.sha256(path.read_bytes()).hexdigest()
Path('SHA256SUMS').write_text(f"{digest}  {path.name}\n")
print(digest)

