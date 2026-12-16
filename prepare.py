"""Generate a private dataset, streaming CPU oracle and device plan with bounded CPU memory."""
from pathlib import Path
import argparse, ctypes, gc, os, runpy, shutil, sys, tempfile
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"]="0"
import gold
parser=argparse.ArgumentParser()
parser.add_argument("directory",type=Path)
parser.add_argument("--users",type=int,default=48)
parser.add_argument("--frames",type=int,default=3)
mode=parser.add_mutually_exclusive_group(required=True)
mode.add_argument("--checkpoint",type=Path)
mode.add_argument("--synthetic",action="store_true")
cfg=parser.parse_args()
if min(cfg.users,cfg.frames)<1:parser.error("positive dimensions required")
root=cfg.directory.resolve()
if cfg.checkpoint:
    os.environ["VOICE_CKPT"]=str(cfg.checkpoint.resolve(strict=True))
else:
    os.environ.pop("VOICE_CKPT",None)
    print("SYNTHETIC weights. Not a production accuracy result.")
root.mkdir(parents=True,exist_ok=False)
base=gold.inputs
def invoke(name,*args):
    sys.argv=[name]+list(map(str,args))
    runpy.run_path(str(Path(__file__).with_name(name)))
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
with tempfile.TemporaryDirectory(dir=root) as tmp:
    invoke("pack.py",1,tmp)
    target=Path(tmp)/"plan"
    invoke("lower.py",tmp,target)
    from fold35 import fold
    fold(target/"w.bin",root/"w.bin")
for start in range(0,cfg.users,8):
    gold.inputs=lambda B,seed=42:base(B,seed+1000*(start//8))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        invoke("frames.py",min(cfg.users-start,8),cfg.frames,tmp)
        for src in Path(tmp).rglob("*.bin"):
            dst=root/src.relative_to(tmp)
            dst.parent.mkdir(exist_ok=True,parents=True)
            with dst.open("ab") as out,src.open("rb") as f:
                shutil.copyfileobj(f,out,1024*1024)
(root/"source.txt").write_text(f"{cfg.users} users, {cfg.frames} steps, {cfg.checkpoint or 'synthetic'}\n")
