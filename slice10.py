"""Select the first N complete request sequences from a larger dataset."""
from pathlib import Path
import sys
root=Path(sys.argv[1]).resolve(strict=True)
target=Path(sys.argv[2])
n=int(sys.argv[3])
total,extra=divmod((root/'x.bin').stat().st_size,4352*4)
if extra or not 0<n<=total:raise ValueError('invalid dataset size')
target.mkdir()
for i in ['','1','2']:
 (target/i).mkdir(exist_ok=True)
 for k,w in [('x',4352),('y',1024),('next',664608)]+([('s',664608)] if not i else []):
  p=root/i/(k+'.bin')
  if p.stat().st_size!=4*w*total:raise ValueError(p)
  with p.open('rb') as src,(target/i/p.name).open('xb') as dst:
   left=n*w*4
   while left:
    block=src.read(min(left,1024*1024))
    if not block:raise EOFError(p)
    dst.write(block)
    left-=len(block)
(target/'w.bin').symlink_to((root/'w.bin').resolve(strict=True))

