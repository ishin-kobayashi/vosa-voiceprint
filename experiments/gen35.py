from pathlib import Path
from fold35 import fold
import shutil
d=Path('gate35');d.mkdir(exist_ok=True)
for p in Path('v1206r34').iterdir():
 if p.suffix not in ['.asc','.h','.sh','.cpp','.py'] or p.name=='model.py':continue
 s=p.read_text()
 if p.name=='mega.asc':
  assert ',2232,1,1206,' in s
  s=s.replace(',2232,1,1206,',',2232,1,1207,')
 if p.suffix=='.cpp':s=s.replace('hdr[7]!=1206','hdr[7]!=1207')
 if p.name=='prepare.py':s=s.replace('    shutil.copyfile(target/"w.bin",root/"w.bin")','    from fold35 import fold\n    fold(target/"w.bin",root/"w.bin")')
 if p.name=='lstm.h':
  for x,m,n in [('i',32,'2*D'),('g',32,'D'),('o',16,'D')]:
   old=f'Adds({x},{x},{m}.f,{n});V;Mul({x},{x},{x},{n});V;Adds({x},{x},{m*m}.f,{n});V;Muls({x},{x},{.5/m**2}f,{n});V;'
   assert old in s
   s=s.replace(old,f'Mul({x},{x},{x},{n});V;Adds({x},{x},0.5f,{n});V;')
 (d/p.name).write_text(s)
shutil.copy('fold35.py',d)
for name,src in [('t128','v1206/t128'),('t8','stress7'),('t2','long7'),('t96','t96r10'),('t104','t104r17'),('t112','t112r26')]:
 q=d/name;q.mkdir(exist_ok=True)
 for p in Path(src).iterdir():
  if p.name=='w.bin':fold(p,q/p.name)
  elif not (q/p.name).exists():(q/p.name).symlink_to(p.resolve())

