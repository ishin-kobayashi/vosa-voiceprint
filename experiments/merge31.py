from pathlib import Path
for tag in 'ABCD':
 d=Path('merge'+tag+'31');d.mkdir(exist_ok=True)
 for p in Path('dstD31').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='fconv.h' and tag in 'BCD':
   s=Path('gapB31/fconv.h').read_text()
  if p.name=='dynamic.h' and tag in 'D':s=Path('maskB31/dynamic.h').read_text()
  if p.name=='lstm.h' and tag in 'ACD':
   a='    if(zidx>>26){DataCopy(h,g,D);DataCopy(ho,ph,D);slotIndex++;}'
   s=s.replace(a,'').replace('    LW(M_V);\n    DataCopy(u,acc',a+'\n    LW(M_V);\n    DataCopy(u,acc')
  (d/p.name).write_text(s)
