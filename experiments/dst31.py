from pathlib import Path
for tag in 'ABCDE':
 d=Path('dst'+tag+'31');d.mkdir(exist_ok=True)
 for p in Path('v1206r30').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='lstm.h':
   for tags,idx,h,base,count in [('ADE','6144+j*1536','hx',6144,6),('BDE','j*768','a1',0,3),('CDE','0+j*1280','hp',0,5),('DE','10240+j*256','hp',10240,1)]:
    if tag not in tags:continue
    i=s.index('    for(int j=0;j<8;j++)LoadData(a2['+idx+']');j=s.index('\n',i)
    t=''.join(f'    LoadData(a2[{base+r*256}],{h}[{(10240 if count==1 else 0)+r*2048}],LoadData2DParams{{0,8,1,0,{count-1},false,0}});\n' for r in (range(count) if tag!='E' else reversed(range(count))))
    s=s[:i]+t+s[j:]
  (d/p.name).write_text(s)
