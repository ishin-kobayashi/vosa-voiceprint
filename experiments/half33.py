from pathlib import Path
for tag,ops in zip('ABCDE',['i','o','h','g','iogh']):
 d=Path('he'+tag+'33');d.mkdir(exist_ok=True)
 for p in Path('mergeC31').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='lstm.h':
   s=s.replace('    L one=', '    auto ht=a.ReinterpretCast<half>();\n    L one=')
   if 'g' in ops:
    s=s.replace('    Exp(g,g,D);V;','',1)
   for op in ops:
    x='g' if op=='h' else op
    n='2*D' if op=='i' else 'D'
    old=f'Exp({x},{x},{n});V;'
    t=f'Cast(ht,{x},RoundMode::CAST_NONE,{n});V;Exp(ht,ht,{n});V;Cast({x},ht,RoundMode::CAST_NONE,{n});V;'
    if op=='g':s=s.replace('    DataCopy(a,prev,D);','    '+t+'LW(V_MTE2);DataCopy(a,prev,D);')
    else:
     assert old in s
     s=s.replace(old,t+('LW(V_MTE2);' if op=='i' else ''),1) if op!='h' else t.join(s.rsplit(old,1))
  (d/p.name).write_text(s)
