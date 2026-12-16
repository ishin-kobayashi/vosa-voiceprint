from pathlib import Path
for tag in 'ABCDE':
 d=Path('nr'+tag+'33');d.mkdir(exist_ok=True)
 for p in Path('mergeC31').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='lstm.h':
   s=s.replace('L one=buf[62528];','L two=buf[62656];Duplicate(two,2.f,64);L one=buf[62528];')
   for h in (False,True):
    if h and tag=='A' or not h and tag=='B':continue
    for off,n in ([(0,10240),(10240,2048)] if h else [(0,12288)]):
     den='o' if h else 'f'
     dst='g' if h else 'f'
     old=f'Div(g[{off}],g[{off}],o[{off}],{n});' if h else 'Div(f,g,f,D);'
     t=f'Reciprocal(a[{off}],{den}[{off}],{n});V;'
     if tag!='D':
      t+=f'Mul({den}[{off}],{den}[{off}],a[{off}],{n});V;Sub({den}[{off}],two,{den}[{off}],64,{n//64},{{1,1,1,8,0,8}});V;'
      if tag=='E':
       t+=f'Mul(g[{off}],g[{off}],{den}[{off}],{n});V;'
      else:
       t+=f'Mul(a[{off}],a[{off}],{den}[{off}],{n});V;'
     t+=f'Mul({dst}[{off}],g[{off}],a[{off}],{n});'
     assert old in s
     s=s.replace(old,t)
  (d/p.name).write_text(s)
