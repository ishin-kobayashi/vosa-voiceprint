from pathlib import Path
for j,(k,kg,den) in enumerate([(5,6,'D'),(5,6,'A'),(4,6,'A'),(5,6,'E'),(4,6,'E'),(5,6,'B')]):
 d=Path(f'safe{j}x33');d.mkdir(exist_ok=True)
 for p in Path('nr'+den+'33').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='lstm.h':
   i=s.index('Muls(g,f,-2.f,D);');t=Path('rat1x33/lstm.h').read_text()
   s=s[:i]+t[t.index('Mul(g,f,f,D);'):t.index('SetFlag<HardEvent::V_M>',t.index('Mul(g,f,f,D);'))]+s[s.index('SetFlag<HardEvent::V_M>',i):]
   for x in 'iog':
    n='2*D' if x=='i' else 'D'
    r=kg if x=='g' else k
    m=2**r
    t=f'Adds({x},{x},{m}.f,{n});V;Mul({x},{x},{x},{n});V;Adds({x},{x},{m*m}.f,{n});V;Muls({x},{x},{0.5/m**2}f,{n});V;'+f'Mul({x},{x},{x},{n});V;'*r
    s=s.replace(f'Exp({x},{x},{n});V;',t)
  if p.name=='band.h':s=Path('extra4x33/band.h').read_text()
  (d/p.name).write_text(s)
