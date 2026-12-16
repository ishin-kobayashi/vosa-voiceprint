from pathlib import Path
for j,(k,ops) in enumerate([(4,'io'),(5,'io'),(6,'io'),(5,'i'),(5,'o')]):
 d=Path(f'join{j}x33');d.mkdir(exist_ok=True)
 for p in Path('rat1x33').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='lstm.h':
   for x in ops:
    n='2*D' if x=='i' else 'D'
    m=2**k
    t=f'Adds({x},{x},{m}.f,{n});V;Mul({x},{x},{x},{n});V;Adds({x},{x},{m*m}.f,{n});V;Muls({x},{x},{0.5/m**2}f,{n});V;'+f'Mul({x},{x},{x},{n});V;'*k
    s=s.replace(f'Exp({x},{x},{n});V;',t)
  (d/p.name).write_text(s)
