from pathlib import Path
for j,(k,ops) in enumerate([(4,'g'),(5,'g'),(6,'g'),(5,''),(5,'g')]):
 d=Path(f'extra{j}x33');d.mkdir(exist_ok=True)
 for p in Path('join0x33').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='lstm.h':
   for x in ops:
    n='2*D' if x=='i' else 'D'
    m=2**k
    t=f'Adds({x},{x},{m}.f,{n});V;Mul({x},{x},{x},{n});V;Adds({x},{x},{m*m}.f,{n});V;Muls({x},{x},{0.5/m**2}f,{n});V;'+f'Mul({x},{x},{x},{n});V;'*k
    s=s.replace(f'Exp({x},{x},{n});V;',t)
  if j>=3 and p.name=='band.h':
   for x,n in [('v',1024),('a',6144)]:s=s.replace(f'Div({x},{x},t,{n});',f'Reciprocal(t,t,{n});V;Mul({x},{x},t,{n});')
  (d/p.name).write_text(s)
