from pathlib import Path
def poly(x,n,k):
 m=2**k
 return f'Adds({x},{x},{m}.f,{n});V;Mul({x},{x},{x},{n});V;Adds({x},{x},{m*m}.f,{n});V;Muls({x},{x},{0.5/m**2}f,{n});V;'+f'Mul({x},{x},{x},{n});V;'*k
for j,(ki,kf,ko,kg,band) in enumerate([(5,5,5,6,1),(4,5,4,6,1),(4,5,4,5,1),(5,5,4,5,1),(4,5,3,5,1),(5,5,4,5,0)]):
 d=Path(f'tu{j}x34');d.mkdir(exist_ok=True)
 for p in Path('safe0x33').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='lstm.h':
   old=poly('i','2*D',5)
   assert old in s and poly('o','D',5) in s and poly('g','D',6) in s
   if ki!=kf:s=s.replace(old,poly('i','D',ki)+poly('f','D',kf))
   s=s.replace(poly('o','D',5),poly('o','D',ko)).replace(poly('g','D',6),poly('g','D',kg))
  if p.name=='band.h' and band:
   for n in [1024,6144]:s=s.replace(f'Exp(t,t,{n});V;',poly('t',n,6))
  (d/p.name).write_text(s)
