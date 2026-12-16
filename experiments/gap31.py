from pathlib import Path
for tag in 'ABC':
 d=Path('gap'+tag+'31');d.mkdir(exist_ok=True)
 for p in Path('v1206r30').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='fconv.h':
   i=s.index('    #pragma unroll');j=s.index('    FWAIT(MTE1_M);MmadParams',i)
   order=sorted([(r,c) for r in range(5) for c in range(3)],key=lambda a: a if tag=='A' else a[::-1] if tag=='B' else (a[0]*3+a[1])%4)
   t=''.join(f'    LoadData(a2[{(r*3+c)*256}],a1[{c*2304+r*16}],LoadData2DParams{{0,8,1,0,14,false,0}});\n' for r,c in order)
   s=s[:i]+t+s[j:]
  (d/p.name).write_text(s)
