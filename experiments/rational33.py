from pathlib import Path
for j,(A,B,C) in enumerate([[116.94224186896763,10.75179828487953,49.72468710102872],[130.6457109385733,11.528248071989287,55.01936477748925],[148.9032167047541,12.460608726156861,61.88492719366203],[171.4920729475052,13.497238750166325,70.12503738135038]]):
 d=Path(f'rat{j}x33');d.mkdir(exist_ok=True)
 for p in Path('nrD33').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='lstm.h':
   i=s.index('Muls(g,f,-2.f,D);');k=s.index('SetFlag<HardEvent::V_M>',i)
   s=s[:i]+f'''Mul(g,f,f,D);V;Adds(a,g,{C}f,D);V;Mul(a,a,g,D);Muls(g,g,{B}f,D);V;Adds(a,a,{A}f,D);Adds(g,g,{A}f,D);V;Mul(o,o,a,D);Mul(g,g,f,D);V;'''+s[k:]
  (d/p.name).write_text(s)
