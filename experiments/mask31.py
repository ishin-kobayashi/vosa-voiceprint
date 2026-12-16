from pathlib import Path
for tag in 'ABCD':
 d=Path('mask'+tag+'31');d.mkdir(exist_ok=True)
 for p in Path('v1206r30').iterdir():
  if p.suffix not in ['.asc','.h','.sh']:continue
  s=p.read_text()
  if p.name=='dynamic.h':
   if tag in 'ACD':
    x='''            for(int j=0;j<8;j++){
                for(int k0=0;k0<3;k0++){
                    LoadData(a2[j*2304+k0*768],a1[(j*16+r+k0)*16],LoadData2DParams{0,3,17,0,0,false,0});
                }
            }'''
    t=''.join(f'            LoadData(a2[{(k*3+c)*256}],a1[{c*4352+k*16}+r*16],LoadData2DParams{{0,8,1,0,8,false,0}});\n' for k,c in sorted([(k,c) for k in range(3) for c in range(3)],key=lambda e:e[::-1] if tag=='D' else e))
    assert x in s
    s=s.replace(x,t)
   if tag in 'BCD':
    s=s.replace('for(int j=0;j<M;j+=16)LoadData(a2[j*K],a1[j*16],LoadData2DParams{0,(uint8_t)(K/16),(uint16_t)(M/16),0,0,false,0});','for(int j=0;j<K;j+=16)LoadData(a2[j*16],a1[j*M],LoadData2DParams{0,(uint8_t)(M/16),1,0,(uint16_t)(K/16-1),false,0});')
  (d/p.name).write_text(s)
