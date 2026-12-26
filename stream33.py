from pathlib import Path
d=Path('kernel')
s=(d/'spatial_net_fusion.cpp').read_text().replace('#include "spatial_net_fusion_tiling.h"','')
s=s[:s.index("    GM_ADDR tiling")]+"    int batch){\n"+s[s.index('    Engine e;'):]
s=s.replace('GetUserWorkspace(workspace)','workspace').replace('data.size','batch')
s=s.replace('void spatial_net_fusion(', 'void SpatialNetFusion(')
assert 'void SpatialNetFusion(' in s and 'r<batch;' in s
s+='\nextern "C" void launch(void *stream,uint8_t**p,int batch){\n SpatialNetFusion<<<8,nullptr,stream>>>('+','.join(f'p[{i}]' for i in range(114))+',batch);\n}\n'
Path('stream33.asc').write_text(s)
