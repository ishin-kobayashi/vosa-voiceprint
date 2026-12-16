from pathlib import Path
import numpy as np
def fold(src,dst):
 a=np.fromfile(src,dtype='<i4')
 if tuple(a[:8])!=(86016,278,4352,664608,1024,2232,1,1206):raise ValueError("expected 1206")
 w=a[a[5]:].view('f')
 rows=a[8:a[5]].reshape(-1,8)
 sel=rows[rows[:,0]==22]
 if len(sel)!=28:raise ValueError(len(sel))
 offset=5<<26
 scale=np.repeat(np.array([1/32,1/32,1/32,1/16],dtype='f')*np.sqrt(np.float32(.5)),96)
 for i in set(sel[:,3]-offset):
  g=w[i:i+27648].view('e').reshape(2,9,12,16,16)
  g[:]=g.astype('f')*scale.reshape(2,1,12,16,1)
  if not np.isfinite(g).all():raise ValueError('scaled weights')
 for i in set(sel[:,4]-offset):
  bias=w[i+96:i+480]
  bias[:]=bias*scale+np.sqrt(np.float32(.5))
 a[7]=1207
 a.tofile(dst)
if __name__=='__main__':
 import sys
 fold(*sys.argv[1:])

