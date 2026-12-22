"""Move affine scale and offset before the 48-channel matmuls.
Input is the packed plan in memory. Boundary lanes get a separate bias.
"""
import numpy as np
def fold(a):
 kind=(21,22,23)
 ops=a[8:a[5]].reshape(-1,8);w=a[a[5]:].view('f');W=5<<26
 parts=[a];pos=len(w);cache={}
 def put(x):
  nonlocal pos
  x=x.copy().ravel().view('i')
  if x.tobytes() not in cache:
   cache[x.tobytes()]=pos+W;pos+=len(x);parts.append(x)
  return cache[x.tobytes()]
 for r in ops:
  if r[0] not in kind:continue
  t=r[0];off=r[4]-W
  gamma,beta=w[off:off+96].reshape(2,48)
  K,N,T,L={21:(240,48,48,5760),22:(144,384,192,29952),23:(48,16,16,66304)}[t]
  offb=r[3]-W;packed=w[offb:offb+L].copy()
  nz=packed[:K*N//2].view('e').reshape(N//T,K//16,T//16,16,16)
  A=nz.transpose(1,4,0,2,3).reshape(K,N).astype('f')
  if t==21:
   c=np.stack([beta@block for block in A.reshape(5,48,48)])
   r[5]=put(w[r[5]-W:r[5]-W+48]+c.sum(0))
   r[4]=put(-np.stack([c[0]+c[1],c[0],c[4],c[3]+c[4]]))
   A*=np.tile(gamma,5)[:,None]
  else:
   shift=beta@A[:48]
   if t==22:
    b=w[off:off+528].copy();b[96:480]+=shift;r[4]=put(b)
   else:r[5]=put(w[r[5]-W:r[5]-W+8]+shift[:8])
   A[:48]*=gamma[:,None]
  nz[:]=A.reshape(K//16,16,N//T,T//16,16).transpose(2,0,3,4,1)
  if not np.isfinite(nz).all():raise ValueError("non-finite folded weight")
  r[3]=put(packed)

 return np.concatenate(parts)
