from pathlib import Path
import numpy as np, sys
def calibrate(A,b,scale):
    # Estimate logits using the folded weight norms, integrate the exponential fit on an input-independent grid.
    m=np.repeat(np.array([32,32,32,16.],float),96)
    st=np.sqrt((A[:48].astype(float)**2).sum(0)+.01*(A[48:].astype(float)**2).sum(0))*np.abs(scale)
    mu=b*scale
    x=np.linspace(-10,10,301)[:,None]
    sig=1/(1+np.exp(-x))
    wt=(sig*(1-sig))**2
    wt=wt*np.exp(-.5*((x-mu)/np.maximum(.2,st))**2)
    err=m*(np.sqrt(np.maximum(2*np.exp(x/m)-1,0))-1)-x
    sw=wt.sum(0)+1e-25
    mean=(x*wt).sum(0)/sw
    ratio=((x-mean)*err*wt).sum(0)/(((x-mean)**2*wt).sum(0)+1e-25)
    shift=(err*wt).sum(0)/sw-mean*ratio
    shift=shift*np.float32(.5**.5)/m
    return (1+ratio).astype('f'),shift.astype('f')

sys.argv=[sys.argv[0],"w.bin","power","tail","split","freq"]
import numpy as np,sys
from pathlib import Path
W=5<<26
raw=np.fromfile('raw.bin','i')
ops=raw[8:raw[5]].reshape(-1,8)
rw=raw[raw[5]:].view('f')
base=np.fromfile('folded.bin','i')
rows=base[8:base[5]].reshape(-1,8)
w=base[base[5]:].view('f')
def packed(A,T):
 k,n=A.shape
 return A.reshape(k//16,16,n//T,T//16,16).transpose(2,0,3,4,1).astype('e').ravel().view('f')
def put(addr,x):
 x=x.ravel().view('f');w[addr-W:addr-W+len(x)]=x
def mat(r):
 _,_,_,addr,m,k,n,b=r
 return rw[addr-W:addr-W+k*n].reshape(k,n).copy(),rw[b-W:b-W+n].copy()
ids=[i for i,r in enumerate(ops) if r[0]==2 and r[6]==48]
gates={}
idx=iter(ids)
for row in rows:
 t=row[0]
 if t not in (21,22,23):continue
 i=next(idx);r=ops[i]
 gamma=rw[r[3]-W:r[3]-W+48];beta=rw[r[7]-W:r[7]-W+48]
 A,b=mat(ops[i+{21:5,22:3,23:1}[t]])
 assert A.shape=={21:(240,48),22:(144,384),23:(48,8)}[t]
 if t==21:
    c=beta@A.reshape(5,48,48)
    put(row[5],b+c.sum(0));put(row[4],-np.stack([c[0]+c[1],c[0],c[4],c[3]+c[4]]))
    A*=np.tile(gamma,5)[:,None]
    put(row[3],packed(A,48))
 else:
    b+=beta@A[:48]
    A[:48]*=gamma[:,None]
    if t==22:
        scale=np.repeat(np.array([-1,-1,-2,-1],dtype='f'),96)
        gates[int(row[3])] = (packed(A*scale,192), b*scale)
        ratio,shift=calibrate(A,b,scale)
        if 'power' in sys.argv:scale*=ratio*np.repeat(np.array([1/32,1/32,1/32,1/16],dtype='f'),96)*np.float32(0.5**.5)
        put(row[4]+96,b*scale+shift+(np.float32(.5**.5) if 'power' in sys.argv else 0))
        put(row[3],packed(A*scale,192))
    else:
        put(row[5],b);put(row[3],packed(np.pad(A,((0,0),(0,8))),16))
assert next(idx,None)==None
for i,r in enumerate(ops):
 if r[0]==1 and tuple(r[4:7])==(256,48,8):
    A,b=mat(r);put(337369976,A[:,:2].T.copy())
    break
base.tofile(sys.argv[1])

if 'tail' in sys.argv:
 extra=[]
 for addr in (337278040,337366472):
    for r in ops:
        if r[0]!=1 or tuple(r[4:7])!=(256,144,48):continue
        A,b=mat(r)
        if np.array_equal(packed(A,48).view('i'),w[addr-W:addr-W+3456].view('i')):
            extra.append(packed((A-A.astype('e').astype('f'))*1024,48));break
    else:raise ValueError(addr)
 np.concatenate([base,*[x.view('i') for x in extra]]).tofile(sys.argv[1])

from pathlib import Path
import numpy as np,re
def append(addr,A,T):
 global offset
 assert np.array_equal(packed(A,T).view('i'),w[addr-W:addr-W+A.size//2].view('i')),addr
 res=packed((A-A.astype('e').astype('f'))*1024,T)
 loc[addr]=int(offset);offset+=len(res)
 with file.open('ab') as f:res.tofile(f)
file=Path(sys.argv[1]);offset=W+file.stat().st_size//4-2232
loc={}
for addr in [336443552,336445856,336732352,337018848,337020000]:
 for r in ops:
    if r[0]!=1 or r[4]!=128 or r[5]%16 or r[6]!=48:continue
    A,b=mat(r)
    if np.array_equal(packed(A,48).view('i'),w[addr-W:addr-W+A.size//2].view('i')):
        append(addr,A,48);break
 else:raise ValueError(addr)
import json
def save():
 Path(sys.argv[1]+'.json').write_text(json.dumps(dict(loc=loc,size=file.stat().st_size)))
save()
if 'split' in sys.argv:
 for rel in [0,864,1728,3360,4992,7392]:
    addr=336298312+rel//2
    for r in ops:
        if r[0]!=1 or r[6]!=48 or r[5]>48:continue
        A,b=mat(r);A=np.pad(A,((0,(-len(A))%16),(0,0)))
        if np.array_equal(packed(A,48).view('i'),w[addr-W:addr-W+A.size//2].view('i')):
            append(addr,A,48);break
    else:raise ValueError(addr)
 save()

if 'freq' in sys.argv:
 idx=iter(ids)
 for row in rows:
    t=row[0]
    if t not in (21,22,23):continue
    i=next(idx)
    if t!=21 or int(row[3])<338066968 or int(row[3]) in loc:continue
    A,b=mat(ops[i+5])
    A*=np.tile(rw[ops[i,3]-W:ops[i,3]-W+48],5)[:,None]
    append(int(row[3]),A,48)
 save()


for addr in [337362968,337306632,337330184,337333688,337251064,337252264,337337192]:
 for r in ops:
    if r[0]!=1 or r[6]!=48 or r[5] not in (48,144):continue
    A,b=mat(r)
    if np.array_equal(packed(A,48).view('i'),w[addr-W:addr-W+A.size//2].view('i')):
        append(addr,A,48);break
 else:raise ValueError(addr)
save()

assert file.stat().st_size==13901888

from spatial_net_fusion import extend
extend(gates, ops, rw, rows)
