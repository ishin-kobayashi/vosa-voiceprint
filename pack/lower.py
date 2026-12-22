import numpy as np,sys,os
from pathlib import Path
src,dst=map(Path,sys.argv[1:3]);dst.mkdir(exist_ok=True)
for f in src.glob('*.bin'):
    if f.name in ['x.bin','y.bin','s.bin','next.bin']:
        (dst/f.name).unlink(missing_ok=True)
        (dst/f.name).symlink_to(f.resolve())
a=np.fromfile(src/'w.bin',np.int32)
ops=a[8:a[5]].reshape(-1,8).copy()
W=5<<26
w=a[a[5]:].view('f')
parts=[w];pos=len(w)
for row in ops:
    code,z,x,b,m,k,n,c=map(int,row)
    if code!=1:continue
    N=max(n,16);K=(k+15)//16*16
    T=192 if N==384 else 128 if N==256 else N
    A=np.zeros((K,N),'f');A[:k,:n]=w[b-W:b-W+k*n].reshape(k,n)
    nz=A.reshape(K//16,16,N//T,T//16,16).transpose(2,0,3,4,1).copy()
    row[0]=18;row[3]=W+pos
    parts.append(nz.astype('e').ravel().view('f'));pos+=K*N//2
def fold_gates(ops):
    out=[];j=0
    while j<len(ops):
        r=ops[j];out.append(r);j+=1
        if r[0]==18 and r[6]==384:
            assert list(ops[j:j+13,0])==[0,8,0,8,0,9,0,8,5,5,4,9,5]
            out.append([19,ops[j+12,1],r[1],ops[j+8,3],0,0,0,ops[j+10,1]])
            j+=13
    return np.array(out,np.int32)
ops=fold_gates(ops)
out=[];j=0
while j<len(ops):
    r=ops[j].copy()
    if r[0]==18 and tuple(r[4:7])==(1,128,128):
        rows=ops[j:j+16]
        assert np.all(np.diff(rows[:8],axis=0)==[0,128,128,8192,0,0,0,16512])
        assert np.all(np.diff(rows[8:],axis=0)==[0,128,128,0,0,0,0,0])
        assert rows[8,0]==0 and rows[8,2]==r[1] and tuple(rows[8,4:7])==(1,128,128)
        r[0]=20;r[1]=rows[8,1]
        j+=16
    else:
        j+=1
    out.append(r)
ops=np.array(out,np.int32);a[1]=len(ops);a[5]=8+8*len(ops)
out=[];j=0
while j<len(ops):
    r=ops[j:j+8]
    if list(r[:,0])==[2,0,0,0,0,18,6,4] and tuple(r[5,4:7])==(128,240,48):
        assert r[0,7]==r[0,3]+48 and r[7,2]==r[0,2]
        out.append([21,r[7,1],r[0,2],r[5,3],r[0,3],r[5,7],r[6,3],0]);j+=8
    else:
        out.append(r[0]);j+=1
ops=np.array(out,np.int32);a[1]=len(ops);a[5]=8+8*len(ops)
out=[];j=0
while j<len(ops):
    r=ops[j:j+5]
    if list(r[:,0])==[2,0,0,18,19]:
        assert r[3,7]==r[0,3]+55392 and r[3,6]==384
        out.append([22,r[4,1],r[0,2],r[3,3],r[0,3],r[2,2],r[4,3],r[4,7]])
        j+=5
    else:out.append(r[0]);j+=1
ops=np.array(out,np.int32);a[1]=len(ops);a[5]=8+8*len(ops)
assert (ops[:,0]==22).sum()==28
out=[];j=0
while j<len(ops):
    r=ops[j:j+5]
    if r[0,0]==22:
        g,pr,add=r[:3]
        assert pr[0]==18 and tuple(pr[4:7])==(128,96,48) and pr[3]==g[3]+27648
        assert pr[7]==g[4]+60384 and add[0]==4 and add[2]==g[2] and g[7]==g[1]-24576
        merged=g.copy();merged[7]=add[1];j+=3
        if len(r)==5 and r[3,0]==0 and r[3,2]==g[1]:
            assert r[4,2]==g[7] and r[4,1]==r[3,1]+12288
            merged[1]=r[3,1];j+=2
        out.append(merged)
    else:out.append(r[0]);j+=1
ops=np.array(out,np.int32);a[1]=len(ops);a[5]=8+8*len(ops)
out=[];j=0
while j<len(ops):
    r=ops[j:j+9]
    if list(r[:,0])==[2,18,7,3,20,3,18,7,4]:
        assert r[4,3]==r[1,3]+384 and r[6,3]==r[4,3]+65536
        out.append([23,r[8,1],r[0,2],r[1,3],r[0,3],r[1,7],r[4,7],r[6,7]])
        j+=9
    else:out.append(r[0]);j+=1
ops=np.array(out,np.int32);a[1]=len(ops);a[5]=8+8*len(ops)
assert (ops[:,0]==23).sum()==14
assert ops[68,0]==ops[77,0]==3 and ops[14,0]==0
ops=np.vstack((np.array([24,ops[68,1],1<<26,(2<<26)+294912,(4<<26)+294912,ops[77,1],0,0],np.int32),ops[78:]))
# Write each band's dense output directly into the appropriate slice.
skip=set()
for j in range(1,len(ops)-5):
    if all(ops[j:j+6,0]==0) and all(ops[j:j+6,4]==1) and list(ops[j:j+6,6]) in ([3072,1536,576,528,288,144],[3072,3072,1728,2112,1440,864]):
        for t in range(j,j+6):
            match=np.flatnonzero((ops[:j,1]==ops[t,2])&(ops[:j,0]==18))
            assert len(match)==1
            ops[match[0],1]=ops[t,1];skip.add(t)
ops=np.delete(ops,sorted(skip),0)
a[1]=len(ops);a[5]=8+8*len(ops)
out=[];j=0
while j<len(ops):
    r=ops[j:j+5]
    if list(r[:,0])==[0,0,0,0,18] and tuple(r[3,4:7])==(256,48,144):
        assert r[1,6]==12288 and r[0,6]==r[2,6]==48
        c=r[4].copy();c[0]=25;c[2]=r[1,2];out.append(c);j+=5
    else:out.append(r[0]);j+=1
ops=np.array(out,np.int32);a[1]=len(ops);a[5]=8+8*len(ops)
if (src/'sizes.npy').exists() and not os.getenv('NO_ARENA'):
    from arena import compact
    a[0]=compact(ops,np.load(src/'sizes.npy'))
    print('arena',a[0]*4)
for i in np.flatnonzero(ops[:,0]==23):
    if list(ops[i-1:i+2,0])!=[21,23,21]:
        raise ValueError("The UB residual requires a complete frequency triplet")
weights=np.concatenate(parts)
parts=[];pos=0;cache={}
def at(idx,n):
    off=int(idx)-W
    assert off>=0 and n%8==0 and off+n<=len(weights)
    return weights[off:off+n]
def put(array):
    global pos
    data=array.tobytes()
    if data not in cache:
        cache[data]=W+pos;pos+=len(array);parts.append(array)
    return cache[data]
for r in ops:
    code,z,x,b,m,k,n,p=map(int,r)
    if code in (18,25):
        r[3]=put(at(b,((k+15)//16*16)*max(n,16)//2))
        r[7]=put(at(p,n))
    elif code==21:
        r[3]=put(at(b,5760));r[4]=put(at(m,96));r[5]=put(at(k,48));r[6]=put(at(n,48))
    elif code==22:
        # Absorb sigmoid -x and candidate -2x into weight rows, before deduplication.
        packed=at(b,29952).copy()
        gates=packed[:27648].view('e').reshape(2,9,12,16,16)
        gates*=-1
        gates[1,:,:6]*=2
        if not np.isfinite(gates).all(): raise ValueError("gate weights overflow FP16")
        bias=at(m+55392,384).copy()
        bias*=-1
        bias[192:288]*=2
        r[3]=put(packed)
        r[4]=put(np.concatenate([at(m,96),bias,at(m+60384,48)]))
    elif code==23:
        r[3]=put(at(b,66304));r[4]=put(at(m,96));r[5]=put(at(k,8));r[7]=put(at(p,48))
        r[6]=put(np.concatenate([at(n+i*16512,128) for i in range(8)]))
    elif code==2:r[3]=put(at(b,n));r[7]=put(at(p,n))
    elif code==6:r[3]=put(at(b,n))
    elif code==0 and x>=W:r[2]=put(at(x,n))
    else:assert b<W and x<W
# Shape checks for two-frame BandSplit and direct 48-channel joins.
assert len(ops)==278
for j,pitch in ((1,6144),(69,12288)):
    for x,y in zip(ops[j:j+6],ops[j+6:j+12]):
        assert x[0]==18 and x[6]==48 and x[4]<=64
        assert list(y-x)==[0,pitch,2048,0,0,0,0,0]
for j,count in [(23,2),(28,5),(52,5),(91,2),(96,5),(114,5),(132,2),(135,2),(202,3),(267,3)]:
    assert j//128==(j+count)//128
    mm=ops[j+count]
    assert mm[0]==18 and mm[5]==count*48
    for i in range(count):
        r=ops[j+i]
        assert r[0]==0 and r[1]==mm[2]+48*i and list(r[4:])==[mm[4],48,48,48*count]
print('instructions',len(ops),'packed bytes',pos*4)
# Validate the dependencies of the specialized frequency-axis normalization.
for i in (176,241):
    a0,a1,a2,a3=ops[i:i+4]
    assert list(ops[i:i+4,0])==[5,3,2,3]
    assert a0[2]==a0[3] and a0[1]==a1[2] and a1[1]==a2[2] and a2[1]==a3[2]
    assert tuple(a1[4:7])==(256,0,48) and tuple(a2[4:7])==(48,0,256)
    assert tuple(a3[4:7])==(48,0,256)
# Match all 22 initial hidden sources to the final hidden outputs in order.
h=ops[ops[:,0]==22]
assert [(x&0x3ffffff) for x in h[:,5] if x>>26==2]==[(x&0x3ffffff) for x in h[:,1] if x>>26==4]
assert (h[:,5]>>26==2).sum()==22
from affine import fold
a[6]=1;a[7]=1206
plan=np.concatenate([a[:8],ops.ravel(),*[x.view('i') for x in parts]])
fold(plan).tofile(dst/'w.bin')
