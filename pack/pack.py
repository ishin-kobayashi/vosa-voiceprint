"""Lower the fixed model to a packed, single-launch instruction stream. Units are fp32 words."""
import torch,numpy as np,sys,os
from pathlib import Path
import gold
torch.set_num_threads(3)
B=int(sys.argv[1]); path=Path(sys.argv[2]); path.mkdir(exist_ok=True)
model=gold.make_model(); net=model.net1
args=gold.inputs(B); ref=model(*args)
def flatten(xs):return torch.cat([i.reshape(B,-1) for i in xs],1).contiguous()
def pad(x):return torch.nn.functional.pad(x,(0,7))
def states(xs):
    return [pad(x) if x.shape[-1]==257 else x.permute(0,2,3,1) if x.ndim==4 else x for x in xs]
xx=flatten([pad(x) for x in args[:4]]+[args[4]])
ss=flatten(states(args[5:]))
for name,v in zip(('x','s','y','next'),(xx,ss,ref[0],flatten(states(ref[1:])))):
    v.contiguous().numpy().tofile(path/(name+'.bin'))
D=1<<26
X,S,Y,R,W=[D*i for i in range(1,6)]
offset=np.cumsum([0]+[x[0].numel() for x in states(args[5:])])
inp=lambda i:S+int(offset[i])
out=lambda i:R+int(offset[i])
ops=[]; weights=[]; sizes={}; top=0; wp=0
def alloc(n):
    global top
    assert n%8==0
    z=top;top+=n;sizes[z]=n
    return z
def w(t):
    global wp
    a=t.contiguous().numpy().astype('f').reshape(-1)
    assert len(a)%8==0
    z=wp;wp+=len(a);weights.append(a)
    return W+z
def op(code,z,a,b=0,m=0,k=0,n=0,c=0):
    ops.append([code,z,a,b,m,k,n,c]);return z
def cp(z,a,n,m=1,src=0,dst=0):
    return op(0,z,a,0,m,src or n,n,dst or n)
def cat(xs,ns,m=1):
    z=alloc(sum(ns)*m);p=0
    for x,n in zip(xs,ns):cp(z+p,x,n,m,n,sum(ns));p+=n
    return z
def slice_(x,m,k,j,n):return cp(alloc(m*n),x+j,n,m,k,n)
def tr(x,m,n):return op(3,alloc(m*n),x,0,m,0,n)
def v(code,x,b=0,n=None):
    n=n or sizes[x]
    return op(code,alloc(n),x,b,1,0,n)
add=lambda x,y:v(4,x,y)
mul=lambda x,y:v(5,x,y)
def mm(x,m,A,b=None):
    k,n=A.shape;assert k%8==n%8==0
    return op(1,alloc(m*n),x,w(A),m,k,n,w(torch.zeros(n) if b is None else b))
def lin(x,m,l):return mm(x,m,l.weight.reshape(l.weight.shape[0],-1).T,l.bias)
def norm(x,m,n,l,whole=False):
    def param(p):return w(p.reshape(48,256).T if whole else p)
    return op(2,alloc(m*n),x,param(l.weight),m,0,n,param(l.bias))
def conv(x,m,l):
    a=l.weight
    if l.groups!=1:
        a=torch.block_diag(*[t.reshape(t.size(0),-1) for t in a.chunk(l.groups)]).reshape(a.size(0),48,-1)
    a=a.reshape(a.size(0),48,-1)
    r=a.size(2)
    if r>1:
        p=w(torch.zeros(48*(r//2)))
        q=cat([p,x,p],[48*(r//2),48*m,48*(r//2)])
        x=cp(alloc(m*48*r),q,48*r,m,48,48*r)
    return mm(x,m,a.permute(2,1,0).reshape(-1,len(a)),l.bias)
def pre(x,l):
    a=l.weight.reshape(-1)
    if len(a)==1:a=a.expand(128)
    return op(6,alloc(sizes[x]),x,w(a),sizes[x]//len(a),0,len(a))
def block(xs,l,i):
    def fc(x,f):return add(x,pre(conv(norm(x,128,48,f[0]),128,f[1].conv),f[2]))
    def freq(x):
        x=fc(x,l.fconv1)
        z=v(7,lin(norm(x,128,48,l.norm_full),128,l.squeeze[0]))
        z=tr(z,128,8)
        rows=[mm(z+j*128,1,l.full.weight[j].T,l.full.bias[j]) for j in range(8)]
        z=tr(cat(rows,[128]*8),8,128)
        return fc(add(x,v(7,lin(z,128,l.unsqueeze[0]))),l.fconv2)
    xs=list(map(freq,xs))
    for ln,cell in [(l.norm_mhsa,l.mhsa),(l.norm_tconvffn,l.tconvffn)]:
        h,c=inp(i),inp(i+1)
        for j,x in enumerate(xs):
            a=cat([norm(x,128,48,ln),h],[48,96],128)
            g=mm(a,128,cell.all_gate_weight,cell.all_gate_bias)
            ii,ff,gg,oo=[v(9 if p==2 else 8,slice_(g,128,384,p*96,96)) for p in range(4)]
            c=add(mul(ff,c),mul(ii,gg));h=mul(oo,v(9,c))
            xs[j]=add(x,mm(h,128,cell.out_weight,cell.out_bias))
        cp(out(i),h,12288);cp(out(i+1),c,12288);i+=2
    return xs
def encode(x,l,i):
    cp(out(i),inp(i)+6144,18432);cp(out(i)+18432,x,6144)
    a=cat([inp(i)+j*6144 for j in range(4)]+[x],[48]*5,128)
    return mm(a,128,l.conv.weight[:,:,:,0].permute(2,1,0).reshape(240,48),l.conv.bias)
def pair(x,ls,i):
    for l in ls:x=block([x],l,i)[0];i+=4
    return x
def compress(xs,l):
    return mm(cat(xs,[48,48],128),128,l.compress.weight.reshape(48,48,2).permute(2,1,0).reshape(96,48))
def split(x,l,channels):
    rows=[];p=0
    for j,(r,m) in enumerate(l.band):
        a=getattr(l,'fc'+str(j+1))
        weight=a.weight.reshape(48,r,channels)
        weight=torch.nn.functional.pad(weight,(0,8-channels))
        rows.append(mm(x+p,m,weight.reshape(48,-1).T,a.bias));p+=r*m*8
    return cat(rows,[sizes[t] for t in rows])
def merge(x,l):
    rows=[];p=0
    for j,(r,m) in enumerate(l.band):
        z=v(10,lin(x+p,m,getattr(l,'fc1'+str(j+1))))
        rows.append(lin(z,m,getattr(l,'fc2'+str(j+1))));p+=m*48
    return cat(rows,[sizes[t] for t in rows])
def front():
    feats=[[],[]]
    for j in range(4):
        u=inp(22+j)
        for t in range(2):
            a=X+(4*j+t)*264;b=a+528
            amp=v(11,add(v(5,a,a,264),v(5,b,b,264)))
            u=op(12,alloc(264),u,amp,1,0,264)
            feats[t].extend([op(13,alloc(256),p,u,1,0,256) for p in (a,b)])
        cp(out(22+j),u,264)
    return [tr(cat(f,[256]*8),8,256) for f in feats]
features=front()
r=net.spnet_ref
xs=block([split(f,r.freq_compress_ref,2) for f in features],r.oSpatialNet_freq_cmps_1_ref,1)
a=encode(compress(xs,r.time_compress_ref),r.encoder_1_ref,0)
a=pair(a,r.oSpatialNetx6_v1_ref0,5)
e=cp(alloc(128),X+4224,128)
for l in net.proj2:e=pre(e,l) if hasattr(l,'num_parameters') else lin(e,1,l)
a=op(14,alloc(6144),a,e,128,0,48)
a=encode(a,net.oSpatialNetx6_v1_ref1_encoder,13)
mask=v(8,pair(a,net.oSpatialNetx6_v1_ref1,14))
skip=block([split(f,net.freq_compress,8) for f in features],net.oSpatialNet_freq_cmps_1,28)
a=encode(compress(skip,net.time_compress),net.encoder_1,26)
a=pair(a,net.oSpatialNetx6_v1_0,36)
a=pair(encode(a,net.encoder_2,27),net.oSpatialNetx6_v2,44)
a=lin(mul(a,mask),128,net.time_decompress.decompress)
xs=[lin(cat([a,b],[48,48],128),128,net.res_proj) for b in skip]
xs=block(xs,net.oSpatialNet_freq_cmps_2,32)

l=net.fb;q=l.ceps_unit
def ln(x,f):return norm(x,1,12288,f.LN,True)
hist=[inp(52),inp(52)+12288]
for t,x in enumerate(xs):
    x=merge(x,net.freq_decompress)
    gate=v(8,lin(ln(x,l.LN0),256,l.conv_gate))
    xi=lin(x,256,l.conv_input)
    left=conv(ln(mul(gate,xi),l.LN1),256,l.conv)
    x=ln(mul(v(15,gate),xi),l.LN2)
    k=norm(tr(mul(x,x),256,48),48,256,q.f_LN)
    k=tr(conv(tr(k,48,256),256,q.k_conv),256,48)
    h=lin(k,48,q.linear_Q1)
    h=op(16,alloc(3072),h,0,48,0,64)
    h=v(10,lin(tr(h,48,64),64,q.split_conv))
    h=mul(slice_(h,64,96,0,48),conv(slice_(h,64,96,48,48),64,q.inter_conv))
    h=tr(lin(tr(h,64,48),48,q.linear_Q2),48,256)
    o=lin(mul(conv(x,256,q.v_conv),conv(h,256,q.h_conv)),256,q.out_conv)
    state=v(17,conv(ln(o,q.LN),256,q.conv_f))
    cp(out(52)+t*12288,state,12288);hist.append(state)
    tmp=cat(hist[-3:],[48]*3,256)
    y=v(17,mm(tmp,256,q.conv_t.weight[:,:,:,0].permute(2,1,0).reshape(144,48),q.conv_t.bias))
    y=mm(add(left,y),256,torch.nn.functional.pad(net.linear_proj.weight.reshape(2,48).T,(0,6)),torch.nn.functional.pad(net.linear_proj.bias,(0,6)))
    y=v(9,tr(y,256,8))
    for j in range(2):op(5,Y+(j*2+t)*256,y+j*256,X+(j*2+t)*264,1,0,256)
np.save(path/'sizes.npy',np.array(list(sizes.items()),dtype=np.int32))
print('ops',len(ops),'workspace',top*4,'weights',wp*4)
with open(path/'w.bin','wb') as f:
    np.array([top,len(ops),xx.size(1),ss.size(1),1024,8+8*len(ops),0,0],np.int32).tofile(f)
    np.array(ops,np.int32).tofile(f)
    np.concatenate(weights).tofile(f)
