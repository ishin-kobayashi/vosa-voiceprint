import json,sys,time,numpy as np
from pathlib import Path
from predict import Stream
abi=json.load(open('abi.json'))
m=Stream(sys.argv[1])
b=m.batch
ts=m.model.get_inputs()
print('input',len(ts),[(i,x.name,x.shape) for i,x in enumerate(ts) if x.shape!=[b,*abi[i][1]] or x.name!=abi[i][0]],flush=True)
root=Path(sys.argv[2])
def metrics(a,y):
    p=a.astype(float).reshape(b,-1);y=y.astype(float).reshape(b,-1)
    mse=((p-y)**2).mean(1)
    cos=(p*y).sum(1)/np.maximum(1e-30,np.linalg.norm(p,axis=1)*np.linalg.norm(y,axis=1))
    return mse.max(),cos.min()
def read(name,n):
    return np.memmap(d/(name+'.bin'),dtype='f',mode='c',shape=(b,n))
assert b==128 and len(ts)==58
for tensor,(name,dims) in zip(ts,abi):
    assert tensor.name==name and tensor.shape==[b,*dims]
xs=[]
for step in range(3):
    d=root/str(step) if step else root
    x=read('x',4352)
    args=[x[:,i*1056:(i+1)*1056].reshape(b,2,2,264)[:,:,:,:257].copy() for i in range(4)]+[x[:,-128:].reshape(b,128,1,1).copy()]
    xs.append(args)
    y=read('y',1024)
    t=time.perf_counter()
    a=m.predict(*args)
    print('audio',step,(time.perf_counter()-t)*1e3,metrics(a,y),a.flatten()[:3],y[0,:3],flush=True)
    mse,cos=metrics(a,y)
    assert mse<1e-5 and cos>.99999,(step,mse,cos)
    if step==0:
        assert len(m.model.get_outputs())==54
        for tensor,(name,dims) in zip(m.model.get_outputs(),abi[58:]):
            assert tensor.name==name and tensor.shape==[b,*dims]
        print('outputs',len(m.model.get_outputs()),[(i,o.name,o.shape) for i,o in enumerate(m.model.get_outputs()) if o.shape!=[b,*abi[58+i][1]] or o.name!=abi[58+i][0]],flush=True)
    ref=read('next',664608)
    off=0;results=[]
    for i,t in enumerate(m.states[0],5):
        n=int(np.prod(t.shape[1:]));width=264 if n==257 else n
        z=ref[:,off:off+n];off+=width
        if n==24576:z=z.reshape(b,512,48).transpose(0,2,1)
        p=t.get_data_to_numpy().copy()
        mse,cos=metrics(p,z)
        results.append((mse,cos))
        if not(mse<1e-5 and cos>.99999):
            print('state',i,mse,cos,p.reshape(b,-1)[0,:3],z.reshape(b,-1)[0,:3],flush=True)
    assert len(results)==53 and all(u<1e-5 and v>.99999 for u,v in results),step
    print('states',step,len(results),max(a for a,b1 in results),min(b1 for a,b1 in results),flush=True)
print('libs',set(l.split()[-1] for l in open('/proc/self/maps') if any(w in l for w in ['vosastable','vosanative','vosar95','mega.so','voice.so','parser.so'])))
# Each entry is a separate request. Host staging, input uploads, result retrieval
# and per-request delivery are included in both timing windows.
requests = [list(zip(*a)) for a in xs]
stage = [np.empty_like(v) for v in xs[0]]
for strategy in ("stack", "reuse"):
    tt=[]
    for j in range(105):
        batch=requests[j%3]
        start=time.perf_counter()
        if strategy=="stack":
            args=[np.stack(v) for v in zip(*batch)]
        else:
            for dst,parts in zip(stage,zip(*batch)):
                np.concatenate(parts,axis=0,out=dst.reshape((-1,*dst.shape[2:])))
            args=stage
        result=list(m.predict(*args))
        tt.append(1e3*(time.perf_counter()-start))
    times=np.asarray(tt[5:])
    print(strategy, "median p95 worst",np.percentile(times,[50,95,100]),"<=19.5",sum(times<=19.5),"/100")
