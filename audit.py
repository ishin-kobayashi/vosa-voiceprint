"""Per-user measured result checks using only NumPy and CPU memory maps."""
from pathlib import Path
import numpy as np, csv, ast,sys
d=Path(sys.argv[1] if len(sys.argv)>1 else "b16")
frames=int(sys.argv[2]) if len(sys.argv)>2 else 3
B=(d/'x.bin').stat().st_size//(4352*4)
tree=ast.parse(Path(__file__).with_name("model.py").read_text(encoding='utf-8-sig'))
names=next([a.arg for a in f.args.args[6:]] for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='model_spnet_df' for f in c.body if isinstance(f,ast.FunctionDef) and f.name=='forward')
del tree
def views(f,width):
    assert f.stat().st_size==4*B*width
    return np.memmap(f,dtype='f',mode='r',shape=(B,width))
fields=['round','user','name','mse','cos','max_abs','pass']
allrows=[]
def check(name,x,y):
    x=x.astype('d')
    y=y.astype('d')
    diff=x-y
    mse=(diff*diff).mean()
    denom=np.sqrt((x*x).sum()*(y*y).sum())
    sim=float((x*y).sum()/denom) if denom else float(np.array_equal(x,y))
    row=(t,u,name,mse,sim,np.abs(diff).max(),int(mse<1e-5 and sim>.99999))
    allrows.append(row)
    writer.writerow(row)
with (d/'audit.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(fields)
    for t in range(frames):
        sub=d/str(t) if t else d
        y=views(sub/'y.bin',1024)
        yy=views(d/f'measured_y_{t}.bin',1024)
        a=views(sub/'next.bin',664608)
        b=views(d/f'measured_next_{t}.bin',664608)
        for u in range(B):
            check('output',y[u],yy[u])
            pos=0
            for name in names:
                n=257 if name.startswith('u_unit') else 24576 if name.startswith(('enc_state','fb0')) else 12288
                check(name,a[u,pos:pos+n],b[u,pos:pos+n])
                pos+=264 if n==257 else n
            assert pos==664608 and len(names)==53
        del y,yy,a,b
for outputs in (True,False):
    rows=[r for r in allrows if (r[2]=='output')==outputs]
    print(len(rows),'max MSE',max(rows,key=lambda x:x[3]),'min cos',min(rows,key=lambda x:x[4]),'failures',sum(not r[-1] for r in rows))
if not all(r[-1] for r in allrows):
    print('first failure',next(r for r in allrows if not r[-1]))
    sys.exit(2)
