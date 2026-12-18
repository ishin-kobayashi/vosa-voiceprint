import numpy as np
from bisect import bisect_right
def compact(ops,raw):
    sizes={int(a):int(n) for a,n in raw};base=sorted(sizes)
    ref={};last={};start={}
    folded={}
    for r in ops:
        if r[0]==22 and r[1]<1<<26:
            c=int(r[1])-24576
            assert sizes[c]==sizes[c+24576]==12288
            folded[c+24576]=c
            sizes[c]=36864
    for i,r in enumerate(ops):
        code=int(r[0]);cols=[1,2]
        if code in (4,5,14):cols+=[3]
        if code==22:cols+=[5,6,7]
        if code==24:cols+=[5]
        for j in cols:
            a=int(r[j])
            if a>=1<<26:continue
            root=base[bisect_right(base,a)-1]
            root=folded.get(root,root)
            ref[i,j]=root;start.setdefault(root,i);last[root]=i
    active={};remap={}
    total=0
    for t in range(len(ops)):
        active={x:y for x,y in active.items() if last[x]>=t}
        for x in sorted((x for x,i in start.items() if i==t),key=lambda x:-sizes[x]):
            p=0;n=(sizes[x]+127)&~127
            for k,(q,h) in sorted(active.items(),key=lambda it:it[1]):
                if q-p>=n:break
                p=q+h
            active[x]=(p,n);remap[x]=p;total=max(total,p+n)
    for (i,j),x in ref.items():ops[i,j]+=remap[x]-x
    return total
