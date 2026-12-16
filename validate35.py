"""Recompute acceptance from raw CSV and all per-step error logs. Run from this directory."""
import csv,math,re,subprocess,sys
from pathlib import Path
for tool,dest in [('verify7.py','accuracy.csv'),('summarize.py','summary.csv')]:
    if subprocess.check_output([sys.executable,tool],text=True)!=Path(dest).read_text():
        raise ValueError('summary mismatch '+dest)
def indexed(name):
    with open(name,newline='') as f:return {r[next(iter(r))]:r for r in csv.DictReader(f)}
acc=indexed('accuracy.csv')
stats=indexed('summary.csv')
for name in ('full128','fresh128','rotate128','single128'):
    d=stats[name]
    a=acc[name]
    run=Path('results',name+'.log').read_text()
    if 'N=128 micro='+('128 streams=1' if name=='single128' else '56 streams=2')+' blocks=8' not in run:raise ValueError(name)
    if 'rounds=1000 warmup=5' not in run:raise ValueError(name)
    if name=='rotate128' and 'rotating_frames=3' not in run:raise ValueError(name)
    if [int(i) for i in re.findall(r'^frame=(\d+)',run,re.M)]!=[1,2]:raise ValueError(name)
    with open(Path('results',name+'.csv')) as f:
        ms=sorted(float(row['latency_ms']) for row in csv.DictReader(f))
    if len(ms)!=1000 or int(a['steps'])!=3:raise ValueError(name)
    for field,v in [('mean_ms',sum(ms)/1000),('p99_ms',ms[989]),('max_ms',ms[-1])]:
        if abs(float(d[field])-v)>1e-5:raise ValueError((name,field))
    passed=(int(a['initial_over_limit'])==0 and all(0<m<=19.5 for m in ms))
    print(name,'mean %.6f p99 %.6f max %.6f misses %s'%(sum(ms)/1000,ms[989],ms[-1],a['timed_over_limit']), 'PASS' if passed else 'OUTSIDE LIMIT')
    if not passed:raise ValueError('128-way acceptance failed')

