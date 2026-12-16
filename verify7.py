"""Verify raw logs per step and recheck timing from raw CSV. Run in the release directory."""
from pathlib import Path
import csv,math,re,statistics,sys
root=Path('results')
def samples(text,key):
 return [float(x) for x in re.findall(r'(?:^|\s)'+re.escape(key)+r'=([^\s]+)',text,re.M)]
def check(path,steps):
 data=path.read_text()
 expected_layout={"full2":[2],"full8":[8],"full80":[24,24,24,8],"full88":[16]*5+[8],"repeat88":[24,24,24,16],"full96":[24]*4,"again96":[24]*4,"repeat96":[8,40,40,8],"full104":[8,48,40,8],"again104":[8,48,40,8],"full112":[8,48,48,8],"full128":[8,56,56,8],"fresh128":[8,56,56,8],"rotate128":[8,56,56,8],"single128":[128]}
 if path.stem in expected_layout:
  found=re.search(r"partitions=([0-9,]+)",data)
  if not found:raise ValueError((path,"missing partitions"))
  layout=[int(x) for x in found[1].strip(",").split(",")]
  if layout!=expected_layout[path.stem] or sum(layout)!=int(samples(data,"N")[0]):raise ValueError((path,layout))
 groups=[]
 for kind in ['output','state']:
  rows='\n'.join(x for x in data.splitlines() if x.startswith(kind+' '))
  losses=samples(rows,'worst_mse');cs=samples(rows,'min_cos')
  if len(losses)!=steps or len(cs)!=steps:raise ValueError((path,kind,'incomplete log'))
  if not all(0<=x<1e-5 for x in losses) or not all(0.99999<x<1.000000001 for x in cs):raise ValueError((path,kind,'precision'))
  groups.extend([max(losses),min(cs)])
 csvfile=path.with_suffix('.csv')
 if not csvfile.is_file():raise ValueError((path,"missing raw CSV"))
 if csvfile.exists():
  times=samples(data,'first_ms')+samples(data,'ms')
  if len(times)!=steps:raise ValueError((path,'accuracy step timing'))
  expected=int(samples(data,"rounds")[0])
  with csvfile.open() as f:obs=list(csv.DictReader(f))
  if len(obs)!=expected or [int(x['round']) for x in obs]!=list(range(expected)):raise ValueError((path,'missing samples'))
  durations=[float(x['latency_ms']) for x in obs]
  if not all(0<x<math.inf for x in times+durations):raise ValueError('invalid duration')
  missed=sum(t>19.5 for t in durations)
  if samples(data,'over19.5')!=[missed]:raise ValueError((path,'missed count'))
  groups.extend([sum(t>19.5 for t in times),missed,max(durations)])
 else:groups.extend(['','',''])
 return [path.stem,steps]+groups
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('case steps output_max_mse output_min_cos state_max_mse state_min_cos initial_over_limit timed_over_limit timed_max_ms'.split())
for n in (2,8,96,104,112,128):
 w.writerow(check(root/('full%d.log'%n),{2:64,8:16}.get(n,3)))

for tag in ("fresh128","rotate128","single128"):
 w.writerow(check(root/(tag+".log"),3))
