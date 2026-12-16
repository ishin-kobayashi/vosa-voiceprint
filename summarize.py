"""Verify latency logs against per-round observations, then print CSV."""
import csv, math, re, sys
from pathlib import Path
path=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow('test users batch streams rounds first_ms mean_ms p50_ms p95_ms p99_ms max_ms over19.5'.split())
for f in sorted(path.glob('*.csv')):
    if not f.with_suffix('.log').is_file():continue
    text=f.with_suffix('.log').read_text()
    with f.open() as raw:
        values=sorted(float(row['latency_ms']) for row in csv.DictReader(raw))
    def value(k):return re.search(r'(?:^|\s)'+re.escape(k)+r'=([\d.]+)',text).group(1)
    n=len(values)
    assert n==int(value('rounds'))
    flux=[sum(values)/n]+[values[math.ceil(p*n)-1] for p in (.5,.95,.99,1)]
    for key,x in zip(('avg','p50','p95','p99','max'),flux):
        assert abs(float(value(key))-x)<1e-6,(f,key,x)
    misses=sum(v>19.5 for v in values)
    assert misses==int(value('over19.5'))
    writer.writerow([f.stem,value('N'),value('micro'),value('streams'),n,value('first_ms'),*[round(x,6) for x in flux],misses])

