from pathlib import Path
import sys,ctypes as c
f=c.CDLL('./mega.so').accepts_plan
f.argtypes=[c.POINTER(c.c_int),c.c_ulonglong]
path=Path(sys.argv[1])
with path.open('rb') as inp:b=(c.c_int*2232).from_buffer_copy(inp.read(2232*4))
n=path.stat().st_size
checks=[f(b,n),f(b,n-4)]
b[23]+=8
checks.append(f(b,n))
print(*checks)
if checks!=[1,0,0]:raise SystemExit('unexpected plan validation')
