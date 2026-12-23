from common import *
import numpy as np,time,fast
from windcon.tracer import *
fast.trace_region(np.load('im_paris4.npy')[:200,:200])
for k in('paris4','0139','0172','1667'):
    im=np.load(f'im_{k}.npy'); t=time.time(); A=[p.xy for p in trace_region(SliceField(im))]; ta=time.time()-t; t=time.time(); Q=fast.trace_region(im); tb=time.time()-t
    print(k,len(A),len(Q),'identical paths',sum(a.shape==b.shape and np.abs(a-b).max()<1e-6 for a,b in zip(A,Q)),f'{ta:.2f}s {tb:.3f}s')
