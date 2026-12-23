"""Run windcon's tracer (numba port) on every 5th slice of the needed chunks. usage: trace.py SCROLL VARIANT[,VARIANT]"""
from common import *
import numpy as np,json,time,threading,requests,numcodecs,fast,cv2,os
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import label
sc,VARS=sys.argv[1],sys.argv[2].split(','); rows_only=[int(x) for x in sys.argv[3].split('-')] if len(sys.argv)>3 else None
cv2.setNumThreads(1); L=threading.local(); m=ZarrArray(VOL[sc],cache_dir='/tmp/w/wcache'); comp=m.compressor
def get(i):
    if not hasattr(L,'s'): L.s=requests.Session()
    for a in range(6):
        try:
            r=L.s.get(VOL[sc]+'/'+m.separator.join(map(str,i)),timeout=40)
            if r.status_code in(403,404): return i,None
            r.raise_for_status(); b=r.content; b=comp.decode(b) if comp else b; return i,np.frombuffer(b,np.uint8).reshape(128,128,128)
        except (requests.RequestException,ValueError):
            if a==5: raise
            time.sleep(1+a)
N=np.load(f'need_{sc}.npy')[:,::-1] # z,y,x chunk
rows=sorted(set(N[:,0].tolist())); need={k:N[N[:,0]==k] for k in rows}
if rows_only: rows=[k for k in rows if rows_only[0]<=k<=rows_only[1]]
net=ThreadPoolExecutor(64); cpu=ThreadPoolExecutor(4); one=ThreadPoolExecutor(1); cache={}
def load(k): return dict((i[1:],b) for i,b in net.map(get,[tuple(map(int,q)) for q in need[k]])) if k in need else {}
def adapt(im,v):
    if v=='default': return im,1.
    f=7.91/9.6; q=np.clip((im-112)*1.306+36,0,255); q[im<1]=0; return cv2.resize(q,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),f
def job(a):
    z,D=a; out={v:[] for v in VARS}; k=z//128; cur=D[k]
    if not cur: return z,out
    ks=np.array(list(cur)); y0,x0=ks.min(0); M=np.zeros(ks.max(0)-(y0,x0)+1,bool); M[tuple((ks-(y0,x0)).T)]=True; lab,n=label(M,np.ones((3,3)))
    for c in range(1,n+1):
        p=np.argwhere(lab==c); lo=p.min(0); hi=p.max(0)+1; im=np.zeros((hi-lo)*128,np.float32)
        for i,j in p:
            acc=np.zeros((128,128),np.float32); w=0
            for zz in range(z-2,z+3):
                b=D.get(zz//128,{}).get((i+y0,j+x0))
                if b is not None: acc+=b[zz%128]; w+=1
            if w: im[(i-lo[0])*128:(i-lo[0]+1)*128,(j-lo[1])*128:(j-lo[1]+1)*128]=acc/w
        o=np.array([(lo[1]+x0)*128,(lo[0]+y0)*128],float)
        for v in VARS:
            q,f=adapt(im,v)
            out[v]+=[(r+.5)/f-.5+o if f!=1 else r+o for r in fast.trace_region(q)]
    return z,out
fast.trace_region(np.random.rand(100,100)*200)
for v in VARS: os.makedirs(f'paths_{sc}_{v}',exist_ok=True)
fut={}; t0=time.time()
def want(k):
    if k not in fut and k in need: fut[k]=one.submit(load,k)
for n,k in enumerate(rows):
    if all(os.path.exists(f'paths_{sc}_{v}/{k}.npz') for v in VARS): continue
    for d in(-1,0,1,2): want(k+d)
    D={k+d:fut[k+d].result() if k+d in fut else {} for d in(-1,0,1)}
    for j in list(fut):
        if j<k-1: del fut[j]
    zs=[z for z in range(-(-k*128//5)*5,(k+1)*128,5)]; R=list(cpu.map(job,[(z,D) for z in zs]))
    for v in VARS:
        P=[(z,p) for z,o in R for p in o[v]]
        np.savez(f'paths_{sc}_{v}/{k}.tmp.npz',xy=np.concatenate([p for _,p in P]).astype('f4') if P else np.zeros((0,2),'f4'),n=[len(p) for _,p in P],z=[z for z,_ in P]); os.replace(f'paths_{sc}_{v}/{k}.tmp.npz',f'paths_{sc}_{v}/{k}.npz')
    print(sc,f'{n+1}/{len(rows)} row {k} chunks {len(need[k])}',{v:sum(len(o[v]) for _,o in R) for v in VARS},f'{time.time()-t0:.0f}s',flush=True)
