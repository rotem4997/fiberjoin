"""Per z-row: smooth windcon's paths, find the nearest wrap of every vertex, link neighbouring slices. usage: label.py SCROLL VARIANT"""
from common import *
import numpy as np,json,os,time
from scipy.spatial import cKDTree
from windcon.chains import link_slices,smooth_path
sc,var=sys.argv[1:3]; F=9.6/7.91 if sc=='0172' else 1.; TAU=6*F; M=dict(np.load(f'mesh_{sc}.npz'))
if sc=='0139': M['trace']=np.load('trace_xyz.npy')
U=4; names=sorted(M); json.dump(names,open(f'names_{sc}.json','w')); D={}
def dense(X,z0,z1):
    zr=X[...,2]; ok=np.flatnonzero(np.nanmax(np.where(np.isfinite(zr),zr,-1e9),1)>=z0-60); ok2=np.flatnonzero(np.nanmin(np.where(np.isfinite(zr),zr,1e9),1)<=z1+60); r=np.intersect1d(ok,ok2)
    if len(r)<2: return None
    a=max(r.min()-1,0); b=min(r.max()+2,len(X)); X=X[a:b]; A,B,C,E=X[:-1,:-1],X[1:,:-1],X[:-1,1:],X[1:,1:]; good=np.isfinite(A+B+C+E).all(-1); i,j=np.nonzero(good); A,B,C,E=A[good],B[good],C[good],E[good]
    n=np.cross(B+E-A-C,C+E-A-B); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9; P=[];I=[];J=[]
    for u in (np.arange(U)+.5)/U:
        for v in (np.arange(U)+.5)/U: P.append((1-u)*(1-v)*A+u*(1-v)*B+(1-u)*v*C+u*v*E); I.append(a+i+u); J.append(j+v)
    P=np.concatenate(P); k=(P[:,2]>z0-8)&(P[:,2]<z1+8); return P[k].astype('f4'),np.concatenate(I)[k].astype('f4'),np.concatenate(J)[k].astype('f4'),np.tile(n,(U*U,1))[k].astype('f4')
os.makedirs(f'lab_{sc}_{var}',exist_ok=True); prev=None
def do(k):
    global prev
    a=dict(np.load(f'paths_{sc}_{var}/{k}.npz')); n=a['n'].astype(int); o=np.concatenate([[0],np.cumsum(n)]).astype(int); zz=a['z']; t0=time.time()
    P=[smooth_path(a['xy'][o[t]:o[t+1]],3.) for t in range(len(n))] if len(n) else []; V=np.c_[np.concatenate(P),np.repeat(zz,n)] if P else np.zeros((0,3))
    Q=[(m,dense(M[m],k*128,k*128+128)) for m in names]; Q=[(m,q) for m,q in Q if q is not None and len(q[0])]
    lab=np.full(len(V),-1,'i1'); dn=np.full(len(V),99,'f4'); rc=np.zeros((len(V),2),'f4')
    for part in(['trace'],[m for m in names if m!='trace']): # the trace is stored apart, so that it never hides an official wrap
        q=[(m,x) for m,x in Q if m in part]
        if not q or not len(V): 
            continue
        X=np.concatenate([x[0] for _,x in q]); I=np.concatenate([x[1] for _,x in q]); Jc=np.concatenate([x[2] for _,x in q]); Nn=np.concatenate([x[3] for _,x in q]); w=np.concatenate([np.full(len(x[0]),names.index(m)) for m,x in q])
        d,h=cKDTree(X).query(V,distance_upper_bound=12*F,workers=2); g=np.flatnonzero(np.isfinite(d)); h=h[g]; al=np.abs(((V[g]-X[h])*Nn[h]).sum(1))
        if part==['trace']: tl=(g,al.astype('f4'),I[h],Jc[h])
        else: lab[g]=w[h]; dn[g]=al; rc[g]=np.c_[I[h],Jc[h]]
    if 'tl' not in dir() and 'tl' not in locals(): tl=(np.zeros(0,int),)+(np.zeros(0,'f4'),)*3
    by={}
    for t,z in enumerate(zz): by.setdefault(int(z),[]).append(t)
    LK=[]
    if prev and prev[0]==k-1:
        z=prev[1]
        if z+5 in by: LK+=[(-1-prev[2][x],by[z+5][y]) for x,y in link_slices(prev[3],[P[t]/F for t in by[z+5]])]
    for z in sorted(by):
        if z+5 in by: LK+=[(by[z][x],by[z+5][y]) for x,y in link_slices([P[t]/F for t in by[z]],[P[t]/F for t in by[z+5]])]
    if by: z=max(by); prev=(k,z,by[z],[P[t]/F for t in by[z]])
    np.savez(f'lab_{sc}_{var}/{k}.tmp.npz',V=V.astype('f4'),o=o,z=zz,lab=lab,dn=dn,rc=rc,tg=tl[0],td=tl[1],ti=tl[2],tj=tl[3],links=np.array(LK,int).reshape(-1,2)); os.replace(f'lab_{sc}_{var}/{k}.tmp.npz',f'lab_{sc}_{var}/{k}.npz')
    print(sc,k,len(n),'on a wrap',round(float((dn<=TAU).mean()),2),f'{time.time()-t0:.0f}s',flush=True)
for k in sorted(set(np.load(f'need_{sc}.npy')[:,2].tolist())):
    while not os.path.exists(f'paths_{sc}_{var}/{k}.npz'): time.sleep(3)
    do(k)
