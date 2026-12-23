import sys,json,numpy as np; from cases import cases; from fiberjoin import cli
from concurrent.futures import ThreadPoolExecutor
from common import *
sc=sys.argv[1]; th=4 if sc=='1667' else 1
cfg=[f'/home/user/fiberjoin/examples/PHerc{sc}.json']+([f'/tmp/w/hold{sc}.json'] if sc!='1667' else [])
S={}
for c in cfg: S.update(cli.load_segments(c))
scale=.25 if sc=='1667' else 1.
np.savez_compressed(f'/tmp/w/mesh_{sc}.npz',**{n:np.where(s.valid[::th,::th,None],s.xyz[::th,::th]*scale,np.nan).astype('f4') for n,s in S.items()})
json.dump({n:dict(per=s.per_node*th,px=s.px_mm) for n,s in S.items()},open(f'/tmp/w/mesh_{sc}.json','w'))
v=ZarrArray(VOL[sc],cache_dir='/tmp/w/wcache'); need=set(); C=cases(sc); vx=.107
for c in C:
    s=S[c['source']]; px=s.px_mm; sw=c['side'] in('right','left'); sg=-1 if c['side'] in('above','left') else 1
    D=int(5/px); g=int(c['gap_mm']/px); lo,hi=sorted((c['edge']-sg*D,c['edge']+sg*(g+D))); A=int(c['along']/px/2)
    r=(c['centre']-A,c['centre']+A) if sw else (lo,hi); k=(lo,hi) if sw else (c['centre']-A,c['centre']+A); p=s.per_node
    st=max(1,round(2.5/ p*1)) if p<5 else 1
    X=s.xyz[max(0,int(r[0]/p)):int(r[1]/p)+1,max(0,int(k[0]/p)):int(k[1]/p)+1]; X=X[::th,::th]; X=X[(X>0).all(-1)]*scale
    for o in np.array(np.meshgrid([-64,0,64],[-64,0,64],[-3,3])).reshape(3,-1).T: need.update(map(tuple,np.unique(((X+o)//128).astype(int),axis=0)))
N=np.array(sorted(need)); N=N[((N>=0)&(N[:,::-1]*128<np.array(v.shape))).all(1)]; np.save(f'/tmp/w/need_{sc}.npy',N)
import collections; print(sc,len(C),collections.Counter(c['set'] for c in C),'chunks',len(N),'GB',len(N)*2.097/1e3,'z rows',len(np.unique(N[:,2])))
