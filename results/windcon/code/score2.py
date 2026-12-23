"""Which wrap do windcon's chains lead to, from the source side of each gap? Rules fixed before looking at any result:
- a path vertex is on a wrap if that wrap is the nearest one and lies within 6 px (windcon's own tolerance, ~57 um)
- a chain (windcon's default linking) touches a side if one of its paths has 5 consecutive vertices there (windcon's own rule)
- JOIN if at least one chain leads across and >=80 % of the crossing chains agree on one wrap (fiberjoin's limit is also 0.8)
- right = the source's own official wrap, or a wrap within 47 um of it there (fiberjoin's rule)
- added after the first partial look, in windcon's favour: a far vertex within 6 px of the source's wrap counts as on it even if another wrap is nearer"""
import sys,json,os,numpy as np,time
from collections import Counter,OrderedDict
from scipy.spatial import cKDTree
from cases import cases
sc,var=sys.argv[1],sys.argv[2]; FF=9.6/7.91 if sc=='0172' else 1; TAU=6*FF; UM={'0139':9.362,'0172':7.91,'1667':9.6}[sc]
M=dict(np.load(f'mesh_{sc}.npz')); info=json.load(open(f'mesh_{sc}.json')); NM=json.load(open(f'names_{sc}.json')); NEED=sorted(set(np.load(f'need_{sc}.npy')[:,2].tolist()))
if sc=='0139': M['trace']=np.load('trace_xyz.npy'); info['trace']=dict(per=10.25,px=.018724)
HV={k for k in NEED if os.path.exists(f'lab_{sc}_{var}/{k}.npz')}; have=lambda k:k in HV
LOG=None
T={}
def tree(n):
    if n not in T: X=M[n]; v=np.isfinite(X).all(-1); T[n]=(cKDTree(X[v]),np.argwhere(v),X)
    return T[n]
def ndist(n,p):
    t,nn,X=tree(n); d,k=t.query(p); i,j=nn[k].T; H,W=X.shape[:2]
    a=X[np.minimum(i+1,H-1),j]-X[np.maximum(i-1,0),j]; b=X[i,np.minimum(j+1,W-1)]-X[i,np.maximum(j-1,0)]; n_=np.cross(a,b); z=np.linalg.norm(n_,axis=-1); al=np.abs(((p-X[i,j])*n_).sum(-1))/np.maximum(z,1e-6)
    return np.where((d<30)&np.isfinite(z)&(z>1e-6),al,d),i,j,d
# global chains
off={}; tot=0; links=[]; pl=None
for k in NEED:
    if not have(k): continue
    a=np.load(f'lab_{sc}_{var}/{k}.npz'); n=len(a['o'])-1; off[k]=tot; L=a['links']
    if len(L):
        L=L.copy(); x=L[:,0]; neg=x<0
        L[:,1]+=tot; L[~neg,0]+=tot
        if neg.any(): L[neg,0]=off.get(k-1,0)+(-1-L[neg,0])
        links.append(L)
    tot+=n
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
E=np.concatenate(links); CH=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(tot,tot)),directed=False)[1]
C_=OrderedDict()
def row(k):
    if k in C_: C_.move_to_end(k); return C_[k]
    a=np.load(f'lab_{sc}_{var}/{k}.npz'); r={x:a[x] for x in('V','o','lab','dn','rc','tg','td','ti','tj')}; r['p']=np.repeat(np.arange(len(r['o'])-1),np.diff(r['o'])); C_[k]=r
    while len(C_)>14: C_.popitem(last=False)
    return r
def runs(m,p,q=5): # paths having q consecutive True vertices
    if len(m)<q: return np.zeros(0,int)
    s=np.lib.stride_tricks.sliding_window_view(m,q).all(1)&(p[q-1:]==p[:-q+1]); return np.unique(p[:-q+1][s])
def solve(c,La=None):
    src=c['source']; X=M[src]; px,per=info[src]['px'],info[src]['per']; sw=c['side'] in('right','left'); sg=-1 if c['side'] in('above','left') else 1
    D=5/px; g=c['gap_mm']/px; A=c['along']/px/2; near=sorted((c['edge']-sg*D,c['edge'])); far=sorted((c['edge']+sg*g,c['edge']+sg*(g+D))); al=(c['centre']-A,c['centre']+A)
    box=lambda u:((al,u) if sw else (u,al))
    def pts(u):
        r,k=box(u); Y=X[max(0,int(r[0]/per)):int(r[1]/per)+1,max(0,int(k[0]/per)):int(k[1]/per)+1]; return Y[np.isfinite(Y).all(-1)]
    PN,PF=pts(near),pts(far)
    if len(PN)<4: return None
    PF_=PF if len(PF)>=4 else PN
    # wraps coinciding with the source at the two sides
    ed=lambda e:np.array([X[int(a/per),int(b/per)] for t in range(int(al[0]),int(al[1]),10) for a,b in [((t,e) if sw else (e,t))] if 0<=int(a/per)<X.shape[0] and 0<=int(b/per)<X.shape[1] and np.isfinite(X[int(a/per),int(b/per)]).all()])
    names=[n for n in NM if n!='trace'] if src!='trace' else NM
    def same(e):
        p=ed(e); lo,hi=(p.min(0)-60,p.max(0)+60) if len(p) else (0,0); return {src}|({n for n in names if n!=src and np.median(ndist(n,p)[0])*UM<=47} if len(p) else set())
    sN,sF=same(c['edge']),same(c['edge']+sg*g)
    def rows(P): return [k for k in range(int(P[:,2].min())//128,int(P[:,2].max())//128+1) if k in NEED]
    kn,kf=rows(PN),rows(PF_)
    if not all(have(k) for k in kn+kf): return None
    inn=lambda i,j,u:((i*per>=box(u)[0][0])&(i*per<=box(u)[0][1])&(j*per>=box(u)[1][0])&(j*per<=box(u)[1][1]))
    S=set()
    for k in kn:
        r=row(k)
        if src=='trace': m=np.zeros(len(r['V']),bool); q=(r['td']<=TAU)&(r['td']<=r['dn'][r['tg']])&inn(r['ti'],r['tj'],near)&(La is None or La[r['ti'].astype(int),r['tj'].astype(int)]==c['a']); m[r['tg'][q]]=True
        else:
            m=(r['dn']<=TAU)&(r['lab']==NM.index(src))&inn(r['rc'][:,0],r['rc'][:,1],near)
            if La is not None: h=np.flatnonzero(m); m[h]=La[r['rc'][h,0].astype(int),r['rc'][h,1].astype(int)]==c['a']
            for n in sN-{src,'trace'}: # a coinciding official wrap may be the nearest one
                h=np.flatnonzero((r['dn']<=TAU)&(r['lab']==NM.index(n)))
                if len(h):
                    d,i,j,_=ndist(src,r['V'][h]); ok=(d<=TAU)&inn(i,j,near)
                    if La is not None: ok&=La[i,j]==c['a']
                    m[h[ok]]=True
        S|=set(CH[off[k]+runs(m,r['p'])].tolist())
    cr={}
    if S:
        SA=np.array(sorted(S)); votes={}
        for k in kf:
            r=row(k); on=np.isin(CH[off[k]+r['p']],SA); lo,hi=PF_.min(0)-60,PF_.max(0)+60; h=np.flatnonzero(on&((r['V']>lo)&(r['V']<hi)).all(1))
            if not len(h): continue
            ds,i,j,d3=ndist(src,r['V'][h]); ok=inn(i,j,far)&(d3<45); h,i,j,ds=h[ok],i[ok],j[ok],ds[ok]
            lb=np.full(len(r['V']),-1,int); lb[h]=np.where(r['dn'][h]<=TAU,r['lab'][h],-1)
            lb[h[ds<=TAU]]=NM.index(src) # windcon's own scoring: within 6 px of the true sheet is correct
            if src=='trace': td=np.full(len(r['V']),99.); td[r['tg']]=r['td']; q=(td[h]<=TAU)&(td[h]<=r['dn'][h]); lb[h[q]]=NM.index('trace')
            if La is not None: # on the source itself only the facing piece counts
                q=(lb[h]==NM.index(src))&(La[i,j]!=c['b']); lb[h[q]]=len(NM) # still the source sheet, but not the facing piece
            for n in np.unique(lb[lb>=0]):
                for t in runs(lb==n,r['p']):
                    if LOG is not None: g=(lb==n)&(r['p']==t); LOG.append((int(CH[off[k]+t]),(NM+['-'])[n],*r['V'][g].mean(0).tolist(),int(g.sum())))
                    v=votes.setdefault(int(CH[off[k]+t]),Counter()); v[(NM+['-'])[n]]+=1
        for v in votes.values():
            w=v.most_common(1)[0][0]
            if w=='-' and v[src]: w=src
            if w!='-': cr[w]=cr.get(w,0)+1
    return dict(cross=cr,src=len(S),same=sorted(sF))
def verdict(r):
    if not r or not r['cross']: return None,None
    t=sum(r['cross'].values()); ok=sum(v for k,v in r['cross'].items() if k in r['same']); o=max([v for k,v in r['cross'].items() if k not in r['same']],default=0)
    return ('join',True) if ok/t>=.8 else ('join',False) if o/t>=.8 else ('mixed',None)
if __name__=='__main__':
    pre=tuple(sys.argv[3].split(',')) if len(sys.argv)>3 else ('',); out=[]; t0=time.time()
    lab=dict(np.load('cuts/official-labels.npz')) if sc=='0139' else {}
    if sc=='0139': lab['trace']=np.load('cuts/L.npy')
    C=[c for c in cases(sc) if c['set'].startswith(pre)]; zc=lambda c:np.nanmean(M[c['source']][int(min(max((c['centre'] if c['side'] in('left','right') else c['edge'])/info[c['source']]['per'],0),len(M[c['source']])-1)),:,2]); C.sort(key=zc)
    for c in C:
        r=solve(c,lab[c['source']] if 'a' in c else None); out.append(dict(set=c['set'],id=c['id'],source=c['source'],side=c['side'],r=r,v=verdict(r)))
    json.dump(out,open(f'wc_{sc}_{var}_{pre[0] or "all"}.json','w'))
    for st in sorted({o['set'] for o in out}): print(st,dict(Counter(('none' if not o['v'][0] else o['v'][0]+{True:' right',False:' WRONG',None:''}[o['v'][1]]) if o['r'] else 'n/a' for o in out if o['set']==st)))
    print('crossing chains right/wrong',sum(v for o in out if o['r'] for k,v in o['r']['cross'].items() if k in o['r']['same']),sum(v for o in out if o['r'] for k,v in o['r']['cross'].items() if k not in o['r']['same']),f'{time.time()-t0:.0f}s')
