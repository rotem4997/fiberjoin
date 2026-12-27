"""touch.py CFG OUT PER SEED [SKIP,...]: cuts placed where a neighbouring wrap TOUCHES the traced one (within 30 um at the cut) and lies 47 um or more
off in the median on both sides: the trace can slip there from one sheet to the next, as in nature. Same record as prodg.py, same build()."""
import sys,json; CFG,OUT,PER,SEED=sys.argv[1:5]; SKIP=set(sys.argv[5].split(',')) if len(sys.argv)>5 else set(); PER,SEED=int(PER),int(SEED)
sys.argv=['prodg','places',CFG]; sys.path.insert(0,'/tmp/w/o'); import prodk as G; import numpy as np; from concurrent.futures import ProcessPoolExecutor
USED=json.load(open('/tmp/w/o/used_'+CFG.split('/')[-1])); S,num,med,near=G.S,G.num,G.med,G.near
def one(a):
    n,i=a; s=S[n]; rng=np.random.default_rng([SEED,i,7]); nm=s.spacing*s.voxel_um/1000; o=[]
    nb=[m for m in S if m!=n and (num(n) is None or abs(num(m)-num(n))<=1)]; H,W0=s.xyz.shape[:2]
    ij=np.argwhere(s.valid); ij=ij[rng.permutation(len(ij))[:6000]]; pts=s.xyz[tuple(ij.T)].astype(float); C=[]
    for m in nb:
        d=S[m].distance(pts)*s.voxel_um; C+=[(m,*ij[k]) for k in np.flatnonzero(d<=30)]
    rng.shuffle(C); used=list(map(tuple,USED.get(n,[]))) 
    for m,r,c in C[:1500]:
        if len(o)>=PER: break
        r,c=int(r),int(c); shape=('down','right','corner','real','real')[int(rng.integers(5))]; half={'down':(7.4,5),'right':(5,7.4),'corner':(7.4,7.4),'real':(7.4,7.4)}[shape]; L,W=(int(x/nm) for x in half)
        if r<L+1 or c<W+1 or r>H-L-2 or c>W0-W-2 or s.valid[r-L:r+L+1,c-W:c+W+1].mean()<.97 or any(max(abs(r-x),abs(c-y))*nm<8 for x,y in used): continue
        g=max(1,int(round(rng.choice([.19,.19,.4,.8])/nm))); tpl=int(rng.integers(len(G.TPL['T'])))
        p=dict(tpl=tpl,jump=round(float(rng.random()),3),source=n,on=n,shape=shape,gap_nodes=g,gap_mm=eval(str(G.TPL['M'][tpl]))[3] if shape=='real' else round(g*nm,2),half=[L,W],node=[r,c],flip=[int(x) for x in rng.choice([-1,1],2)],hard=2,id=f'{n}-t{len(o)}-{SEED}')
        g0,lab=G.build(p); A,B=G.rim(g0,lab,1),G.rim(g0,lab,2)
        if min((lab==1).mean(),(lab==2).mean())<.04: continue
        G2,l2=G.build(dict(p,on=m)); B2=G.rim(G2,l2,2)
        if (l2==2).mean()<.6*(lab==2).mean() or len(B2)<6: continue
        sep=[med(S[m],A),med(s,B2)]
        if None in sep or min(sep)<47 or max(sep)>400: continue
        hide=sorted({x for x in near(n) if min(med(S[x],A) or 1e9,med(S[x],B2) or 1e9)<=47}|{n,m}); used.append((r,c))
        o.append(dict(p,wrong=dict(on=m,sep=round(min(sep),1),sep10=round(float(min(np.percentile(S[m].distance(A),10),np.percentile(s.distance(B2),10)))*s.voxel_um,1),hide=hide)))
    return o
if __name__=='__main__':
    S.update(G.cli.load_segments(CFG)); ns=[(n,i) for i,n in enumerate(sorted(S)) if n not in SKIP]
    with ProcessPoolExecutor(4) as ex: R=sum(ex.map(one,ns),[])
    json.dump(R,open(OUT,'w')); print(CFG,len(R),'places on',len({r['source'] for r in R}),'of',len(ns),'wraps; sep',np.percentile([r['wrong']['sep'] for r in R],[10,50,90]) if R else '')
