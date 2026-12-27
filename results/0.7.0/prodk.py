"""prod.py places CFG OUT PER SEED | prod.py run CFG PLACES OUT WORKERS CODE(new|0.6.0)
Real composite traces, cut in two pieces, through fiberjoin.pieces.rejoin() itself. Every answer is read from its report."""
import sys,json,os,re,time,shutil; USED={}; MODE=sys.argv[1]; CODE=sys.argv[6] if MODE=='run' else 'new'
sys.path.insert(0,'/tmp/w/fj8' if CODE=='new' else '/tmp/w/fj060'); import numpy as np,tifffile; from concurrent.futures import ProcessPoolExecutor
from fiberjoin import cli; import fiberjoin.pieces as P; import fiberjoin.extend as E; import fiberjoin
CFG=sys.argv[2]; S={}; num=lambda n:int(n[1:]) if re.fullmatch(r'w\d{3}',n) else None
TPL=dict(np.load('/tmp/w/o/templates.npz')); near=lambda n:[m for m in sorted(S) if num(n) is None or num(m) is None or abs(num(m)-num(n))<=8]
med=lambda s,X:float(np.median(s.distance(np.asarray(X))))*s.voxel_um if len(X)>=6 else None
def build(p):
    """nodes of the composite, its labels; wrap n in piece 1, wrap `on` in piece 2 and across the gap"""
    s,t=S[p['source']],S[p['on']]; r,c=p['node']; g=p['gap_nodes']; L,W=p['half']; per=s.per_node
    if t is s: r2,c2=r,c
    else:
        d,(y,x)=t.nearest(s.xyz[r,c].astype(float)); r2,c2=int(round(y/t.per_node)),int(round(x/t.per_node))
    I,J=np.mgrid[-L:L+1,-W:W+1]; f=p['flip']; u,v=(I*f[0],J*f[1])
    def take(q,a,b):
        A,B=a+u,b+v; ok=(A>=0)&(B>=0)&(A<q.xyz.shape[0])&(B<q.xyz.shape[1]); o=np.zeros((*I.shape,3),np.float32); o[ok]=q.xyz[A[ok],B[ok]]; o[(o<=0).any(-1)]=0; return o
    # own index, counted into the gap: piece 1 is <=0, piece 2 is > g
    if p['shape']=='real':
        from scipy.ndimage import distance_transform_edt as D
        T=TPL['T'][p['tpl']]; f2=.192/(s.spacing*s.voxel_um/1000); q=[np.clip(np.round(np.arange(-h,h+1)/f2).astype(int)+39,0,78) for h in (L,W)]; lab=T[np.ix_(*q)].astype(int)
        da,db=D(lab!=1),D(lab!=2); first=da<=p['jump']*(da+db)   # the trace changes sheet somewhere inside the real gap
    else:
        k={'down':I,'right':J,'corner':np.minimum(I,J)}[p['shape']]; lab=np.where(k<=0,1,np.where(k>g,2,0)); first=k<=p['jump']*g
    G=np.where(first[...,None],take(s,r,c),take(t,r2,c2))
    # keep the mesh the way round it was
    if f[0]<0: G,lab=G[::-1],lab[::-1]
    if f[1]<0: G,lab=G[:,::-1],lab[:,::-1]
    lab=np.where((G>0).all(-1),lab,0); return G.copy(),lab.copy()
def rim(G,lab,k,n=8):
    from scipy.ndimage import distance_transform_edt as D
    m=(lab==k)&(D(lab!=3-k)<=n+12)&(G>0).all(-1); return G[m][::3].astype(float)
def places(a):
    n,i,PER,SEED,gaps=a; s=S[n]; rng=np.random.default_rng([SEED,i]); ct=cli._CT[0] if cli._CT else cli._CT.append(cli.load_ct(CFG)) or cli._CT[0]; nm=s.spacing*s.voxel_um/1000; o=[]; tr=0
    while len(o)<PER and tr<PER*20:
        tr+=1; shape=('down','right','corner','real','real','real','real','real')[int(rng.integers(8))]; half={'down':(7.4,5),'right':(5,7.4),'corner':(7.4,7.4),'real':(7.4,7.4)}[shape]; tpl=int(rng.integers(len(TPL['T']))); jump=round(float(rng.random()),3); L,W=(int(x/nm) for x in half); g=max(1,int(round((rng.choice(gaps) if rng.random()<.5 else rng.uniform(.2,2.2))/nm))); hard=len(o)%2; best=None
        if s.xyz.shape[0]<2*L+4 or s.xyz.shape[1]<2*W+4: continue
        for _ in range(6 if hard else 1):
            r,c=int(rng.integers(L+1,s.xyz.shape[0]-L-1)),int(rng.integers(W+1,s.xyz.shape[1]-W-1)); q=s.valid[r-L:r+L+1,c-W:c+W+1]
            if q.mean()<.97 or not s.valid[r,c] or any(max(abs(r-x),abs(c-y))*nm<8 for x,y in USED.get(n,[])+[z['node'] for z in o]): continue
            y=s.xyz[r-6:r+7:2,c-6:c+7:2].reshape(-1,3).astype(float); v=float(ct.sample(y[(y>0).all(1)]*ct.scale).mean())
            if best is None or v<best[0]: best=(v,r,c)
        if best is None: continue
        p=dict(tpl=tpl,jump=jump,source=n,on=n,shape=shape,gap_nodes=g,gap_mm=eval(str(TPL['M'][tpl]))[3] if shape=='real' else round(g*nm,2),half=[L,W],node=best[1:],flip=[int(x) for x in rng.choice([-1,1],2)],hard=hard,id=f'{n}-{len(o)}-{SEED}')
        G,lab=build(p); A,B=rim(G,lab,1),rim(G,lab,2)
        if min((lab==1).mean(),(lab==2).mean())<.04: continue
        nb=[f'w{num(n)+d:03d}' for d in(-1,1)] if num(n) else sorted((m for m in S if m!=n),key=lambda m:med(S[m],A) or 1e9)[:4]
        nb=[m for m in nb if m in S and (x:=med(S[m],A)) is not None and x<=1500 and (x>30 or num(n))]; rng.shuffle(nb); wrong=None
        for m in nb:
            q=dict(p,on=m); G2,l2=build(q); B2=rim(G2,l2,2)
            if (l2==2).mean()<.6*(lab==2).mean() or len(B2)<6: continue
            sep=[med(S[m],A),med(s,B2)]
            if max(sep)>1500: continue
            tr_=sorted({x for x in near(n) if min(med(S[x],A) or 1e9,med(S[x],B2) or 1e9)<=47}|{n,m}); wrong=dict(on=m,sep=round(min(sep),1),sep10=round(float(min(np.percentile(S[m].distance(A),10),np.percentile(s.distance(B2),10)))*s.voxel_um,1),hide=tr_); break
        o.append(dict(p,node=[int(x) for x in p['node']],wrong=wrong))
    return o
class Serial:
    def __init__(s,*a,**k): pass
    def __enter__(s): return s
    def __exit__(s,*a): return False
    def map(s,f,x,chunksize=1): return map(f,x)
CTS={}
def ct_of(url,scale=1.0,cache=None):
    if (url,scale) not in CTS: CTS[url,scale]=CT0(url,scale,None)
    return CTS[url,scale]
CT0=E.CT
def run(a):
    p,cfg=a; t0=time.time(); P.ProcessPoolExecutor=Serial; P.CT=ct_of; out=[]; n=p['source']; D=f"/tmp/w/compk/{os.path.basename(CFG)[:-5]}-{p['id']}"
    todo=[('right',0,n,[n])]+([('wrong',0,p['wrong']['on'],[]),('wrong',1,p['wrong']['on'],p['wrong']['hide'])] if p['wrong'] else [])
    for kind,h,on,drop in todo:
        q=dict(p,on=on); d=f'{D}-{kind}'
        if not os.path.exists(d+'/ok'):
            G,lab=build(q); mj=json.dumps(dict(scale=[1/S[n].spacing]*2,format='tifxyz',type='seg'))
            def save(x,m):
                os.makedirs(x,exist_ok=True); [tifffile.imwrite(f'{x}/{k}.tif',m[...,i].astype(np.float32)) for i,k in enumerate('xyz')]; open(x+'/meta.json','w').write(mj)
            save(d+'/trace.tifxyz',G); [save(f'{d}/pieces/p{k}.tifxyz',np.where((lab==k)[...,None],G,0)) for k in(1,2)]; open(d+'/ok','w').write('1')
        segs=[S[m] for m in near(n) if m not in drop]
        try:
            rep,links=P.rejoin(d+'/trace.tifxyz',d+'/pieces',segs,cfg['voxel_um'],cfg.get('level',1),cfg['ct'],cfg.get('ct_scale',1.0),None,d+'/surface.zarr',1); r=rep['pairs']; ans=r[0]['decision'] if r else 'no pair'
            x=dict(answer=ans,row={k:v for k,v in (r[0] if r else {}).items() if k!='tests'},sizes=sorted({(t['side'],t['size']) for t in r[0]['tests']}) if r else [])
        except ValueError as e: x=dict(answer='error',err=str(e))
        out.append(dict(id=p['id'],kind=kind,hidden=h,shape=p['shape'],gap=p['gap_mm'],hard=p['hard'],sep=p['wrong'] and p['wrong']['sep'],sep10=p['wrong'] and p['wrong']['sep10'],source=n,on=on,**x))
    for m in near(n): S[m]._chunks.clear()
    return out,round(time.time()-t0)
if __name__=='__main__':
    S.update(cli.load_segments(CFG)); cfg=json.load(open(CFG)); t=time.time()
    if MODE=='places':
        gaps=[]; 
        gaps=[eval(str(m))[3] for m in TPL['M']]; USED.update(json.load(open('/tmp/w/o/used_'+os.path.basename(CFG))))
        with ProcessPoolExecutor(4) as ex: R=sum(ex.map(places,[(n,i,int(sys.argv[4]),int(sys.argv[5]),gaps) for i,n in enumerate(sorted(S)) if not ('all0139' in CFG and n in ('w050','w051','w052','w053','w054','w055')) and not ('all1667' in CFG and n in ('w028','w029','w030','w031','w032','w033'))]),[])
        json.dump(R,open(sys.argv[3],'w')); from collections import Counter; print(len(R),'places',sum(bool(r['wrong']) for r in R),'with a wrong cut',sum(bool(r['wrong'] and r['wrong']['sep']>=47) for r in R),'at least 47 um apart',Counter(r['shape'] for r in R),round(time.time()-t))
    else:
        R=json.load(open(sys.argv[3])); f=sys.argv[4]; done={json.loads(l)['id'] for l in open(f)} if os.path.exists(f) else set(); R=[r for r in R if r['id'] not in done]
        with ProcessPoolExecutor(int(sys.argv[5])) as ex, open(f,'a') as o:
            for x,s in ex.map(run,[(r,cfg) for r in R]):
                [o.write(json.dumps(y)+'\n') for y in x]; o.flush()
        print('done',len(R),round(time.time()-t))
