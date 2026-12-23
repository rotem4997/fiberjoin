"""numba port of windcon.tracer.trace_region (default parameters), checked against the original in check_fast.py"""
import numpy as np, numba as nb
from scipy import ndimage
from windcon.tracer import TraceParams
J=nb.njit(nogil=True,cache=True,fastmath=False)
P=TraceParams()
W,DS,TH,CAP,AIR,MINP,RISE,MINC,MIND,MAXW,MAXS,K,TURN,TRIM,MAXN,MAXB,CONF,STURN,JOIN,SELF,STEP=(P.window,P.profile_spacing,P.thickness,P.capture,P.air_level,P.min_peak,P.valley_rise,P.min_gap_contrast,P.min_neighbor_dist,P.max_width,P.max_shift,P.turn_baseline,P.max_turn_deg,P.trim_steps,P.max_steps,P.max_bridge_steps,P.bridge_confirm_steps,P.max_step_turn_deg,P.join_steps,P.self_approach,P.step)
NV=int(round(2*W/DS))+1; NU=int(2*TH)+1; Z0=NV//2; REACH=int(round(CAP/DS)); MARG=W+TH+2.0
@J
def samp(a,x,y):
    h,w=a.shape
    y=min(max(y,0.),h-1.); x=min(max(x,0.),w-1.)
    i=min(int(y),h-2); j=min(int(x),w-2); fy=y-i; fx=x-j
    return (1-fy)*((1-fx)*a[i,j]+fx*a[i,j+1])+fy*((1-fx)*a[i+1,j]+fx*a[i+1,j+1])
@J
def tang(hxx,hyy,hxy,x,y):
    t=.5*np.arctan2(2*samp(hxy,x,y),samp(hxx,x,y)-samp(hyy,x,y)); return np.cos(t),np.sin(t)
@J
def side(o,rise):  # valley index, next-peak index or -1
    n=len(o); m=o[0]; v=0
    end=n
    for i in range(n):
        if o[i]<m: m=o[i]; v=i
        if o[i]>m+rise: end=i; break
    pk=-1
    if n-v>=2:
        M=o[v]; j=v
        for i in range(v,n):
            if o[i]>M: M=o[i]; j=i
            if o[i]<M-rise: break
        if o[j]>=o[v]+rise: pk=j
    return v,pk
@J
def edge(o,l):
    for i in range(len(o)):
        if o[i]<l:
            if i==0: return 0.
            a,b=o[i-1],o[i]; return (i-1+((a-l)/(a-b) if a!=b else 0.))*DS
    return len(o)*DS
@nb.njit(nogil=True,cache=True,fastmath=True,error_model='numpy')
def prof(sm,x,y,tx,ty): # always called at least MARG inside the image, so no clamping
    p=np.zeros(NV); nx,ny=-ty,tx
    for a in range(NU):
        u=a-TH; bx=x+u*tx-W*nx; by=y+u*ty-W*ny; ax=DS*nx; ay=DS*ny
        for k in range(NV):
            X=bx+k*ax; Y=by+k*ay; i=int(Y); j=int(X); fy=Y-i; fx=X-j
            t=sm[i,j]*(1-fx)+sm[i,j+1]*fx; q=sm[i+1,j]*(1-fx)+sm[i+1,j+1]*fx; p[k]+=t+(q-t)*fy
    return p/NU
@J
def band(sm,x,y,tx,ty):
    """code (0 ok,1 weak,2 wide,3 close,4 nogap), center, contrast"""
    p=prof(sm,x,y,tx,ty)
    b=Z0-REACH
    for k in range(Z0-REACH,Z0+REACH+1):
        if p[k]>p[b]: b=k
    pk=p[b]
    if pk<MINP or pk-AIR<=0: return 1,0.,0.
    span=pk-AIR; r=RISE*span; L=p[:b+1][::-1]; R=p[b:]
    lv,ln=side(L,r); rv,rn=side(R,r); gap=min(pk-L[lv],pk-R[rv])/span
    el=edge(L,.5*(pk+L[lv])); er=edge(R,.5*(pk+R[rv])); vb=-W+b*DS; c=vb+.5*(er-el); nd=np.inf
    if ln>=0: nd=min(nd,c-(vb-ln*DS))
    if rn>=0: nd=min(nd,(vb+rn*DS)-c)
    if el+er>MAXW: return 2,c,gap
    if nd<MIND: return 3,c,gap
    if gap<MINC: return 4,c,gap
    return 0,c,gap
@J
def ang(ax,ay,bx,by):
    c=(ax*bx+ay*by)/(np.sqrt(ax*ax+ay*ay)*np.sqrt(bx*bx+by*by)+1e-12); return np.degrees(np.arccos(min(max(c,-1.),1.)))
@J
def direction(sm,hxx,hyy,hxy,sx,sy,hx,hy,occ,prior,npr,out):
    """fills out[0..n) incl. start; returns n (kept, incl. start)"""
    h,w=sm.shape; out[0,0]=sx; out[0,1]=sy; n=1; nc=0  # coast points live at out[n:n+nc]
    px,py=sx,sy; roll=-1; since=0; joined=0; keepall=False
    for _ in range(MAXN):
        qx=px+STEP*hx; qy=py+STEP*hy
        if not(MARG<=qx<w-1-MARG and MARG<=qy<h-1-MARG): keepall=True; break
        tx,ty=tang(hxx,hyy,hxy,qx,qy)
        if tx*hx+ty*hy<0: tx,ty=-tx,-ty
        fail=0; c=0.
        if ang(tx,ty,hx,hy)>STURN: fail=5
        else:
            fail,c,_g=band(sm,qx,qy,tx,ty)
            if fail==0 and abs(c)>MAXS: fail=6
        if fail:
            if roll>=0: n=roll; roll=-1; nc=0; break
            if fail==2 or fail==3: break
            if nc>=MAXB: break
            out[n+nc,0]=qx; out[n+nc,1]=qy; nc+=1; px,py=qx,qy; continue
        nx=qx-c*ty; ny=qy+c*tx; m=n+nc
        if m+1>2*K:
            a=m-K; b=m-2*K
            if ang(nx-out[a,0],ny-out[a,1],out[a,0]-out[b,0],out[a,1]-out[b,1])>TURN: break
        hit=False; lim=(SELF*STEP)**2
        if m+1>11:
            for i in range(m+1-11):
                if (out[i,0]-nx)**2+(out[i,1]-ny)**2<lim: hit=True; break
        if not hit:
            for i in range(npr):
                if (prior[i,0]-nx)**2+(prior[i,1]-ny)**2<lim: hit=True; break
        if hit: break
        if nc: roll=n; since=0; n+=nc; nc=0
        elif roll>=0:
            since+=1
            if since>=CONF: roll=-1
        out[n,0]=nx; out[n,1]=ny; n+=1
        ux,uy=tang(hxx,hyy,hxy,nx,ny)
        if ux*tx+uy*ty<0: ux,uy=-ux,-uy
        hx,hy=ux,uy; px,py=nx,ny
        joined=joined+1 if occ[int(np.round(ny)),int(np.round(nx))] else 0
        if joined>=JOIN: keepall=True; break
    if roll>=0: n=roll
    return n if keepall else max(1,n-TRIM)
@J
def seeds(sm,hxx,hyy,hxy,g):
    h,w=sm.shape; S=[]; y=MARG
    while y<h-MARG:
        x=MARG
        while x<w-MARG:
            if samp(sm,x,y)>=MINP:
                tx,ty=tang(hxx,hyy,hxy,x,y); f,c,q=band(sm,x,y,tx,ty)
                if f==0 and abs(c)<=.5*g: S.append((x-c*ty,y+c*tx,q))
            x+=g
        y+=g
    o=np.zeros((len(S),3))
    for i in range(len(S)): o[i]=S[i]
    return o
@J
def region(sm,hxx,hyy,hxy,S,minlen,rad):
    h,w=sm.shape; occ=np.zeros((h,w),np.bool_); F=np.empty((MAXN+20,2)); Bk=np.empty((MAXN+20,2)); none=np.empty((0,2)); res=[]; r=int(np.ceil(rad))
    for s in range(len(S)):
        x,y=S[s,0],S[s,1]
        if occ[int(np.round(y)),int(np.round(x))] or not(MARG<=x<w-1-MARG and MARG<=y<h-1-MARG): continue
        tx,ty=tang(hxx,hyy,hxy,x,y); f,c,_=band(sm,x,y,tx,ty)
        if f or abs(c)>CAP: continue
        x,y=x-c*ty,y+c*tx; tx,ty=tang(hxx,hyy,hxy,x,y)
        nf=direction(sm,hxx,hyy,hxy,x,y,tx,ty,occ,none,0,F)
        pr=F[11:nf]; b=direction(sm,hxx,hyy,hxy,x,y,-tx,-ty,occ,pr,max(nf-11,0),Bk)
        p=np.empty((b-1+nf,2)); p[:b-1]=Bk[1:b][::-1]; p[b-1:]=F[:nf]; L=0.
        for i in range(len(p)-1): L+=np.sqrt((p[i+1,0]-p[i,0])**2+(p[i+1,1]-p[i,1])**2)
        if L<minlen: continue
        res.append(p)
        for i in range(len(p)):
            cx=int(np.round(p[i,0])); cy=int(np.round(p[i,1]))
            for dy in range(-r,r+1):
                for dx in range(-r,r+1):
                    if dx*dx+dy*dy<=rad*rad and 0<=cy+dy<h and 0<=cx+dx<w: occ[cy+dy,cx+dx]=True
    return res
def trace_region(img,grid=6.,minlen=40.,rad=4.):
    img=np.asarray(img,np.float32); g=ndimage.gaussian_filter; s=P.sigma_orient
    a=(g(img,P.sigma_image),g(img,s,order=(0,2)),g(img,s,order=(2,0)),g(img,s,order=(1,1)))
    S=seeds(*a,grid)
    if not len(S): return []
    S=S[np.argsort(S[:,2])[::-1]]
    return region(*a,S,minlen,rad)
