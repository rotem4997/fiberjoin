"""Do AndreasHad's independent sheets agree with the official traces where windcon 'errs' (and where it is 'right')?"""
import sys; f=sys.argv[1]; sys.argv=['x','0139','default']
import score2 as s; from score2 import *
Z=np.load('cuts/official_sheets.npz'); med={k:np.nanmedian(Z[k]) for k in Z.files}; lab=dict(np.load('cuts/official-labels.npz'))
O={(o['set'],o['id']):o for o in json.load(open(f)) if o['v'][0]=='join' and o['v'][1] is False}; res=Counter(); 
def sh(n,p):
    if n not in Z.files: return None
    _,i,j,_=ndist(n,p); v=Z[n][np.minimum(i//4,Z[n].shape[0]-1),np.minimum(j//4,Z[n].shape[1]-1)]; v=v[np.isfinite(v)]; return float(np.median(v)) if len(v) else None
seen=set()
for c in cases('0139'):
    k=(c['set'],c['id'])
    if k not in O: continue
    s.LOG=[]; r=solve(c,lab[c['source']] if 'a' in c else None); L=s.LOG; s.LOG=None
    X=M[c['source']]; per=info[c['source']]['per']; sw=c['side'] in('left','right'); i0,j0=(int(c['centre']/per),int(c['edge']/per)) if sw else (int(c['edge']/per),int(c['centre']/per)); P=X[max(i0-3,0):i0+4,max(j0-3,0):j0+4]; P=P[np.isfinite(P).all(-1)]
    a=sh(c['source'],P); w=[l for l in L if l[1] not in(c['source'],'-') and l[1] not in r['same']]; b=[sh(l[1],np.array([l[2:5]])) for l in w]; b=[x for x in b if x is not None]
    res['external: same sheet (official trace doubtful)' if a is not None and b and np.median(b)==a else 'external: different sheet (windcon wrong)' if a is not None and b else 'no answer']+=1
    print(k,c['source'],c['side'],c['gap_mm'],r['cross'],'sheet source',a,'landing',b[:3])
print(dict(res))
