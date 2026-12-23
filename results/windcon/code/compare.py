import json,sys,numpy as np; from collections import Counter,defaultdict; from cases import cases
sys.path[:0]=['/tmp/w/code']; from rule import pick; from fiberjoin.core import combine,WEIGHTS
def fj(c):
    """fiberjoin's answer at a place: None = cannot measure, else (match, right)"""
    if 'fj' in c: # recomputed with the shipped rule: the both_* flags stored in the 2 mm files of PHerc0172 and 1667 are from an earlier fit
        t=c['t']; ok=np.array(t['right']); p=combine(np.array(t['strength']),np.array(t['from_extension_um']))[:-1]; i=p.argmax(); s=p[ok].sum() if ok[i] else p[i]; return bool(s>=.8),bool(ok[i])
    if 'raw' in c:
        x=pick(c['raw'])
        if not x: return None
        z,d,ok=map(np.array,(x['z'],x['d'],x['ok'])); p=combine(z,d,WEIGHTS)[:-1]; i=p.argmax(); s=p[ok].sum() if ok[i] else p[i]; return bool(s>=.8),bool(ok[i])
    q=c['q']
    if q.get('extension')!='followed' or c['source'] not in q['order']: return None
    return q['verdict']=='match',q['order'][0]==c['source'] or c['source'] in q['same_place']
def load(files):
    R={}
    for sc,f in files:
        W={(o['set'],o['id']):o for o in json.load(open(f))}
        for c in cases(sc):
            o=W.get((c['set'],c['id']))
            if o and o['r'] is not None: R[sc,c['set'],c['id']]=(c,fj(c),o)
    return R
def table(R,keys,title):
    X=[R[k] for k in keys]; n=len(X); f=[(x[1] or (False,False)) for x in X]; w=[x[2]['v'] for x in X]
    import os
    if os.environ.get("MINC"): w=[(v if sum(x[2]["r"]["cross"].values())>=int(os.environ["MINC"]) else (None,None)) for v,x in zip(w,X)]
    F=[a for a,_ in f]; J=[v[0]=='join' for v in w]; Fr=[a and b for a,b in f]; Wr=[v[0]=='join' and v[1] for v in w]
    Fc=sum(a and b and x!=y for a,b,x,y in zip(F,J,Fr,map(bool,Wr))); er=sum(a or b for a,b in zip(Fr,map(bool,Wr)))
    print(f'[right: either {er}, disagreements {Fc}] ',end='')
    print(f"{title:34s} n {n:4d} fj-measurable {sum(x[1] is not None for x in X):4d} | fiberjoin join {sum(F):3d} wrong {sum(F)-sum(Fr):2d} | windcon join {sum(J):3d} wrong {sum(J)-sum(map(bool,Wr)):2d} mixed {sum(v[0]=='mixed' for v in w):2d} | both {sum(a and b for a,b in zip(F,J)):3d} only-fj {sum(a and not b for a,b in zip(F,J)):3d} only-wc {sum(b and not a for a,b in zip(F,J)):3d} either {sum(a or b for a,b in zip(F,J)):3d}")
if __name__=='__main__':
    R=load([a.split('=') for a in sys.argv[1:]]); K=sorted(R)
    for name,sets in(('hidden 2 mm',('hidden2',)),('hidden 5 mm',('hidden5',)),('real tears, held out',('tear_held',)),('real tears, development',('tear_dev',))):
        ks=[k for k in K if k[1] in sets]
        if not ks: continue
        table(R,ks,name)
        for sc in sorted({k[0] for k in ks}): table(R,[k for k in ks if k[0]==sc],'   '+sc)
        for d,s in(('across z',('below','above')),('along the winding',('left','right'))): table(R,[k for k in ks if R[k][0]['side'] in s],'   '+d)
    for s in('cut_6x2','cut_4x1.5','cut_3x1.5','cut_3x1','cut_2x1','cut_2x0.6'):
        ks=[k for k in K if k[1]==s]; 
        if ks: table(R,ks,s+' (one side)')
