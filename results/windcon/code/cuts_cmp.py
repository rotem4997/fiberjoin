"""Distinct onesheet cuts on six official wraps. fiberjoin joins only if both sides say so at one width (its published rule)."""
import json,numpy as np; from collections import defaultdict,Counter; from compare import *
R=load([('0139','wc_0139_default_cut_6.json'),('0139','wc_0139_default_cut_3.json')])
for name,sets in(('strips 3-6 mm',('cut_6x2','cut_4x1.5','cut_3x1.5','cut_3x1')),('all sizes',None)):
    G=defaultdict(list)
    for (sc,s,i),(c,f,o) in R.items():
        if sets and s not in sets: continue
        G[c['source'],min(c['a'],c['b']),max(c['a'],c['b'])].append((s,c,f,o))
    for need in(1,2):
        T=Counter()
        for k,v in G.items():
            fa=defaultdict(set); wrongf=defaultdict(set)
            for s,c,f,o in v:
                ax=c['side'] in('left','right')
                if f and f[0]: (fa if f[1] else wrongf)[s,ax,round(c['centre']/60)].add(c['a'])
            F='right' if any(len(x)==2 for x in fa.values()) else 'wrong' if any(len(x)==2 for x in wrongf.values()) else None
            ok=max((sum(n for w,n in o['r']['cross'].items() if w in o['r']['same']) for *_,o in v),default=0); bad=max((sum(n for w,n in o['r']['cross'].items() if w not in o['r']['same']) for *_,o in v),default=0)
            t=ok+bad; Wc=None if t<need else 'right' if ok/t>=.8 else 'wrong' if bad/t>=.8 else 'mixed'
            T['cuts']+=1; T['fj '+str(F)]+=1; T['wc '+str(Wc)]+=1; T['both right']+=F==Wc=='right'; T['only fj right']+=F=='right' and Wc!='right'; T['only wc right']+=Wc=='right' and F!='right'
        print(name,'min chains',need,dict(T))
