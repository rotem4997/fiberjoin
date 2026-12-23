"""windcon chains over the whole 45-47 trace: which of the 54 pieces does each chain tie together?"""
import sys; sys.argv=['x','0139','default']
from score2 import *
from itertools import combinations
L=np.load('cuts/L.npy'); Fo={int(k):v for k,v in json.load(open('folders.json')).items()}; PS={int(k):v for k,v in json.load(open('cuts/piece_sheets.json')).items()}
AP={tuple(sorted(Fo[int(t)] for t in v['name'].split('_')[1:4:2])) for v in json.load(open('cuts/allpairs.json'))['collections'].values()}
FJ={tuple(sorted(Fo[t] for t in x)) for x in json.load(open('cuts/joins2.json'))}; TEST=set()
for s in('6x2','4x1.5','3x1.5','3x1','2x1','2x0.6'):
    for t in json.load(open(f'cuts/u_{s}.json')):
        if t[s].get('extension')=='followed': TEST.add(tuple(sorted((Fo[t['a']],Fo[t['b']]))))
touch={}
for k in NEED:
    if not have(k): continue
    r=row(k); q=(r['td']<=TAU)&(r['td']<=r['dn'][r['tg']]); lb=np.zeros(len(r['V']),int); lb[r['tg'][q]]=L[r['ti'][q].astype(int),r['tj'][q].astype(int)]
    for a in np.unique(lb[lb>0]):
        for t in runs(lb==a,r['p']): touch.setdefault(int(CH[off[k]+t]),set()).add(Fo[int(a)])
W=Counter(p for c in touch.values() for p in combinations(sorted(c),2)); same=lambda p:PS[p[0]][0]==PS[p[1]][0]
print('chains on pieces',len(touch),'tying 2+',sum(len(c)>1 for c in touch.values()),'| votes same/different sheet',sum(v for p,v in W.items() if same(p)),sum(v for p,v in W.items() if not same(p)))
print('neighbours',len(AP),'same',sum(map(same,AP)),'fiberjoin could test',len(TEST),'same',sum(map(same,TEST)))
for th in(1,2,3):
    w={p for p in W if W[p]>=th}
    for nm,U in(('all 91',AP),('tested',TEST)): print(f'>={th} chains',nm,'windcon joins',len(w&U),'different sheets',sum(not same(p) for p in w&U),'| fiberjoin',len(FJ&U),'different',sum(not same(p) for p in FJ&U),'| both',len(FJ&w&U),'only fj',len((FJ&U)-w),'only wc',len((w&U)-FJ),'same-sheet missed by both',sum(same(p) for p in U-w-FJ))
    print('   any two pieces',len(w),'different',sum(not same(p) for p in w))
print('different-sheet ties',{p:(W[p],PS[p[0]],PS[p[1]]) for p in W if not same(p)}); print('fiberjoin joins -> windcon chains',{p:W.get(p,0) for p in sorted(FJ)}); print('2-12',W.get((2,12),0),'8-12',W.get((8,12),0))
json.dump(dict(windcon=[[*p,v,same(p),p in AP,p in FJ] for p,v in W.items()],fiberjoin=sorted(FJ),neighbours=sorted(AP)),open('pieces54.json','w'))
