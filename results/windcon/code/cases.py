"""All test places, in one format. Windows: `along` mm along the edge, 5 mm beyond each side of the gap (like fiberjoin's largest strip depth)."""
import json,sys,glob
FJ='/home/user/fiberjoin/results/'; M='/tmp/w/'
def cases(sc):
    C=[]
    for g in(2,5):
        for i,t in enumerate(json.load(open(f'{FJ}fresh_PHerc{sc}_{g}mm.json'))['trials']):
            C.append(dict(set=f'hidden{g}',id=i,**{k:t[k] for k in('source','side','edge','centre','gap_mm')},along=24.,t=t,fj=dict(match=t.get('both_sure',False),right=bool(t.get('both_right',False)),ok=dict(zip(t['names'],t['right'])))))
    for n,s in(('h','tear_held'),('d','tear_dev')):
        try: R=json.load(open(f'{M}code/{n}{sc.lstrip('0')}.json'))
        except FileNotFoundError: continue
        for i,t in enumerate(R): C.append(dict(set=s,id=i,**{k:t[k] for k in('source','side','edge','centre','gap_mm')},along=48. if (t.get('w48') or t.get('w48d5')) else 24.,raw=t))
    if sc=='0139':
        for s in('6x2','4x1.5','3x1.5','3x1','2x1','2x0.6'):
            for i,t in enumerate(json.load(open(f'{M}cuts/q_{s}.json'))):
                C.append(dict(set='cut_'+s,id=i,**{k:t[k] for k in('source','side','edge','centre','gap_mm','a','b')},along=float(s.split('x')[0]),q=t[s]))
        for s in('6x2','4x1.5','3x1.5','3x1','2x1','2x0.6'):
            for i,t in enumerate(json.load(open(f'{M}cuts/u_{s}.json'))):
                C.append(dict(set='piece_'+s,id=i,**{k:t[k] for k in('source','side','edge','centre','gap_mm','a','b')},along=float(s.split('x')[0]),q=t[s]))
    return C
