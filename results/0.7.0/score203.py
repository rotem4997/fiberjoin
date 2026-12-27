"""score203.py DIR: the rule of PLAN.md, applied once to the finished answers of both versions."""
import json,sys,os
W=('join','likely'); D=sys.argv[1]; C=('1667','0139','0009B','0172'); R={}
for s in('T','O'):
    for v in('0.6.0','new'):
        X=[]
        for c in C:
            P=json.load(open(f'{D}/{s}_{c}.json')); L=[json.loads(l) for l in open(f'{D}/{s}_{c}.{v}.out')]
            assert {p['id'] for p in P}=={x['id'] for x in L},(s,c,v,'not finished'); X+=[(c,x) for x in L]
        for c in C+('all',):
            Y=[x for t,x in X if c in(t,'all')]; far=[x for x in Y if x['kind']=='wrong' and x['sep']>=47]; hit=lambda q:(sum(x['answer'] in W for x in q),len(q))
            R[s,v,c]=dict(right=hit([x for x in Y if x['kind']=='right']),listed=hit([x for x in far if not x['hidden']]),hidden=hit([x for x in far if x['hidden']]),closer=hit([x for x in Y if x['kind']=='wrong' and x['sep']<47]),errors=sum(x['answer']=='error' for x in Y)); print(s,v,c,R[s,v,c])
        for c,x in X:
            if x['kind']=='wrong' and x['answer'] in W: print('   wrong',s,v,c,x['id'],'hidden' if x['hidden'] else 'listed',x['sep'],x['gap'],x['answer'],x['row'].get('off_the_trace_from_before_um'))
g=lambda s,v,k,c='all':R[s,v,c][k][0]; bad=lambda s,v,c='all':g(s,v,'listed',c)+g(s,v,'hidden',c); nT,nO=R['T','new','all']['hidden'][1],R['O','new','all']['hidden'][1]
rt=lambda v:g('T',v,'right')+g('O',v,'right')
checks={'T1 0.6.0 makes at least 6 wrong links (else the test cannot tell)':bad('T','0.6.0')>=6,
 'T2 wrong at most half of 0.6.0':2*bad('T','new')<=bad('T','0.6.0'),'T3 listed at most 1':g('T','new','listed')<=1,'T4 hidden at most 5%':g('T','new','hidden')<=.05*nT,
 'O1 wrong links, listed and hidden together, at most 1 or at most those of 0.6.0':bad('O','new')<=max(1,bad('O','0.6.0')),
 'S in no scroll more than one wrong link above 0.6.0 (T and O together)':all(bad('T','new',c)+bad('O','new',c)<=bad('T','0.6.0',c)+bad('O','0.6.0',c)+1 for c in C),
 'R1 right links in T and O together at least 90% of 0.6.0':rt('new')>=.9*rt('0.6.0'),'R2 and at least 80% in each':all(g(s,'new','right')>=.8*g(s,'0.6.0','right') for s in 'TO')}
print('the stricter line of the test before, hidden at most 3% in T:',g('T','new','hidden')<=.03*nT)
for k,v in checks.items(): print('MET   ' if v else 'FAILED',k)
print('RULE MET' if all(checks.values()) else 'RULE NOT MET')
