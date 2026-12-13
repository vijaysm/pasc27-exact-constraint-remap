import json, numpy as np
import os; NEW = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
new=[json.load(open(f"{NEW}/results_his_L3_s{s}.json")) for s in range(5)]
old3=json.load(open(f"{OLD}/results_his_L3.json"))
L2=[json.load(open(f"{OLD}/results_his_L2_s{s}.json")) for s in range(5)]
L1=json.load(open(f"{OLD}/results_his_L1.json"))
print('old L3 maps', [k for k in old3['fields']['Y22'] ][:12])
# classical and D1 reproducibility
mx=0
for s in range(5):
    for f,F in new[s]['fields'].items():
        for k,v in F.items():
            if k in old3['fields'][f] and isinstance(v,dict):
                for m in v:
                    if m in old3['fields'][f][k]:
                        a,b=v[m],old3['fields'][f][k][m]
                        if abs(b)>0: mx=max(mx,abs(a-b)/abs(b))
print('max rel diff vs cloud L3 on shared entries', mx)
for f in new[0]['fields']:
    F=new[0]['fields'][f]
    def sv(key, runs, lvl=None): return np.array([r['fields'][f][f"{key} s{s}"]['l2'] for s,r in enumerate(runs)])
    A,B,C=sv('2A',new),sv('2B',new),sv('2C+CAAS',new)
    A2,B2,C2=sv('2A',L2),sv('2B',L2),sv('2C+CAAS',L2)
    fv1=F['FV1']['l2']; fv1_2=L2[0]['fields'][f]['FV1']['l2']
    ordB=np.log2(B2/B); ordA=np.log2(A2/A); ordC=np.log2(C2/C)
    d1=np.array([F[f'D1 learned limiter s{s}']['l2'] for s in range(5)])
    d1inf=[F[f'D1 learned limiter s{s}']['linf'] for s in range(5)]
    print(f"{f:7s} FV1 {fv1:.3e} FV2+P2 {F['FV2+P2']['l2']:.3e} ext {F['FV2u+CAAS extended']['l2']:.3e} | 2B {B.mean():.3e} [{B.min():.3e},{B.max():.3e}] 2A {A.mean():.3e} 2C {C.mean():.3e} | 2B/FV1 mean {B.mean()/fv1:.3f} range [{(B/fv1).min():.3f},{(B/fv1).max():.3f}] 2A/FV1 [{(A/fv1).min():.3f},{(A/fv1).max():.3f}] 2C/FV1 [{(C/fv1).min():.3f},{(C/fv1).max():.3f}] | order L2-L3 2A [{ordA.min():.3f},{ordA.max():.3f}] 2B [{ordB.min():.3f},{ordB.max():.3f}] 2C [{ordC.min():.3f},{ordC.max():.3f}] FV1 {np.log2(fv1_2/fv1):.3f}| P2/2B {B.mean()/F['FV2+P2']['l2']:.0f}")
    print(f"        linf D1 {['%.3g'%x for x in d1inf]} strict {F['FV2u+CAAS strict']['linf']:.3g} ext {F['FV2u+CAAS extended']['linf']:.3g} FV2+P2 {F['FV2+P2']['linf']:.3g}  l2 D1 {d1.mean():.3e} strict {F['FV2u+CAAS strict']['l2']:.3e}")
cons=max(r['fields'][f][f"{k} s{s}"]['cons'] for s,r in enumerate(new) for f in r['fields'] for k in ('2A','2B','2C+CAAS'))
ext={k:max(r['fields'][f][f"{k} s{s}"]['extrema'] for s,r in enumerate(new) for f in r['fields']) for k in ('2A','2B','2C+CAAS')}
print('cons max learned D2', cons, 'extrema', ext, 'recall', [r['d2_diag'][str(s)]['recall'] for s,r in enumerate(new)], 'c_feasible all', all(all(v.values()) for r in new for v in r['c_feasible'].values()))
print('keys in metric', list(new[0]['fields']['Y22']['2A s0'].keys()))
