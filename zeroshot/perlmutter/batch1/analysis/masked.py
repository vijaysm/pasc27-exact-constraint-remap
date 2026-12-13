import json, numpy as np
import os; NEW = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
SM=["Y22","hills","TC2_h","RH4_h","vortex"]
for L,d in [(2,OLD),(3,NEW)]:
    m=json.load(open(f"{d}/results_masked_globe_L{L}.json")); a=json.load(open(f"{d}/results_masked_agg_globe_L{L}.json"))
    F=m["fields"]; A=a["fields"]
    print(f"== L{L} n_tgt {m['n_tgt']} isolated {m['n_isolated_dropped']} ocean {m['ocean_area_fraction']:.4f} coastal src {m['n_coastal_src']} min_f {m['min_f']:.2e} proj {m['projections']}")
    print("  agg", {t:{k:v for k,v in s.items() if k!='gram_P2'} for t,s in a['agg'].items()})
    r=lambda k,f,key='l2':F[f][k][key]
    print("  coast/all FV1,FV2:", {f:(round(r('FV1',f,'l2_coast')/r('FV1',f),3), round(r('FV2',f,'l2_coast')/r('FV2',f),3)) for f in SM})
    print("  global FV1/FV2:", {f: round(r('FV1',f,'global_rel')/max(r('FV2',f,'global_rel'),1e-300),1) for f in SM})
    print("  P2 masked all /FV2:", {f: f"{r('FV2+P2 (masked)',f)/r('FV2',f):.3g}" for f in SM}, "Y22", r('FV2+P2 (masked)','Y22'), r('FV2','Y22'))
    print("  P2 unmasked rhs l2:", {f: f"{r('FV2+P2 (unmasked rhs)',f):.2g}" for f in F})
    th='FV2+P2 (masked, f>=0.5)'
    print("  P2 thr /FV2 all:", {f: round(r(th,f)/r('FV2',f),3) for f in F}); print("  P2 thr /FV2 coast:", {f: round(r(th,f,'l2_coast')/r('FV2',f,'l2_coast'),3) for f in F})
    print("  tau 0.1/0.9 vs 0.5 max rel change:", max(abs(r(f'FV2+P2 (masked, f>={t})',f)/r(th,f)-1) for t in ('0.1','0.9') for f in F))
    print("  P thr /FV2:", {f: round(r('FV2+P (masked, f>=0.5)',f)/r('FV2',f),1) for f in SM})
    print("  P (masked) present?", [k for k in F['Y22'] if k.startswith('FV2+P ')])
    for t in a['agg']:
        k=f'FV2+P2 agg{t}'
        if k in A['Y22']: print(f"  merged P2 tau{t} /FV2:", {f: round(A[f][k]['l2']/r('FV2',f),3) for f in F})
    print("  CAAS ext/FV2:", {f: round(r('FV2u+CAAS extended',f)/r('FV2',f),3) for f in SM})
    best=lambda f: min(r(k,f) for k in ('FV2','FV2u+CAAS extended',th))
    d1=[(f,s,r(f'D1 learned limiter s{s}',f)/best(f)) for f in SM for s in range(5)]
    print("  D1 beats best classical:", [(f,s,round(x,3)) for f,s,x in d1 if x<1], "of", len(d1), " D1 mean Y22", np.mean([r(f'D1 learned limiter s{s}','Y22') for s in range(5)]), "ext Y22", r('FV2u+CAAS extended','Y22'))
    print("  overshoot cap thr:", F['cap'][th].get('over'), F['cap'][th].get('under'), " merged:", A['cap'].get('FV2+P2 agg1.0',{}).get('over_under'), " FV2 over", F['cap']['FV2'].get('over'))
