import json, math, glob, collections, sys
files = sorted(glob.glob('results_conv_s*.json'))
per = collections.defaultdict(lambda: collections.defaultdict(list))  # (field,method)->seed->L
extmax = collections.defaultdict(float); consmax = 0.0
for f in files:
    s = f.split('_s')[-1].split('.')[0]
    for x in json.load(open(f)):
        per[(x['field'], x['method'])][s].append((x['nt'], x['L2'], x['Linf']))
        extmax[x['method']] = max(extmax[x['method']], x['ext'])
        consmax = max(consmax, abs(x['cons']))
out = {'seeds': [f.split('_s')[-1].split('.')[0] for f in files], 'rows': [], 'extmax': extmax, 'consmax': consmax}
for (fld, m), d in sorted(per.items()):
    Ls, Os = [], []
    for s, v in d.items():
        v.sort(); L = [e[1] for e in v]
        Ls.append(L); Os.append([math.log(L[i]/L[i+1])/math.log(2) for i in range(len(L)-1)])
    n = len(Ls)
    mean = lambda a: sum(a)/len(a)
    Lm = [mean([L[i] for L in Ls]) for i in range(3)]
    Om = [mean([o[i] for o in Os]) for i in range(2)]
    Omin = [min(o[i] for o in Os) for i in range(2)]; Omax = [max(o[i] for o in Os) for i in range(2)]
    out['rows'].append(dict(field=fld, method=m, nseeds=n, L2mean=Lm, ordmean=Om, ordmin=Omin, ordmax=Omax,
                            L2fine_min=min(L[2] for L in Ls), L2fine_max=max(L[2] for L in Ls)))
    print(f"{fld:7s} {m:20s} n={n} L2 {Lm[0]:.3e} {Lm[1]:.3e} {Lm[2]:.3e}  ord {Om[0]:.2f}[{Omin[0]:.2f},{Omax[0]:.2f}] {Om[1]:.2f}[{Omin[1]:.2f},{Omax[1]:.2f}]")
print('ext max per method', {k: f'{v:.2e}' for k, v in extmax.items()}, 'cons max', f'{consmax:.1e}')
json.dump(out, open('summary_conv.json', 'w'), indent=1)
