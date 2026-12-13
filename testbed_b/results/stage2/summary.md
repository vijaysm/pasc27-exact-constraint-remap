| config | seeds | test gain vs FV2+P | vs FV2+P2 [95% CI] | seed sd | worst seed | OOD vs FV2+P2 | TC2 learned/FV2+P2 | RH4 learned/FV2+P2 | analytic wins |
|---|---|---|---|---|---|---|---|---|---|
| s2_gnn_structured_L0_holdgeo | 3 | 22.7% | 22.3% [21.9, 22.7] | 0.3 | 22.0% | 20.6% | 1.36 | 0.70 | TC2 0/3, RH4 3/3 |
| s2_gnn_structured_L0_holdnone | 3 | 22.7% | 22.2% [21.8, 22.6] | 0.2 | 22.1% | 21.0% | 1.32 | 0.70 | TC2 0/3, RH4 3/3 |
| s2_gnn_structured_L0_holdrh | 3 | 22.3% | 21.9% [21.5, 22.3] | 0.1 | 21.8% | 20.4% | 1.42 | 0.77 | TC2 0/3, RH4 3/3 |
| s2_gnn_unstructured_L0_holdgeo | 3 | 22.2% | 22.6% [22.0, 23.2] | 0.2 | 22.4% | 22.0% | 4.24 | 1.25 | TC2 0/3, RH4 0/3 |
| s2_gnn_unstructured_L0_holdnone | 3 | 21.8% | 22.2% [21.6, 22.8] | 0.0 | 22.2% | 21.6% | 4.01 | 1.10 | TC2 0/3, RH4 0/3 |
| s2_gnn_unstructured_L0_holdrh | 3 | 22.1% | 22.5% [21.9, 23.1] | 0.2 | 22.3% | 21.8% | 4.29 | 1.28 | TC2 0/3, RH4 0/3 |

Gains are 1 - error(learned)/error(reference) for the heat flux, paired per snapshot; CI by bootstrap over (seed, run) blocks.
