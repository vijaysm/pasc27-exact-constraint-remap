| config | seeds | test gain vs FV2+P | vs FV2+P2 [95% CI] | seed sd | worst seed | OOD vs FV2+P2 | TC2 learned/FV2+P2 | RH4 learned/FV2+P2 | analytic wins |
|---|---|---|---|---|---|---|---|---|---|
| stage0_gnn_structured_L0 | 1 | 21.1% | 20.6% [20.0, 21.3] | n/a | 20.6% | 19.3% | 1.85 | 1.19 | TC2 0/1, RH4 0/1 |
| stage0_gnn_structured_L0_cart | 1 | 18.4% | 18.0% [17.4, 18.5] | n/a | 18.0% | 16.6% | 1.77 | 1.25 | TC2 0/1, RH4 0/1 |
| stage0_gnn_structured_L0_cart_P2 | 1 | 20.5% | 20.0% [19.4, 20.7] | n/a | 20.0% | 19.1% | 1.95 | 1.20 | TC2 0/1, RH4 0/1 |

Gains are 1 - error(learned)/error(reference) for the heat flux, paired per snapshot; CI by bootstrap over (seed, run) blocks.
