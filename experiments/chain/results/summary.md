# Closest-work baselines on the frozen gate set

Spec: `experiments/chain/BASELINES.md`. Full and standard sets (protocol section 7).

| System | FA full | FA std | FD_neg full | FD_neg std | FD_all | OR full | OR std | D: FA/FD/OR |
|---|---|---|---|---|---|---|---|---|
| PROV-OPT | 6/50 | 5/43 | 0/26 | 0/16 | 5/72 | 4/67 | 3/53 | 0/5/4 |
| PROV-CONS | 0/50 | 0/43 | 23/26 | 15/16 | 28/72 | 7/44 | 4/38 | 0/5/4 |
| SRC-FC|llm_off | 0/50 | 0/43 | 0/26 | 0/16 | 5/72 | 4/67 | 3/53 | 0/5/4 |
| SRC-FC|presidio | 3/50 | 0/43 | 4/26 | 0/16 | 4/72 | 3/68 | 1/56 | 3/0/0 |
