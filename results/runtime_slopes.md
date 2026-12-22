# Runtime scaling: log-log slopes

Generated from `results/runtime.csv` by `scripts/run_scaling.py`. Slope k means time ~ x^k (median of repeats; 1 = linear). Fixed-degree slopes use n >= the configured minimum.

| Experiment | Held fixed | Phase | x | Range of x | Slope | Points |
|---|---|---|---|---|---|---|
| fixed_degree | average degree 5 | n2v_epoch | |V| | 1000–30000 | 1.03 | 4 |
| fixed_degree | average degree 20 | n2v_epoch | |V| | 1000–30000 | 1.03 | 4 |
| fixed_degree | average degree 5 | n2v_skipgram | |V| | 1000–30000 | 1.03 | 4 |
| fixed_degree | average degree 20 | n2v_skipgram | |V| | 1000–30000 | 1.03 | 4 |
| fixed_degree | average degree 5 | n2v_walks | |V| | 1000–30000 | 1.11 | 4 |
| fixed_degree | average degree 20 | n2v_walks | |V| | 1000–30000 | 1.12 | 4 |
| fixed_degree | average degree 5 | sage_full_epoch | |V| | 1000–100000 | 1.07 | 5 |
| fixed_degree | average degree 20 | sage_full_epoch | |V| | 1000–100000 | 1.07 | 5 |
| fixed_degree | average degree 5 | sage_sampled_epoch | |V| | 1000–100000 | 1.37 | 5 |
| fixed_degree | average degree 20 | sage_sampled_epoch | |V| | 1000–100000 | 1.52 | 5 |
| fixed_n | n = 3000 | n2v_epoch | |E| | 2946–299829 | 0.01 | 7 |
| fixed_n | n = 3000 | n2v_skipgram | |E| | 2946–299829 | 0.01 | 7 |
| fixed_n | n = 3000 | n2v_walks | |E| | 2946–299829 | 0.09 | 7 |
| fixed_n | n = 3000 | sage_full_epoch | |E| | 2946–299829 | 0.94 | 7 |
| fixed_n | n = 3000 | sage_sampled_epoch | |E| | 2946–299829 | 0.45 | 7 |
| thesis_fixed_p | p = 0.1 | n2v_epoch | |V| | 100–3000 | 1.05 | 4 |
| thesis_fixed_p | p = 0.1 | n2v_skipgram | |V| | 100–3000 | 1.05 | 4 |
| thesis_fixed_p | p = 0.1 | n2v_walks | |V| | 100–3000 | 1.12 | 4 |
| thesis_fixed_p | p = 0.1 | sage_full_epoch | |V| | 100–3000 | 1.86 | 4 |
| thesis_fixed_p | p = 0.1 | sage_sampled_epoch | |V| | 100–3000 | 1.44 | 4 |
