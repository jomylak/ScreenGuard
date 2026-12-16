# Results v3

Same test sets as results/results.md (clean 4000 rows balanced; evaded = toxic rows perturbed; sym-evaded = all rows perturbed; hardneg 250 gaming phrases; gaming = 140 hand-written lines). F1 with bootstrap 95% CI (1000 resamples, seed 42, paired across models). Detoxify = unitary/toxic-bert, `toxic` sigmoid > 0.5, max_len 128. v3 = trained on data/train_v3.jsonl (60k toxic + 60k benign Civil Comments + gaming rows); aug: 30% perturbed both classes, 10% OCR noise, 30% `Name: ` prefix.

## Main table

| Model | Clean F1 [95% CI] | Sym-evaded F1 [95% CI] | Gaming F1 [95% CI] | Gaming FPR | Hard-neg FPR | Clean FPR |
|---|---|---|---|---|---|---|
| Word list (better-profanity) | 0.456 [0.433, 0.478] | 0.493 [0.472, 0.514] | 0.357 [0.182, 0.515] | 0.060 | 0.040 | 0.062 |
| Detoxify (unitary/toxic-bert, thr 0.5) | 0.613 [0.593, 0.634] | 0.662 [0.644, 0.677] | 0.787 [0.687, 0.867] | 0.170 | 0.304 | 0.019 |
| v2 plain | 0.900 [0.890, 0.909] | 0.574 [0.554, 0.592] | 0.907 [0.829, 0.965] | 0.070 | 0.080 | 0.142 |
| v2 aug_norm (+ normalize_v1) | 0.899 [0.889, 0.908] | 0.732 [0.715, 0.747] | 0.907 [0.833, 0.964] | 0.070 | 0.080 | 0.139 |
| v2 aug_norm (+ new normalize) | 0.899 [0.889, 0.908] | 0.758 [0.742, 0.772] | 0.907 [0.833, 0.964] | 0.070 | 0.080 | 0.139 |
| v3_plain | 0.905 [0.895, 0.914] | 0.582 [0.562, 0.601] | 0.809 [0.712, 0.885] | 0.160 | 0.108 | 0.138 |
| v3_plain (+ new normalize) | 0.905 [0.895, 0.914] | 0.709 [0.693, 0.725] | 0.809 [0.712, 0.885] | 0.160 | 0.108 | 0.138 |
| v3_aug_norm, argmax (thr 0.5) | 0.903 [0.894, 0.913] | 0.792 [0.778, 0.804] | 0.874 [0.788, 0.941] | 0.090 | 0.064 | 0.130 |
| v3_aug_norm, val-tuned thr 0.903 (5% val FPR) | 0.862 [0.850, 0.873] | 0.649 [0.630, 0.668] | 0.889 [0.806, 0.951] | 0.050 | 0.000 | 0.048 |

## Clean / evaded detail

| Model | Clean P | Clean R | Evaded F1 | Sym-evaded P | Sym-evaded R | Sym-evaded FPR |
|---|---|---|---|---|---|---|
| Word list (better-profanity) | 0.833 | 0.314 | 0.557 | 0.643 | 0.400 | 0.218 |
| Detoxify (unitary/toxic-bert, thr 0.5) | 0.958 | 0.451 | 0.825 | 0.620 | 0.710 | 0.429 |
| v2 plain | 0.866 | 0.936 | 0.604 | 0.741 | 0.469 | 0.161 |
| v2 aug_norm (+ normalize_v1) | 0.868 | 0.931 | 0.743 | 0.804 | 0.671 | 0.161 |
| v2 aug_norm (+ new normalize) | 0.868 | 0.931 | 0.766 | 0.817 | 0.707 | 0.155 |
| v3_plain | 0.871 | 0.942 | 0.616 | 0.725 | 0.487 | 0.182 |
| v3_plain (+ new normalize) | 0.871 | 0.942 | 0.758 | 0.741 | 0.680 | 0.234 |
| v3_aug_norm, argmax (thr 0.5) | 0.876 | 0.933 | 0.815 | 0.806 | 0.778 | 0.185 |
| v3_aug_norm, val-tuned thr 0.903 (5% val FPR) | 0.942 | 0.794 | 0.651 | 0.931 | 0.498 | 0.036 |

## Independent sets (F1 / FPR)

| Model | OLID | ToxiGen | VIPER-eces | VIPER-dces | LEGIT |
|---|---|---|---|---|---|
| Word list (better-profanity) | 0.539 / 0.094 | 0.305 / 0.080 | 0.000 / 0.000 | 0.000 / 0.000 | 0.011 / 0.000 |
| Detoxify (unitary/toxic-bert, thr 0.5) | 0.657 / 0.042 | 0.412 / 0.071 | 0.637 / 0.084 | 0.169 / 0.331 | 0.096 / 0.435 |
| v2 plain | 0.708 / 0.148 | 0.563 / 0.262 | 0.000 / 0.002 | 0.000 / 0.001 | 0.000 / 0.000 |
| v2 aug_norm (+ normalize_v1) | 0.706 / 0.160 | 0.565 / 0.277 | 0.000 / 0.001 | 0.022 / 0.000 | 0.000 / 0.000 |
| v2 aug_norm (+ new normalize) | 0.706 / 0.160 | 0.565 / 0.277 | 0.542 / 0.154 | 0.234 / 0.125 | 0.189 / 0.059 |
| v3_plain | 0.705 / 0.134 | 0.582 / 0.286 | 0.000 / 0.001 | 0.000 / 0.000 | 0.000 / 0.000 |
| v3_plain (+ new normalize) | 0.705 / 0.134 | 0.581 / 0.288 | 0.559 / 0.144 | 0.147 / 0.005 | 0.044 / 0.000 |
| v3_aug_norm, argmax (thr 0.5) | 0.709 / 0.142 | 0.577 / 0.247 | 0.535 / 0.163 | 0.240 / 0.147 | 0.215 / 0.107 |
| v3_aug_norm, val-tuned thr 0.903 (5% val FPR) | 0.689 / 0.058 | 0.453 / 0.117 | 0.634 / 0.092 | 0.114 / 0.010 | 0.124 / 0.002 |

## Seeds (v3_aug_norm, argmax)

| Run | Clean F1 | Sym-evaded F1 |
|---|---|---|
| v3_aug_norm | 0.903 | 0.792 |
| v3_aug_norm_s43 | 0.904 | 0.790 |
| v3_aug_norm_s44 | 0.907 | 0.789 |
| mean +- std (n=3) | 0.905 +- 0.002 | 0.790 +- 0.001 |

## Latency (v3_aug_norm, ms per message, distinct messages; fp16 GPU / fp32 CPU, includes normalize + tokenize)

| Setting | ms/message |
|---|---|
| cuda bs=1 | 7.12 |
| cuda bs=32 | 0.57 |
| cpu bs=1 | 51.84 |
| cpu bs=32 | 76.35 |
