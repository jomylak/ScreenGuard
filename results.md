# Results

Test set: 4000 Civil Comments rows (balanced). Evaded set: same rows, 1-2 random perturbations on every toxic row. Sym-evaded set: 1-2 perturbations on EVERY row (both classes), so perturbation is not a label cue. Hard-negative set: 250 gaming phrases (templates never seen in training), all non-toxic.

| Model | Clean P | Clean R | Clean F1 | Evaded P | Evaded R | Evaded F1 | Sym-evaded F1 | Sym-evaded FPR | Hard-neg FPR |
|---|---|---|---|---|---|---|---|---|---|
| Word list (better-profanity) | 0.833 | 0.314 | 0.456 | 0.867 | 0.411 | 0.557 | 0.493 | 0.218 | 0.040 |
| Plain model | 0.866 | 0.936 | 0.900 | 0.774 | 0.495 | 0.604 | 0.574 | 0.161 | 0.080 |
| Plain model + normalize | 0.866 | 0.936 | 0.900 | 0.805 | 0.597 | 0.685 | 0.653 | 0.171 | 0.080 |
| Augmented model, toxic-only perturbation (v1) | 0.882 | 0.911 | 0.896 | 0.883 | 0.924 | 0.903 | 0.672 | 0.782 | 0.080 |
| Augmented model | 0.868 | 0.924 | 0.895 | 0.817 | 0.626 | 0.709 | 0.671 | 0.203 | 0.072 |
| Augmented model + normalize | 0.868 | 0.924 | 0.895 | 0.826 | 0.666 | 0.738 | 0.724 | 0.160 | 0.072 |
| Augmented (trained w/ normalize) + normalize | 0.868 | 0.931 | 0.899 | 0.827 | 0.674 | 0.743 | 0.732 | 0.161 | 0.080 |
| Aug (v1, toxic-only) trained w/ normalize + normalize | 0.879 | 0.915 | 0.897 | 0.878 | 0.909 | 0.893 | 0.702 | 0.656 | 0.080 |

## Independent sets (no retraining; F1, plus false-positive rate on non-toxic rows)

Gaming = 140 hand-written lines (100 benign, 40 toxic). OLID = tweets. ToxiGen = implicit hate (toxicity_human >= 3). Jigsaw+VIPER/LEGIT = Jigsaw comments perturbed by third-party generators (100% corrupted).

| Model | gaming (hand-written) F1 / FPR | OLID tweets F1 / FPR | ToxiGen F1 / FPR | Jigsaw+VIPER (eces) F1 / FPR | Jigsaw+VIPER (dces) F1 / FPR | Jigsaw+LEGIT F1 / FPR |
|---|---|---|---|---|---|---|
| Word list (better-profanity) | 0.357 / 0.060 | 0.539 / 0.094 | 0.305 / 0.080 | 0.000 / 0.000 | 0.000 / 0.000 | 0.011 / 0.000 |
| Plain model | 0.907 / 0.070 | 0.708 / 0.148 | 0.563 / 0.262 | 0.000 / 0.002 | 0.000 / 0.001 | 0.000 / 0.000 |
| Plain model + normalize | 0.907 / 0.070 | 0.708 / 0.148 | 0.563 / 0.262 | 0.000 / 0.002 | 0.000 / 0.001 | 0.000 / 0.000 |
| Augmented model, toxic-only perturbation (v1) | 0.881 / 0.070 | 0.714 / 0.124 | 0.540 / 0.214 | 0.168 / 0.898 | 0.192 / 0.211 | 0.164 / 0.997 |
| Augmented model | 0.907 / 0.070 | 0.710 / 0.152 | 0.563 / 0.277 | 0.000 / 0.001 | 0.000 / 0.001 | 0.000 / 0.000 |
| Augmented model + normalize | 0.907 / 0.070 | 0.710 / 0.152 | 0.563 / 0.277 | 0.000 / 0.001 | 0.011 / 0.001 | 0.000 / 0.000 |
| Augmented (trained w/ normalize) + normalize | 0.907 / 0.070 | 0.706 / 0.160 | 0.565 / 0.277 | 0.000 / 0.001 | 0.022 / 0.000 | 0.000 / 0.000 |
| Aug (v1, toxic-only) trained w/ normalize + normalize | 0.907 / 0.070 | 0.709 / 0.124 | 0.545 / 0.206 | 0.165 / 0.995 | 0.165 / 0.992 | 0.164 / 0.999 |

## Latency (ms per message, `aug_norm` model, fp16 on GPU / fp32 on CPU)

| Setting | ms/message |
|---|---|
| cuda bs=1 | 6.85 |
| cuda bs=32 | 0.59 |
| cpu bs=1 | 55.85 |
| cpu bs=32 | 63.39 |
| wordlist bs=1 cpu | 50.57 |
