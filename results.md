# Results

Test set: 4000 Civil Comments rows (balanced). Evaded set: same rows, 1-2 random perturbations on every toxic row. Hard-negative set: 250 gaming phrases (templates never seen in training), all non-toxic.

| Model | Clean P | Clean R | Clean F1 | Evaded P | Evaded R | Evaded F1 | Hard-neg FPR |
|---|---|---|---|---|---|---|---|
| Word list (better-profanity) | 0.833 | 0.314 | 0.456 | 0.867 | 0.411 | 0.557 | 0.048 |
| Plain model | 0.872 | 0.927 | 0.899 | 0.739 | 0.386 | 0.507 | 0.120 |
| Plain model + normalize | 0.872 | 0.927 | 0.899 | 0.785 | 0.498 | 0.610 | 0.120 |
| Augmented model | 0.889 | 0.902 | 0.895 | 0.891 | 0.926 | 0.909 | 0.100 |
| Augmented model + normalize | 0.889 | 0.902 | 0.895 | 0.887 | 0.888 | 0.888 | 0.100 |
| Augmented (trained w/ normalize) + normalize | 0.888 | 0.907 | 0.898 | 0.889 | 0.913 | 0.901 | 0.092 |

## Latency (ms per message, `aug_norm` model, fp16 on GPU / fp32 on CPU)

| Setting | ms/message |
|---|---|
| cuda bs=1 | 5.76 |
| cuda bs=32 | 0.50 |
| cpu bs=1 | 28.10 |
| cpu bs=32 | 69.25 |
| wordlist bs=1 cpu | 3.93 |
