# Real-Time On-Screen Toxicity Filter

A toxic-chat classifier built to catch what word-list filters miss: filter-evasion text (leetspeak, spaced letters, lookalike Unicode characters, zero-width spaces) and gaming context ("kill him" in a match isn't a threat). A screen layer reads on-screen text with OCR and masks flagged lines live.

**Status:** classifier trained and evaluated; screen layer built and benchmarked on a synthetic chat feed. **Not yet tested:** real screen capture (`mss`), the click-through overlay on a real display, and Windows. No real Roblox chat is used anywhere (see [PROJECT.md](PROJECT.md)).

## Demo
![demo](media/demo_side_by_side.gif)

Left: the raw feed (what players see). Right: the same messages after OCR + classifier, with flagged lines blacked out. Synthetic chat only, recorded from `demo_chat.py` on a GPU that was otherwise idle.

[`demo.mp4`](media/demo.mp4) is the full-speed 40 s recording (30 fps); the GIF above is a 16 s, 10 fps excerpt of it. In this recording the mask appeared a median 290 ms after a line showed up (p95 1.7 s, n = 34 masked lines), and one line took 13.9 s. 34 of 61 lines were blocked. Some toxic lines stay unmasked (for example, obfuscated threats such as "i know wher3 y0u live"), and that is visible in the video.

## Results
Every number below is copied from a results file. Full tables with confidence intervals are in [`results_v3.md`](results/results_v3.md); screen layer in [`results_screen.md`](results/results_screen.md); wrapped messages in [`results_wrapped.md`](results/results_wrapped.md).

**Classifier** (DistilRoBERTa, fp16; 4,000-row balanced Civil Comments test set; F1 with 95% bootstrap CI)

| Model | Clean F1 | Symmetric-evaded F1 | Gaming F1 (140 hand-written lines) | Clean false-positive rate |
|---|---|---|---|---|
| Word list (`better-profanity`) | 0.456 [0.433, 0.478] | 0.493 [0.472, 0.514] | 0.357 | 0.062 |
| Detoxify (toxic-bert, thr 0.5) | 0.613 [0.593, 0.634] | 0.662 [0.644, 0.677] | 0.787 | 0.019 |
| v3 plain fine-tune | 0.905 [0.895, 0.914] | 0.582 [0.562, 0.601] | 0.809 | 0.138 |
| **v3 augmented + normalize** | 0.903 [0.894, 0.913] | **0.792** [0.778, 0.804] | 0.874 | 0.130 |

"Symmetric-evaded" perturbs both toxic and benign rows (leetspeak, spaced letters, homoglyphs, zero-width, repeats, symbols), so odd characters are not a label cue. The evasion generator is my own (`evade.py`), so this is a synthetic test.

**Screen layer** (synthetic scrolling chat, 160 messages per speed at 0.5 / 1 / 2 / 4 msg/s, GPU OCR; 28-43 lines per label)

| Measure | Result |
|---|---|
| Toxic / evaded lines blocked | 92-95% / 82-85% |
| Benign / gaming-slang false blocks | 0% / 17-19% |
| Detection to mask, p50 / p95 | 0.3 s / 0.7-2.0 s |
| Per-frame latency, p50 / p95 | about 115 ms / about 297 ms |
| Mask aligned with its line | 99-100% |

**Wrapped messages** (`test_wrapped.py`, rendered frames, n = 23 toxic / 30 evaded / 37 benign wrapped messages): grouping continuation lines raised fully masked toxic messages from 34.8% to 82.6% and evaded from 26.7% to 70.0%; see `results/results_wrapped.md` for the cost.

### What the numbers do not show
- **Higher false positives than a word list or Detoxify on ordinary text:** 13% of benign Civil Comments rows are flagged (word list 6.2%, Detoxify 1.9%). The model trades precision for recall.
- **Gaming slang:** 17-19% of benign gaming lines are blocked in the screen benchmark, and the model is not better than the word list on gaming false positives (7-9% vs 6% on the hand-written set).
- **Third-party obfuscation (Jigsaw+VIPER, 100% of characters corrupted):** F1 is 0.54 on the accent-style set (eces) but only 0.24 and 0.22 on the other two (dces, LEGIT). The eces gain comes from the accent-folding normalization, not the training: a plain fine-tune with the same normalization scores 0.56 there.
- **OLID tweets and ToxiGen:** F1 0.71 and 0.58 with false-positive rates of 14% and 25%; the model is only marginally better than the plain fine-tune there.
- **Shortcut found and fixed:** perturbing only toxic training rows made the first augmented model flag 78% of benign obfuscated text; perturbing both classes brought it to 16%. The old models are kept in `results/results.md` for comparison.
- The screen benchmark is synthetic, grabs the window's own pixels (not `mss`), and does not draw the overlay.

## Method
- **Data:** about 121k balanced Civil Comments rows (toxicity >= 0.5), plus templated gaming hard negatives and gaming-flavored threats. Val/test sets, the held-out hard negatives and `gaming_test.json` are never trained on.
- **Augmentation:** 30% of rows in both classes perturbed, 10% with OCR-style noise, 30% with a chat "Name:" prefix.
- **Normalization:** NFKC, strip zero-width characters, accent folding, Cyrillic/Greek lookalikes mapped to Latin.
- **Model:** DistilRoBERTa, max length 128, fp16, 2 epochs, batch 32, one RTX 3080 Ti.
- **Detection-size tuning:** OCR detection input capped at 1280 px: 32% faster than 1920 px at the same character accuracy on 12 px text (960 px lost about 10% accuracy).

## Hardware
Single RTX 3080 Ti (12 GB), fp16.

## Reproduce
```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python data.py && python data_v3.py                    # builds data/ (gitignored)
python train.py --name v3_plain --train-file train_v3
python train.py --name v3_aug_norm --train-file train_v3 --augment --normalize
python eval_v3.py                                      # writes results/results_v3.md
```
Checkpoints and data are not committed.

## Screen layer
`screen_filter.py`: mss capture (3-5 fps) -> skip frames with under 2% changed pixels -> RapidOCR (PP-OCRv5 mobile; torch on GPU, else onnxruntime CPU) -> chat prefix stripped and wrapped lines grouped -> batched classifier -> black boxes in a click-through PyQt6 overlay. Prints p50/p95 latency per stage at exit.

```
python -m venv .venv-screen && .venv-screen/bin/pip install -r requirements-screen.txt   # Windows: .venv-screen\Scripts\pip
python screen_filter.py --selfcheck
python screen_filter.py --image shot.png --out masked.png --model checkpoints/aug_norm   # headless, any OS
python screen_filter.py --live --model C:\path\to\aug_norm                               # Windows overlay; Ctrl+C to quit
./run_demo.sh                                                                            # two-pane demo window (needs a display)
```
Copy `evade.py` next to `screen_filter.py` and the checkpoint folder to the Windows machine. Run only on your own screen or private test places.
Known limits: OCR needs the GPU for 4 fps (about 110 ms/frame on an RTX 3080 Ti; CPU fallback about 600 ms), the strip-first OCR assumes chat grows at the bottom and scrolls up, wraps are detected only for flush-left continuation lines, and the live overlay is untested on a real display.
