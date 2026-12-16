# Real-Time On-Screen Toxicity Filter

## Goal
A toxic-chat classifier that beats a word-list filter on **filter-evasion text** (leetspeak, spaced letters, homoglyphs) and on **gaming context** ("kill him", "shoot mid" are not threats), plus a screen layer that reads on-screen text with OCR and masks flagged words in real time.

Resume target: measured F1 on clean vs evaded text (model vs word list), latency per message, and a working live demo.

## Hardware
Local PC with an RTX 3080 Ti (12GB VRAM). Use fp16. Keep resource use modest (see Limits).

## Phase 1: Model (tonight / Saturday)
1. **Data**
   - Civil Comments or Jigsaw toxic comments from Hugging Face. Take a balanced subset of about 40k rows (toxic vs non-toxic, label threshold 0.5).
   - Optional: a gaming chat set such as CONDA (Dota 2 in-game chat) if it loads cleanly.
   - Add about 500 to 1,000 hand-written or templated **hard negatives**: normal gaming phrases ("kill him", "gg ez", "shoot mid", "add me in game") labeled non-toxic.
   - Split train / val / test (80/10/10) with a fixed seed.
2. **Evasion generator** (`evade.py`)
   - Perturbations: leetspeak (a→4, e→3, i→1, o→0, s→$), spaced letters ("i d i o t"), repeated characters, inserted symbols, Unicode homoglyphs (Cyrillic а, о, е), zero-width spaces.
   - Build an **evaded test set** by applying 1 to 2 random perturbations to every toxic test example (non-toxic examples stay as they are).
   - Add a training mode that perturbs about 30% of toxic training examples, plus some benign examples with weird spacing as hard negatives.
3. **Baselines**
   - Word-list filter: the `better-profanity` package.
   - Plain fine-tune: distilroberta-base trained on clean data only.
4. **Main model**
   - distilroberta-base, max_len 128, fp16, 2 epochs, batch 32, trained on clean plus augmented data.
   - Add a text normalization step (Unicode NFKC, strip zero-width characters) before tokenizing, and report results with and without it.
5. **Evaluation** (`results/results.md`)
   - One table: precision, recall and F1 for word list, plain model and augmented model, on the clean test set, the evaded test set and the hard-negatives set (false positive rate).
   - Latency: ms per message at batch size 1 and 32, on GPU and on CPU.

## Phase 2: Screen layer (Sunday)
1. Capture the screen 3 to 5 times a second with `mss`.
2. Skip frames that barely changed (OpenCV `absdiff`, under about 2% of pixels changed).
3. Read text with pretrained PaddleOCR. Feed each text line through the classifier, batched.
4. Draw black boxes over flagged lines with a transparent, click-through, always-on-top overlay window (PyQt6).
5. Add OCR-style noise (0/O, 1/l, rn/m) to the evasion generator so the classifier handles OCR mistakes.
6. Log end-to-end latency per frame (capture, OCR, classify, draw) and report p50 / p95.
7. Test only on my own screen and my own private Roblox places, never in public games.

## Optional, if time allows
- Export the model to ONNX and compare latency against PyTorch.
- FastAPI `/classify` endpoint plus a Locust load test (p50 / p95 / requests per second).
- Second head for personal info (fake Discord tags, Snap handles, phone numbers split across words).

## Out of scope
- No real Roblox chat data (not public, and scraping breaks Roblox's rules).
- No grooming detector.
- Never quote numbers that weren't measured. `results/results.md` is the only source for resume numbers.

## Limits (don't crash the PC)
- Training uses roughly 3 to 5 GB of VRAM at batch 32 with fp16. Lower the batch to 16 if VRAM runs out.
- Keep dataloader workers at 4 or fewer, and load the subset only, not the full dataset.
- Run long jobs in `tmux` so an SSH drop doesn't kill them.
- Save checkpoints to disk each epoch.

## Deliverables
- `train.py`, `evade.py`, `eval.py`, `screen_filter.py`
- `results/results.md` with the tables above
- README with setup, results and a short demo GIF of the overlay
