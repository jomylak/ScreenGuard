# Real-Time On-Screen Toxicity Filter

A toxic-chat classifier built to catch what word-list filters miss: filter-evasion text (leetspeak, spaced letters, lookalike Unicode characters, zero-width spaces) and gaming context ("kill him" in a match isn't a threat). A screen layer reads on-screen text with OCR and masks flagged words live.

**Status:** in progress.

## Plan
- **Model:** DistilRoBERTa fine-tuned on public toxic-comment data plus synthetic evasion examples and gaming-slang hard negatives, compared against a word-list baseline.
- **Screen layer:** screen capture, frame-diff skipping, PaddleOCR, classifier, click-through overlay that blacks out flagged text.

Full spec: [PROJECT.md](PROJECT.md)

## Results
Coming soon. All numbers will come from `results.md`.

## Hardware
Single RTX 3080 Ti (12GB), fp16.

## Screen layer
`screen_filter.py`: mss capture (3-5 fps) -> skip frames with under 2% changed pixels -> PaddleOCR (mobile models) -> batched classifier -> black boxes in a click-through PyQt6 overlay. Prints p50/p95 latency per stage at exit.

```
python -m venv .venv-screen && .venv-screen/bin/pip install -r requirements-screen.txt   # Windows: .venv-screen\Scripts\pip
python screen_filter.py --selfcheck
python screen_filter.py --image shot.png --out masked.png --model checkpoints/aug_norm   # headless, any OS
python screen_filter.py --live --model C:\path\to\aug_norm                               # Windows overlay; Ctrl+C to quit
```
Copy `evade.py` next to `screen_filter.py` and the checkpoint folder to the Windows machine. Run only on your own screen or private test places.
Known limits: OCR on CPU is slow (see `screen_filter.py` timings, seconds per frame, not 4 fps), and the live overlay is untested on a real display.
