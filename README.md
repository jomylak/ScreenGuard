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
