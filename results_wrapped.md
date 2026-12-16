# Wrapped-message test (`test_wrapped.py`)

Rendered chat frames (8 messages each, DejaVu Sans 20 px, wrap width 400 px, same line pitch inside and between messages), run through the real RapidOCR + `v3_aug_norm` classifier with full-frame OCR every frame. Same images for both modes. Only messages that actually wrapped (>= 2 lines) are counted. Messages are the hand-written lines in `gaming_test.json` (toxic, evaded via `evade.py`, benign).

"Fully masked" = every line of the message is covered by a mask. "Any" = at least one line is.

| Label | n wrapped msgs | per-line (old): any / fully | grouped (new): any / fully |
|---|---|---|---|
| toxic | 23 | 91.3% / 34.8% | 87.0% / **82.6%** |
| evaded | 30 | 80.0% / 26.7% | 76.7% / **70.0%** |
| benign (false blocks) | 37 | 13.5% / 0.0% | 8.1% / 8.1% |

Notes:
- Small samples (20-40 messages per label); quote as approximate.
- Grouping masks the whole message when it flags, so a false flag blocks every line of that message (3 of 37 benign messages), where per-line mode blocked single lines.
- One toxic message that was half-masked per line is not masked at all when grouped (the joined text was judged benign).
- Continuations are detected by a missing "Name:" prefix plus vertical adjacency; flush-left wraps only. Indented or numbered continuations are not handled.
- Rendered images, not live capture.
