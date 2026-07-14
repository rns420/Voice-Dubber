---
name: htdemucs apply_model segment length crash
description: Passing an arbitrary `segment` value (e.g. 8s) to demucs apply_model() with htdemucs models crashes every run with a reshape RuntimeError, silently forcing a lower-quality separation fallback.
---

htdemucs's transformer branch reshapes each processed chunk against a fixed
internal `training_length` derived from the model's own default segment
(7.8s at 44.1kHz = 343980 samples). If `apply_model(..., segment=N)` is
called with any `N` other than the model's native default, the padded chunk
size no longer matches `training_length` and `htdemucs.forward()`'s
`xt.view(B, S, -1, training_length)` throws
`RuntimeError: shape '[1, 4, -1, training_length]' is invalid for input of size ...`
on literally every call — this is deterministic, not intermittent.

**Why this matters:** code that wraps `apply_model` in a try/except and
falls back to a lower-quality separation method (e.g. FFmpeg phase
cancellation) on failure will *always* silently take the fallback path and
never surface an error, making the bug easy to miss — it looks like "demucs
just doesn't work here" rather than a one-line bug.

**How to apply:** when bounding demucs memory/chunk size via `segment=`,
pass the model's own native default (7.8 for htdemucs) rather than an
arbitrary round number like 8. If you need a different chunk size, verify
first with a throwaway tensor of a few different lengths that `apply_model`
doesn't raise before wiring it into a pipeline with a silent fallback.
