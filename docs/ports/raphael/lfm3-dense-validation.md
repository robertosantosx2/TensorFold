# Raphael / LFM3-1.7B first-model validation

Status: PLAN — no device measurements have been collected.

## Why LFM3 first

The Android 0.6 application declares LFM3-1.7B as an engine-ready dense model. Its source checkpoint is approximately 3.5 GB BF16 and the Android engine loads weights in 8-bit form. This is a more realistic first candidate for a 6 GB handset than the 15B/35B MoE models.

This is a candidate, not a guarantee of fit or performance.

## Validation layers

1. Manifest integrity: pinned repository revision, file list, sizes, and SHA-256.
2. Download lifecycle: resume, interruption, retry, disk-space refusal, cleanup.
3. Native load: ABI, JNI symbols, Vulkan initialization, allocation failure handling.
4. Numerical correctness: compare deterministic prompts/tensors with the engine's CPU reference.
5. Runtime: cold start, first token, prefill/decode, context limits, sustained thermal behavior.
6. App integration: model selection, persistence, cancellation, unload, process recreation.
7. Connect API: model listing and a simple chat completion using the selected model.

## Acceptance criteria

- Every downloaded artifact passes its manifest SHA-256 check.
- No corrupted or partial model is marked ready.
- GPU self-check passes before user-visible inference.
- Deterministic reference comparisons pass documented tolerances.
- Memory and thermal evidence is captured on the target device before claiming support.
- The model remains optional and does not break existing Qwen4 installations.

## Exclusions

- No device modifications or flashing.
- No claim that Qwen4-35B-A3B is usable within 6 GB.
- No voice/API feature is considered validated solely by successful model loading.

Pinned engine base: a9e3f7a7b8357f000118165fce48bf8b7e7d6bed (Android 0.6).
