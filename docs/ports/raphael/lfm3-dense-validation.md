# Raphael / LFM3 dense-model validation plan

Status: BLOCKED — no Android Vulkan execution path established at the pinned engine revision.

Target: Xiaomi Mi 9T Pro (raphael), Snapdragon 855 / SM8150, Adreno 640, Android ARM64, 6 GB RAM.

Pinned Android 0.6 engine base: `a9e3f7a7b8357f000118165fce48bf8b7e7d6bed`.

## Static audit result

At the pinned commit, LFM3 includes:
- `zig/src/families/lfm3/config.zig`: model configuration and admission metadata.
- `zig/src/families/lfm3/weights.zig`: host-side safetensors tensor admission.

The expected LFM3 Vulkan backend/model/forward modules are absent from this snapshot. No LFM3 Vulkan execution path has been confirmed. This is a static code observation, not a runtime test.

Consequently, do not start a dense GPU parity or performance campaign against Adreno 640 until one of these prerequisites is met:
1. Another model with a complete Vulkan path in the Android 0.6 pin is selected; or
2. LFM3 Vulkan backend implementation is explicitly scoped, implemented, and independently tested.

## Related Android work (separate from LFM3)

- [Engine PR #4](https://github.com/ThinkOffApp/TensorFold/pull/4) changes Qwen4 Vulkan expert-cache/LM-head bindings for storage-buffer limits. It targets the Android 0.4.2 engine line and is not an LFM3 backend.
- [Engine PR #3](https://github.com/ThinkOffApp/TensorFold/pull/3) changes Qwen4 cache budgeting for 8 GB phones. It does not supply LFM3 execution support or prove a 6 GB fit.
- [App PR #8](https://github.com/ThinkOffApp/tensorfold-android/pull/8) covers Connect tool-call round trips; avoid duplicating that work while it remains open.

## Validation sequence after backend admission

1. Pin exact model revision and validate manifest/tensor names, shapes, dtypes, and hashes.
2. Validate download, resume, integrity, and cleanup behavior independently of inference.
3. Load weights on CPU and verify tensor mapping and quantization metadata.
4. Establish deterministic CPU reference outputs for embeddings, projections, attention/conv blocks, normalization, and logits.
5. Validate Vulkan kernels against CPU references on a supported test GPU.
6. Run Android shader compilation and feature/limit admission checks.
7. Run end-to-end prefill/decode parity, repeated-run determinism, and failure injection.
8. Only after correctness, measure latency, thermal behavior, PSS, Vulkan heap, and sustained stability on Adreno 640.

## Correctness requirements

- Compare intermediate tensors as well as final logits/tokens.
- State absolute/relative tolerances and accumulation behavior.
- Include adversarial dimensions, non-finite inputs, bounds, alignment, and repeated execution.
- A failed GPU self-check must prevent model readiness and answer presentation.
- CPU fallback must be explicit in diagnostics and UI.

## Performance reporting

Record cold/warm model open, first-token latency, prefill tokens/s, decode tokens/s, context length, concurrency, PSS, native memory, Vulkan allocations, temperature/thermal state, and battery/power observations when available.

No speed or fit claims before real-device measurements.

No ADB, installation, flashing, bootloader, firmware, kernel, partition, or phone-system operations are authorized.
