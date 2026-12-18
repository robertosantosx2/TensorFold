# Raphael / LFM3 dense-model validation plan

Status: BACKEND PRESENT / DEVICE VALIDATION BLOCKED — the pinned engine has an Android Vulkan dense path for LFM3; Adreno 640 compatibility and on-device correctness are unverified.

Target: Xiaomi Mi 9T Pro (raphael), Snapdragon 855 / SM8150, Adreno 640, Android ARM64, 6 GB RAM.

Pinned Android 0.6 engine base: `a9e3f7a7b8357f000118165fce48bf8b7e7d6bed`.

## Static audit result

At the pinned commit, LFM3 has both model-family host code and an Android Vulkan dense path:
- `zig/src/families/lfm3/config.zig` and `weights.zig`: family configuration and tensor admission.
- `vulkan_m1/vk_dense.zig`: shared dense Vulkan engine; `archOf` explicitly accepts `Lfm3ForCausalLM`, and `parseConfig` handles conv, full-attention and sliding-attention blocks.
- `vulkan_m1/vk_dense_chat.zig`: tokenizer, prompt fitting, engine lifecycle and dense chat wrapper.
- `vulkan_m1/vk_android_chat.zig`: Android dispatch selects the dense engine for LFM3 checkpoints.
- `vulkan_m1/build_android_lib.sh`: builds the Android shared library entrypoint that includes the dispatch.

The remaining blocker is not backend absence. It is the unverified Adreno 640 driver, Vulkan feature/limit compatibility, shader correctness and memory fit. This is a static code audit, not a runtime test.

## Related Android work (separate from LFM3)

- [Engine PR #4](https://github.com/ThinkOffApp/TensorFold/pull/4) changes Qwen4 Vulkan expert-cache/LM-head bindings for storage-buffer limits. It targets the Android 0.4.2 engine line and is not an LFM3 backend.
- [Engine PR #3](https://github.com/ThinkOffApp/TensorFold/pull/3) changes Qwen4 cache budgeting for 8 GB phones. It does not supply LFM3 execution support or prove a 6 GB fit.
- [App PR #8](https://github.com/ThinkOffApp/tensorfold-android/pull/8) covers Connect tool-call round trips; avoid duplicating that work while it remains open.

## LFM3 dense-memory estimate (static, not measured)

Configuration reference: [official LFM3-1.7B config](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json) and [model card](https://huggingface.co/LiquidAI/LFM3-1.7B). Confirm the exact model revision/config hash before treating this estimate as reproducible.

The published LFM3-1.7B config reports hidden size 2048, intermediate size 7680, 24 layers (13 convolution, 11 attention), 16 attention heads, 4 KV heads, head dimension 128 and vocabulary 128,000. Applying the pinned dense engine's `checkMemory` formula to those dimensions gives an approximate Vulkan-buffer requirement of:

- 8-bit default: **1.82 GiB at 2K context**, **1.86 GiB at 4K context**.
- 4-bit experimental mode: **1.01 GiB at 2K**, **1.05 GiB at 4K**.

This estimate includes quantized weights, scale/bias arrays, attention state and the engine's 64 MiB allowance. It excludes Android process/PSS, tokenizer, allocator overhead, temporary CPU quantization scratch, mapped-file residency, driver/pipeline allocations and other apps. It is not a phone RAM-fit claim. Confirm the exact pinned config hash before treating these numbers as reproducible for a model revision.

The engine's current admission test accepts `need <= MemAvailable + 1 GiB`; it assumes Android can reclaim up to 1 GiB of cached apps. That is a heuristic, not a protected 1 GiB system reserve. Record real `MemAvailable`, PSS and Vulkan heap peaks before choosing a cache/context default.

Do not switch LFM3 to 4-bit just to force a fit: the engine source documents substantial 4-bit output divergence for MiniCPM5-2B, but no equivalent LFM3-specific quality result is present. LFM3 4-bit requires its own parity and quality validation.

## Validation sequence on the existing dense backend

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
