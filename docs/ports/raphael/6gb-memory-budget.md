# Raphael / 6 GB Android memory budget

Status: PLAN — no device measurements or model-fit claims.

Target: Xiaomi Mi 9T Pro (raphael), Snapdragon 855 / SM8150, Adreno 640, Android ARM64, 6 GB physical RAM.

Pinned Android 0.6 engine base: `a9e3f7a7b8357f000118165fce48bf8b7e7d6bed`.

## Admission gate before memory tuning

A model is not a candidate merely because its checkpoint is small enough. First confirm that the pinned engine contains a complete backend path for that model on Android/Vulkan: model loader, tensor admission, execution graph, kernels, shader compilation, and correctness tests.

Static inspection at the pin confirms LFM3 has an Android Vulkan path through the shared dense engine (`vulkan_m1/vk_dense.zig` → `vk_dense_chat.zig` → `vk_android_chat.zig`). This establishes backend presence, not Adreno 640 compatibility or a 6 GB fit.

## Budget accounting

Track these separately; never add unlike metrics without explaining the accounting boundary:

- Android process PSS / Java heap and app-owned allocations.
- Native allocations and allocator overhead.
- File-backed mappings and resident pages.
- Vulkan device-local heap usage and budget, when the driver exposes it.
- Android system memory pressure and MemAvailable.
- Peak transient memory during model open, tensor conversion, upload, prefill, decode, and voice capture/TTS.

Measure cold start and steady state separately. Include concurrent app/UI/service overhead and model download staging. Do not infer available memory from the marketed 6 GB alone.

## Candidate policy

- No model is declared to fit until a real Android load/prefill/decode run survives sustained operation with headroom.
- The dense Vulkan engine defaults to 8-bit weight quantization while loading and keeps model weights resident in Vulkan buffers; it reads embedding rows from the model files per token. This reduces resident weight size but still competes for the phone's unified RAM.
- The dense engine has an optional 4-bit mode (`TF_VK_DENSE_BITS=4`), but its own source records material output divergence for MiniCPM5-2B at 4 bits. Do not enable 4-bit as a memory workaround without model-specific LFM3 parity and quality evidence.
- Do not use the historical LFM3 checkpoint size or conversion ratio as a substitute for actual load and inference measurements.
- Avoid 15B/35B classes as initial 6 GB targets absent a demonstrated architecture-specific sparse/offload path and measured budget.
- Compare exact and fast/cache modes only after verifying their correctness and documenting quality trade-offs.

## Related work and limits

- [Engine PR #3](https://github.com/ThinkOffApp/TensorFold/pull/3) caps automatic expert cache on 8 GB phones (and changes live cache reload). Its tested reserve/cache values are not a validated 6 GB configuration.
- [App PR #1](https://github.com/ThinkOffApp/tensorfold-android/pull/1) adds an 8 GB Fast Mode default and a cache setting; it is closed. Reconcile its final state with current app source before reusing the design.
- [Engine PR #4](https://github.com/ThinkOffApp/TensorFold/pull/4) addresses Vulkan storage-buffer binding limits, not total system RAM. Its base is Android 0.4.2 and its Adreno 750 results cannot be transferred to Adreno 640.

## LFM3 dense-memory estimate (static, not measured)

Configuration reference: [official LFM3-1.7B config](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json) and [model card](https://huggingface.co/LiquidAI/LFM3-1.7B). Confirm the exact model revision/config hash before treating this estimate as reproducible.

The published LFM3-1.7B config reports hidden size 2048, intermediate size 7680, 24 layers (13 convolution, 11 attention), 16 attention heads, 4 KV heads, head dimension 128 and vocabulary 128,000. Applying the pinned dense engine's `checkMemory` formula to those dimensions gives an approximate Vulkan-buffer requirement of:

- 8-bit default: **1.82 GiB at 2K context**, **1.86 GiB at 4K context**.
- 4-bit experimental mode: **1.01 GiB at 2K**, **1.05 GiB at 4K**.

This estimate includes quantized weights, scale/bias arrays, attention state and the engine's 64 MiB allowance. It excludes Android process/PSS, tokenizer, allocator overhead, temporary CPU quantization scratch, mapped-file residency, driver/pipeline allocations and other apps. It is not a phone RAM-fit claim. Confirm the exact pinned config hash before treating these numbers as reproducible for a model revision.

The engine's current admission test accepts `need <= MemAvailable + 1 GiB`; it assumes Android can reclaim up to 1 GiB of cached apps. That is a heuristic, not a protected 1 GiB system reserve. Record real `MemAvailable`, PSS and Vulkan heap peaks before choosing a cache/context default.

Do not switch LFM3 to 4-bit just to force a fit: the engine source documents substantial 4-bit output divergence for MiniCPM5-2B, but no equivalent LFM3-specific quality result is present. LFM3 4-bit requires its own parity and quality validation.

## Required measurements

1. Device RAM and Android version from a user-authorized read-only diagnostic session.
2. Baseline app PSS and system MemAvailable before model load.
3. Peak PSS/native allocations during model load and prefill.
4. Vulkan heap and allocation usage where available.
5. Peak and steady decode memory, with context length and concurrency stated.
6. Voice-on vs voice-off incremental memory.
7. Repeated open/close and low-memory recovery behavior.

## Acceptance

- Record model revision, engine commit, app commit, Android build, driver, backend, mode, context, concurrency, and test prompts.
- Report PSS, native, Vulkan, and system memory as separate measurements.
- Fail closed on allocation failure; never silently claim GPU execution after CPU fallback unless the UI clearly reports it.
- The engine's `checkMemory` estimates dense weight and context-state requirements and compares them with `/proc/meminfo` `MemAvailable`, allowing a 1 GiB reclaim margin. This is an admission heuristic, not a measured Android PSS/Vulkan heap budget.
- No claim of 6 GB fit without on-device evidence.

No ADB or phone changes are authorized by this plan.
