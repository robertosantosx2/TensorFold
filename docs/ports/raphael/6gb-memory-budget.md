# Raphael / 6 GB Android memory budget

Status: PLAN — no device measurements or model-fit claims.

Target: Xiaomi Mi 9T Pro (raphael), Snapdragon 855 / SM8150, Adreno 640, Android ARM64, 6 GB physical RAM.

Pinned Android 0.6 engine base: `a9e3f7a7b8357f000118165fce48bf8b7e7d6bed`.

## Admission gate before memory tuning

A model is not a candidate merely because its checkpoint is small enough. First confirm that the pinned engine contains a complete backend path for that model on Android/Vulkan: model loader, tensor admission, execution graph, kernels, shader compilation, and correctness tests.

Static inspection at the pin found LFM3 configuration and host-side weight admission, but not the family Vulkan backend/model/forward modules. LFM3 therefore remains a potential future backend-port target, not a currently demonstrated runnable Vulkan model.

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
- Do not use the historical LFM3 checkpoint size or conversion ratio as a substitute for Vulkan execution availability.
- Avoid 15B/35B classes as initial 6 GB targets absent a demonstrated architecture-specific sparse/offload path and measured budget.
- Compare exact and fast/cache modes only after verifying their correctness and documenting quality trade-offs.

## Related work and limits

- [Engine PR #3](https://github.com/ThinkOffApp/TensorFold/pull/3) caps automatic expert cache on 8 GB phones (and changes live cache reload). Its tested reserve/cache values are not a validated 6 GB configuration.
- [App PR #1](https://github.com/ThinkOffApp/tensorfold-android/pull/1) adds an 8 GB Fast Mode default and a cache setting; it is closed. Reconcile its final state with current app source before reusing the design.
- [Engine PR #4](https://github.com/ThinkOffApp/TensorFold/pull/4) addresses Vulkan storage-buffer binding limits, not total system RAM. Its base is Android 0.4.2 and its Adreno 750 results cannot be transferred to Adreno 640.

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
- No claim of 6 GB fit without on-device evidence.

No ADB or phone changes are authorized by this plan.
