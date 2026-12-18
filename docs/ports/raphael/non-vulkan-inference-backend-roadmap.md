# Raphael non-Vulkan inference backend roadmap

**Status: design / evidence-backed plan. No non-Vulkan LFM3 inference backend is implemented by this document.**

## Why this work is required

The Xiaomi Mi 9T Pro (raphael, Snapdragon 855 / Adreno 640) exposes Vulkan 1.1.87 and reports `storageBuffer16BitAccess=false`. The Android TensorFold engine requires Vulkan 1.2 and that feature for its current GPU path. The app must therefore keep its Vulkan preflight fail-closed; relaxing the gate would turn a known capability mismatch into an unsafe or crashing startup.

The device-side reports in [ThinkOffApp/tensorfold-android#10](https://github.com/ThinkOffApp/tensorfold-android/issues/10) and [#11](https://github.com/ThinkOffApp/tensorfold-android/issues/11) established:
- ARM64 NEON and dot-product HWCAP are present; the bounded NEON vector-add primitive passed.
- Qualcomm OpenCL 2.0 and the Adreno device enumerate after correcting the probe's `CL_DEVICE_TYPE_ALL` mask.
- Five NNAPI devices are exposed, including Qualcomm DSP, GPU and HTA targets.
- A tiny NNAPI ADD graph initially failed because the diagnostic used UINT32's enum value for an INT32 fused-activation operand; the app-fork PR #45 corrects this and adds stage-level diagnostics.
- None of those inventory or primitive results is yet evidence of TensorFold model inference.

## Current TensorFold architecture

The Android app's pinned build calls `vulkan_m1/build_android_lib.sh`, which builds `vulkan_m1/vk_android_chat.zig` and its dense-model path. LFM3 and MiniCPM5 dense checkpoints are routed through `vulkan_m1/vk_dense.zig`; that path loads SPIR-V pipelines and dispatches normalization, projections, attention, convolution, SwiGLU, residual and output-head work through the `tf_vk_l0_*` Vulkan bridge.

The dense engine already performs CPU-side checkpoint reads and Q4/Q8 row quantization (`quantRows` / `runJobs`), but its forward pass is Vulkan-dispatched. The separate `zig/src/families/lfm3/backend.zig` is a Metal backend and `lfm3/cuda_backend.zig` is CUDA-specific. There is no LFM3 CPU inference backend or OpenCL inference backend in the Android build at this pin.

Relevant source:
- [Android build script](https://github.com/robertosantosx2/TensorFold/blob/android-0.6/vulkan_m1/build_android_lib.sh)
- [Android chat entry and backend dispatch](https://github.com/robertosantosx2/TensorFold/blob/android-0.6/vulkan_m1/vk_android_chat.zig)
- [Dense Vulkan model loader and forward path](https://github.com/robertosantosx2/TensorFold/blob/android-0.6/vulkan_m1/vk_dense.zig)
- [LFM3 Metal backend](https://github.com/robertosantosx2/TensorFold/blob/android-0.6/zig/src/families/lfm3/backend.zig)
- [LFM3 CUDA backend](https://github.com/robertosantosx2/TensorFold/blob/android-0.6/zig/src/families/lfm3/cuda_backend.zig)

## Parallel backend tracks

### A. CPU ARM64 — correctness and guaranteed fallback

Build a CPU dense backend for the same LFM3 checkpoint family. Reuse the existing safetensors parser, model configuration, packed Q4/Q8 weight representation and CPU quantization where practical. Implement and qualify the forward operators in isolation before integrating the model loop:

1. Q4/Q8 group dequantization and row dot-product / matrix-vector kernels.
2. Embedding lookup, RMSNorm, residual and SwiGLU.
3. LFM3 convolution state update and convolution projection.
4. Q/K/V/gate projections, RoPE, full/sliding attention and output projection.
5. Final norm, LM head, greedy selection and incremental KV/conv state.
6. Memory admission, cancellation, multi-turn reset and Android JNI integration.

Use NEON first; use dot-product instructions only where the data layout and arithmetic preserve the CPU reference within a defined tolerance. Do not equate feature detection with operator correctness or performance.

### B. OpenCL Adreno — GPU acceleration candidate

First require the Android probe to create an Adreno context and queue, compile an OpenCL C 1.2 kernel, transfer buffers, execute a 257-element vector-add and pass CPU parity. This is the app-fork [PR #46](https://github.com/robertosantosx2/tensorfold-android/pull/46).

After that primitive passes on Raphael, port operators in dependency order and compare every output against the CPU reference:
1. Q4/Q8 GEMV and batched GEMV.
2. RMSNorm, residual and SwiGLU.
3. LFM3 convolution and state update.
4. RoPE preparation, full/sliding attention and attention merge.
5. End-to-end layer, then prompt prefill and token decode.

The Vulkan GLSL/SPIR-V shaders are not directly assumed to be executable by this OpenCL runtime. The reported extensions do not establish an IL/SPIR-V import path. Implement native OpenCL kernels unless a runtime capability is explicitly demonstrated.

### C. NNAPI — per-device operator delegate candidate

Correct and run the small ADD graph independently on every device. Then test the operations actually needed by LFM3, per device, including compile and execution. Record whether each result came from `qti-dsp`, `qti-gpu`, `qti-hta`, `qti-default`, or the reference device.

Do not label NNAPI as an LLM backend unless the required operation set, tensor shapes, precision, memory behavior and graph partitioning are demonstrated. NNAPI is a delegate candidate, not the primary architectural assumption.

## Acceptance gates

A backend is not considered functional until all gates pass:

| Gate | Required evidence |
|---|---|
| 1. Runtime | Device/driver and context/device creation succeed without modifying system settings. |
| 2. Primitive | A minimal operation executes and matches a CPU reference. |
| 3. Operator set | Every LFM3 forward operator passes representative shapes, tails and edge cases. |
| 4. Layer parity | One complete LFM3 layer matches the reference within documented tolerances. |
| 5. Model parity | LFM3-1.7B prefill and incremental decode produce valid, repeatable outputs. |
| 6. Resource safety | Peak native/PSS/GPU memory stays within the 6 GB device budget; cancellation and OOM paths are safe. |
| 7. Sustained run | Thermal and throughput are measured over a sustained workload, not inferred from idle temperatures. |
| 8. App integration | Model download, load, chat, stop/reset, offline voice and Connect continue to work. |

## Priority and integration policy

- Keep the Vulkan 1.2 / 16-bit-storage preflight fail-closed.
- Develop CPU and OpenCL independently; CPU is the correctness fallback, OpenCL is the Adreno acceleration candidate.
- Use NNAPI only after per-device operation execution is proven.
- Keep the app's engine pin exact and integrate a backend only after operator parity and device-side validation.
- Never substitute llama.cpp for TensorFold's production inference engine. Any external runtime experiment remains separately labeled and cannot satisfy TensorFold acceptance.

## Immediate next checkpoint

1. Merge app-fork PR #45 after all CI checks pass, then build and install a fresh diagnostic APK.
2. Merge app-fork PR #46 after all CI checks pass, then build one integrated APK from the updated app `main`.
3. Re-run NNAPI graph execution and OpenCL kernel execution on Raphael.
4. Start CPU/OpenCL operator implementation from the measured device results; do not begin full Transformer integration on an unqualified runtime.
