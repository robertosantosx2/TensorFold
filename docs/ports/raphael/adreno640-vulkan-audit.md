# Raphael / Adreno 640 Vulkan compatibility audit

Status: PLAN — no device measurements have been collected.

Target:
- Xiaomi Mi 9T Pro (raphael)
- Qualcomm Snapdragon 855 / SM8150
- Adreno 640
- Android, ARM64

Pinned Android 0.6 engine base: `a9e3f7a7b8357f000118165fce48bf8b7e7d6bed`.

## Confirmed static finding

Correction from the follow-up source audit: the pinned engine **does include an LFM3 Vulkan execution path**, but it is shared with the small dense model engine rather than implemented under `zig/src/families/lfm3/*`:

- `vulkan_m1/vk_dense.zig` identifies both `LlamaForCausalLM` and `Lfm3ForCausalLM`, parses LFM3's conv/full-attention/sliding-attention layer types, and implements the dense forward path.
- `vulkan_m1/vk_dense_chat.zig` exposes that engine to the Android chat layer.
- `vulkan_m1/vk_android_chat.zig` dispatches dense checkpoints to `dense_chat.run` before the Qwen4/other model paths.
- `vulkan_m1/build_android_lib.sh` compiles the Android library entrypoint, which imports this dispatch.

The correct status is therefore **backend present; Adreno 640 compatibility and real-device correctness unverified**. This is a static repository finding, not a device measurement. Do not start a new LFM3 backend port unless the Android pin is changed and the path is re-audited.

## Questions to resolve

1. Does the installed Android Vulkan driver expose Vulkan 1.2? The pinned loader sets `VkApplicationInfo.apiVersion = VK_API_VERSION_1_2`, and Android shaders are compiled with `glslc --target-env=vulkan1.2`. The app's earlier Vulkan 1.1 admission check was too weak; the Android workstream now checks 1.2.
2. Does the driver expose the required feature bits? `vk_layer0.c` queries Vulkan 1.1/1.2 features and reports them, but currently passes supported values into device creation rather than explicitly rejecting every missing feature. Dense shader requirements need an explicit feature audit, especially 16-bit storage.
3. Which required features and limits are exposed?
   - maxStorageBufferRange
   - maxPerStageDescriptorStorageBuffers
   - shaderStorageBufferArrayDynamicIndexing
   - maxMemoryAllocationCount
   - device-local heap sizes and budgets, where exposed
4. Which model families actually have a complete Vulkan execution path at the Android 0.6 pin?
5. Do Android Vulkan shaders compile for the required target environment?
6. Do supported model kernels produce correct outputs against CPU references?
7. Are storage-buffer, subgroup, format, or synchronization assumptions incompatible with Adreno 640?

The Android app's Vulkan admission gate has been corrected to 1.2 in the app fork. This does not yet test the required 16-bit storage feature or prove Adreno 640 shader compatibility; `vk_layer0.c` currently reports feature bits but does not fail closed for every missing feature. The dense LFM3 path must be tested against a CPU reference on an Adreno 640 before the UI can claim GPU readiness.

## Work sequence

1. Inventory complete Vulkan paths at the exact Android 0.6 engine pin, family by family.
2. Select a model only after confirming its Vulkan loader, execution graph, kernels, and tests exist at that pin.
3. Build a read-only diagnostic path that reports physical-device properties and feature bits.
4. Add deterministic shader/reference tests before changing kernels.
5. Reproduce failures on a controlled Vulkan implementation where possible.
6. Make the smallest compatibility fix and attach before/after evidence.

## Acceptance criteria

- No claim of Adreno 640 support without real-device evidence.
- No model claimed runnable until its full Vulkan path is present at the pinned engine commit.
- All required Vulkan feature bits and limits recorded.
- GPU outputs compared with a CPU reference using stated tolerances.
- GPU self-check fails closed: invalid output is never presented as a successful answer.
- No bootloader, firmware, kernel, partition, or phone-system changes.

## Related upstream work to evaluate (not yet integrated)

- [ThinkOffApp/TensorFold PR #4](https://github.com/ThinkOffApp/TensorFold/pull/4) splits Vulkan expert-cache and LM-head storage-buffer bindings for devices with a 128 MB `maxStorageBufferRange`. It was based on `android-0.4.2` (`f7e9b266e`), not this app's Android 0.6 pin. Its Adreno 750 / Galaxy S24 Ultra evidence is not Adreno 640 evidence. Port only after a source-level compatibility review and tests against the 0.6 code.
- [ThinkOffApp/TensorFold PR #3](https://github.com/ThinkOffApp/TensorFold/pull/3) tunes Qwen4 expert-cache budgeting for 8 GB phones. It is not a GPU feature fix and does not establish a safe 6 GB profile.
- [Android app PR #1](https://github.com/ThinkOffApp/tensorfold-android/pull/1) adds an 8 GB Fast Mode default and cache setting; it is now closed. Confirm its final disposition and current app code before relying on it.
- [Android app PR #8](https://github.com/ThinkOffApp/tensorfold-android/pull/8) is still open as a draft and addresses Connect function calls/tool results. Do not duplicate its work; inspect its current diff before planning Connect changes.

## Scope boundary

This is the Android port. Do not mix in the separate Raphael Linux kernel project.
No ADB, installation, flashing, bootloader, firmware, or partition operations are authorized.
