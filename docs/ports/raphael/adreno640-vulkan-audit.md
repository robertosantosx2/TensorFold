# Raphael / Adreno 640 Vulkan compatibility audit

Status: PLAN — no device measurements have been collected.

Target:
- Xiaomi Mi 9T Pro (raphael)
- Qualcomm Snapdragon 855 / SM8150
- Adreno 640
- Android, ARM64

Pinned Android 0.6 engine base: `a9e3f7a7b8357f000118165fce48bf8b7e7d6bed`.

## Confirmed static finding

At the pinned engine commit, LFM3 has configuration and host-side tensor admission code (`zig/src/families/lfm3/config.zig`, `weights.zig`), but the expected family Vulkan backend/model/forward modules are absent. Repository code search also found no LFM3 Vulkan backend in this pinned snapshot.

Therefore LFM3 must not yet be treated as the first runnable Android/Vulkan model. Its parameter count and checkpoint size do not establish backend availability. First identify a model family with an implemented Vulkan path in the pinned engine, or scope a real LFM3 Vulkan backend port with its own correctness and resource work.

This is a static repository finding, not a device measurement.

## Questions to resolve

1. Does the installed Android Vulkan driver expose Vulkan 1.2?
2. Which required features and limits are exposed?
   - maxStorageBufferRange
   - maxPerStageDescriptorStorageBuffers
   - shaderStorageBufferArrayDynamicIndexing
   - maxMemoryAllocationCount
   - device-local heap sizes and budgets, where exposed
3. Which model families actually have a complete Vulkan execution path at the Android 0.6 pin?
4. Do Android Vulkan shaders compile for the required target environment?
5. Do supported model kernels produce correct outputs against CPU references?
6. Are storage-buffer, subgroup, format, or synchronization assumptions incompatible with Adreno 640?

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
