# Raphael / Adreno 640 Vulkan compatibility audit

Status: PLAN — no device measurements have been collected.

Target:
- Xiaomi Mi 9T Pro (raphael)
- Qualcomm Snapdragon 855 / SM8150
- Adreno 640
- Android, ARM64

## Questions to resolve

1. Does the installed Android Vulkan driver expose Vulkan 1.2?
2. Which required features and limits are exposed?
   - maxStorageBufferRange
   - maxPerStageDescriptorStorageBuffers
   - shaderStorageBufferArrayDynamicIndexing
   - maxMemoryAllocationCount
   - device-local heap sizes and budgets, where exposed
3. Do the Android Vulkan shaders compile for the required target environment?
4. Do dense LFM3 kernels produce correct outputs against the CPU reference?
5. Are any storage-buffer assumptions, subgroup assumptions, formats, or synchronization paths incompatible with Adreno 640?

## Work sequence

1. Static audit of the Android 0.6 engine pin and Vulkan code.
2. Build a read-only diagnostic path that reports physical-device properties and feature bits.
3. Add deterministic shader/reference tests before changing kernels.
4. Reproduce each failure on a controlled Vulkan implementation where possible.
5. Make the smallest compatibility fix and attach before/after evidence.

## Acceptance criteria

- No claim of Adreno 640 support without real-device evidence.
- All required Vulkan feature bits and limits recorded.
- Dense-model outputs compared with a CPU reference using stated tolerances.
- GPU self-check fails closed: an invalid result must not be presented as a successful answer.
- No bootloader, firmware, kernel, partition, or phone-system changes.

## Known upstream candidates

- TensorFold PR #4 (storage-buffer binding split): inspect and rebase selectively; its tested Adreno 750 result is not proof for Adreno 640.
- TensorFold PR #3 (expert-cache budget): related to memory work, not a Vulkan feature-compatibility fix.

Pinned engine base: a9e3f7a7b8357f000118165fce48bf8b7e7d6bed (Android 0.6).
