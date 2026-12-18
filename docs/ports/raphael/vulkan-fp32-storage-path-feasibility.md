# Raphael Vulkan FP32 storage-path feasibility

**Status: architecture study. No FP32 fallback backend is implemented by this document.**

## Confirmed device constraint

Raphael's stock Adreno 640 Vulkan implementation reports Vulkan 1.1.87 and
`storageBuffer16BitAccess=false`. The current Android TensorFold dense path
uses BF16/16-bit values in storage buffers and correctly rejects this device.
The capability gate must remain fail-closed.

A private Turnip driver is a separate experiment. It may expose a newer API
version, but it cannot be assumed to provide 16-bit storage-buffer access when
the GPU/driver stack does not support it.

## Candidate design: FP32 storage

The only plausible way to avoid the specific 16-bit storage-buffer feature
gate in a Vulkan backend is to redesign storage and shaders around 32-bit
storage-buffer values, retaining 16-bit checkpoint encodings only as packed
input data where supported by ordinary integer operations.

This is not a small loader toggle. It changes:
- buffer element types and alignment assumptions;
- descriptor ranges and memory accounting;
- host/device conversion boundaries;
- quantized projection accumulation and intermediate rounding;
- normalization, convolution, attention and residual shader interfaces;
- checkpoint upload and cache representations.

FP32 storage roughly doubles activation/cache bytes relative to BF16 storage.
It may also increase bandwidth and reduce performance on Adreno 640. A model
that barely fits under the BF16 estimate may fail memory admission after the
conversion.

## Work required before implementation

1. Inventory every dense shader and host-side storage binding for BF16/FP16
   storage access, including quantized weight metadata and KV/conv state.
2. Classify each use as: storage-buffer 16-bit feature dependent, arithmetic
   FP16 dependent, or merely packed 16-bit data accessed as 32-bit words.
3. Define a versioned FP32 buffer ABI and explicit conversion/rounding points.
4. Implement one isolated operator (RMSNorm or Q4/Q8 row projection) in a
   separate shader variant and compare against the existing CPU reference.
5. Measure buffer-size expansion and peak allocation before porting attention
   or full-layer state.
6. Keep the existing BF16 Vulkan implementation untouched; select FP32 only
   after a complete feature/limit check and explicit backend selection.

## Acceptance gates

- No 16-bit storage-buffer access is required by the FP32 variant.
- All shader storage bindings use supported 32-bit formats and obey device
  range/alignment limits.
- Per-operator numerical parity against CPU reference is documented.
- Full LFM3 layer parity precedes model integration.
- Memory admission includes expanded KV cache, convolution state, temporary
  buffers and Android process overhead.
- The FP32 path is not described as functional until prefill and incremental
  decode succeed on Raphael.

## Decision

Keep CPU as the dependable implementation path and OpenCL as the GPU
operator candidate. Treat FP32 Vulkan as a research branch, not a shortcut
around the existing gate. Do not change the production engine pin or Android
preflight in this study.
