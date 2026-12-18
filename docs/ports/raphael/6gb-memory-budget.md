# Raphael / 6 GB Android memory budget

Status: PLAN — no device measurements have been collected.

Target:
- Xiaomi Mi 9T Pro (raphael), Snapdragon 855, 6 GB physical RAM.
- Android remains the installed operating system.
- Initial model candidate: LFM3-1.7B dense, BF16 source converted to 8-bit at load.

## Budget domains

Measure separately; do not treat them as one pool:
- Android process PSS/RSS and Java heap.
- Native allocations and mapped model files.
- Vulkan device-local heap and driver allocations.
- System-wide MemAvailable / pressure.
- Temporary peak during model load and first prefill.
- Audio recognition and TTS overhead while inference is active.

## Policy goals

1. Derive a conservative runtime budget from live Android memory information.
2. Reserve headroom for Android, GPU driver, UI, and voice services.
3. Bound model loading peaks and Vulkan allocations.
4. Prefer graceful refusal / model unload over LMK termination.
5. Make cache and context limits explicit and observable.
6. Keep defaults safe; expose advanced overrides only with validation.

## Model order

1. LFM3-1.7B: first candidate; still requires real peak-memory measurement.
2. MiniCPM5-2B: only after LFM3 passes with comfortable headroom.
3. 15B and 35B MoE: out of initial 6 GB acceptance scope.

## Acceptance criteria

- Record cold-start, load peak, steady-state, prefill peak, decode, and unload memory.
- No OOM / LMK under the defined test sequence.
- Memory budget accounts for GPU and system headroom, not only Java heap.
- Tests cover low-memory refusal and cleanup after failed loads.
- No hard-coded claim that 6 GB is sufficient before measurements.

## Upstream candidate

- TensorFold PR #3: review its cache policy and adapt only after calculating the 6 GB budget; PR's 8 GB target does not establish 6 GB viability.

Pinned engine base: a9e3f7a7b8357f000118165fce48bf8b7e7d6bed (Android 0.6).
