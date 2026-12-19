//! Conservative host-side memory admission for the LFM3 CPU decode path.
const std = @import("std");

pub const Layout = struct {
    full_attention_layers: u64 = 6,
    sliding_attention_layers: u64 = 5,
    convolution_layers: u64 = 13,
    kv_heads: u64 = 4,
    head_dim: u64 = 128,
    hidden: u64 = 2048,
    conv_taps: u64 = 7,
    sliding_window: u64 = 256,
    vocabulary: u64 = 128000,
};

pub const Request = struct {
    /// Resident CPU weight representation after checkpoint loading/quantization.
    resident_weights_bytes: u64,
    context_tokens: u64,
    /// Snapshot of MemAvailable, not marketed or total physical RAM.
    available_bytes: u64,
    /// Space deliberately left for Android, the app and unrelated processes.
    system_reserve_bytes: u64,
    /// Caller-computed peak activations and work buffers.
    scratch_bytes: u64 = 0,
    /// Temporary peak while loading/converting weights (zero only if proven unnecessary).
    load_temporary_bytes: u64 = 0,
    layout: Layout = .{},
};

pub const Estimate = struct {
    resident_weights_bytes: u64,
    full_attention_kv_bytes: u64,
    sliding_attention_kv_bytes: u64,
    convolution_state_bytes: u64,
    logits_bytes: u64,
    scratch_bytes: u64,
    load_temporary_bytes: u64,
    system_reserve_bytes: u64,
    required_bytes: u64,
    available_bytes: u64,
    fits: bool,
};

fn mul(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b) catch error.SizeOverflow;
}
fn add(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b) catch error.SizeOverflow;
}
fn cacheBytes(layers: u64, tokens: u64, layout: Layout) !u64 {
    // K and V, BF16, for every KV head and head dimension.
    return mul(try mul(try mul(try mul(layers, tokens), layout.kv_heads), layout.head_dim), 4);
}

/// Estimate the conservative live/peak envelope for the current LFM3 text decoder layout.
/// The caller must provide actual admitted weight bytes and a conservative scratch/load peak.
pub fn estimate(request: Request) !Estimate {
    const l = request.layout;
    if (request.context_tokens == 0) return error.InvalidContext;
    if (l.kv_heads == 0 or l.head_dim == 0 or l.hidden == 0 or l.conv_taps < 2 or l.vocabulary == 0)
        return error.InvalidLayout;

    const full = try cacheBytes(l.full_attention_layers, request.context_tokens, l);
    // Current lfm3Attention indexes K/V by absolute position; the sliding window limits reads,
    // but its backing arrays still span the full context until a ring-buffer implementation lands.
    const sliding = try cacheBytes(l.sliding_attention_layers, request.context_tokens, l);
    // cpu_dense_kernels.lfm3Conv keeps (taps - 1) f32 values per hidden channel and conv layer.
    const conv = try mul(try mul(try mul(l.convolution_layers, l.hidden), l.conv_taps - 1), 4);
    // Conservative f32 logits buffer.
    const logits = try mul(l.vocabulary, 4);

    var required = request.resident_weights_bytes;
    required = try add(required, full);
    required = try add(required, sliding);
    required = try add(required, conv);
    required = try add(required, logits);
    required = try add(required, request.scratch_bytes);
    required = try add(required, request.load_temporary_bytes);
    required = try add(required, request.system_reserve_bytes);

    return .{
        .resident_weights_bytes = request.resident_weights_bytes,
        .full_attention_kv_bytes = full,
        .sliding_attention_kv_bytes = sliding,
        .convolution_state_bytes = conv,
        .logits_bytes = logits,
        .scratch_bytes = request.scratch_bytes,
        .load_temporary_bytes = request.load_temporary_bytes,
        .system_reserve_bytes = request.system_reserve_bytes,
        .required_bytes = required,
        .available_bytes = request.available_bytes,
        .fits = required <= request.available_bytes,
    };
}

test "LFM3 cache estimate follows six full, five sliding and thirteen convolution layers" {
    const e = try estimate(.{
        .resident_weights_bytes = 1 << 30,
        .context_tokens = 2048,
        .available_bytes = 8 << 30,
        .system_reserve_bytes = 1 << 30,
        .scratch_bytes = 64 << 20,
        .load_temporary_bytes = 128 << 20,
    });
    try std.testing.expectEqual(@as(u64, 6 * 2048 * 4 * 128 * 4), e.full_attention_kv_bytes);
    try std.testing.expectEqual(@as(u64, 5 * 2048 * 4 * 128 * 4), e.sliding_attention_kv_bytes);
    try std.testing.expectEqual(@as(u64, 13 * 2048 * 6 * 4), e.convolution_state_bytes);
    try std.testing.expectEqual(@as(u64, 128000 * 4), e.logits_bytes);
    try std.testing.expect(e.fits);
}

test "admission refuses a budget that exceeds MemAvailable" {
    const e = try estimate(.{
        .resident_weights_bytes = 3 << 30,
        .context_tokens = 2048,
        .available_bytes = 2 << 30,
        .system_reserve_bytes = 512 << 20,
    });
    try std.testing.expect(!e.fits);
}

test "invalid context and arithmetic overflow fail closed" {
    try std.testing.expectError(error.InvalidContext, estimate(.{
        .resident_weights_bytes = 1,
        .context_tokens = 0,
        .available_bytes = 100,
        .system_reserve_bytes = 1,
    }));
    try std.testing.expectError(error.SizeOverflow, estimate(.{
        .resident_weights_bytes = std.math.maxInt(u64),
        .context_tokens = 2048,
        .available_bytes = std.math.maxInt(u64),
        .system_reserve_bytes = 1,
    }));
}

test "official LFM3 Q4 and Q8 weight envelopes at 2K and 16K context" {
    // Official LFM3-1.7B text schema, MLX affine group-64: projection payloads plus
    // BF16 norms and convolution kernels. These are schema byte counts, not RSS.
    const q4_weights: u64 = 973_008_384;
    const q8_weights: u64 = 1_837_215_232;
    const mib: u64 = 1 << 20;
    const gib: u64 = 1 << 30;

    const q4_2k = try estimate(.{
        .resident_weights_bytes = q4_weights,
        .context_tokens = 2048,
        .available_bytes = 4 * gib,
        .system_reserve_bytes = gib,
        .scratch_bytes = 64 * mib,
    });
    const q8_2k = try estimate(.{
        .resident_weights_bytes = q8_weights,
        .context_tokens = 2048,
        .available_bytes = 4 * gib,
        .system_reserve_bytes = gib,
        .scratch_bytes = 64 * mib,
    });
    const q4_16k = try estimate(.{
        .resident_weights_bytes = q4_weights,
        .context_tokens = 16384,
        .available_bytes = 3 * gib,
        .system_reserve_bytes = gib,
        .scratch_bytes = 64 * mib,
    });
    const q8_16k = try estimate(.{
        .resident_weights_bytes = q8_weights,
        .context_tokens = 16384,
        .available_bytes = 3 * gib,
        .system_reserve_bytes = gib,
        .scratch_bytes = 64 * mib,
    });

    try std.testing.expect(q4_2k.fits);
    try std.testing.expect(q8_2k.fits);
    try std.testing.expect(q4_16k.fits);
    try std.testing.expect(!q8_16k.fits);
    try std.testing.expect(q8_16k.required_bytes > q8_16k.available_bytes);
    try std.testing.expectEqual(q4_weights, q4_2k.resident_weights_bytes);
    try std.testing.expectEqual(q8_weights, q8_2k.resident_weights_bytes);
}
