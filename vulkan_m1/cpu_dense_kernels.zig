//! Portable CPU reference kernels for the Raphael LFM3 dense backend.
//! The first implementation is deliberately scalar and correctness-oriented; ARM64 vectorization follows parity.
const std = @import("std");

pub const group_size: usize = 64;

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// Quantize a BF16 [rows, k] matrix into the same group-64 Q4/Q8 layout used by vk_dense.zig.
pub fn quantizeRows(bits: u8, raw_bf16: []const u16, weights: []u8, scales: []u16, biases: []u16, rows: usize, k: usize) !void {
    if ((bits != 4 and bits != 8) or k == 0 or k % group_size != 0) return error.InvalidQuantization;
    const elements = std.math.mul(usize, rows, k) catch return error.InvalidQuantization;
    const groups_per_row = k / group_size;
    const group_count = std.math.mul(usize, rows, groups_per_row) catch return error.InvalidQuantization;
    const weight_bytes = if (bits == 8) elements else elements / 2;
    if (raw_bf16.len != elements or weights.len != weight_bytes or scales.len != group_count or biases.len != group_count)
        return error.InvalidQuantization;

    const top: f32 = if (bits == 8) 255.0 else 15.0;
    for (0..group_count) |g| {
        const base = g * group_size;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        var values: [group_size]f32 = undefined;
        for (0..group_size) |i| {
            const v = bf16ToF32(raw_bf16[base + i]);
            values[i] = v;
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const span = hi - lo;
        const scale_bf = f32ToBf16(if (span > 0) span / top else 0.0);
        const bias_bf = f32ToBf16(lo);
        scales[g] = scale_bf;
        biases[g] = bias_bf;
        const scale = bf16ToF32(scale_bf);
        const bias = bf16ToF32(bias_bf);
        const inv = if (scale > 0) 1.0 / scale else 0.0;

        var i: usize = 0;
        while (i < group_size) : (i += 2) {
            const q0: u8 = @intFromFloat(@min(@max(@round((values[i] - bias) * inv), 0.0), top));
            const q1: u8 = @intFromFloat(@min(@max(@round((values[i + 1] - bias) * inv), 0.0), top));
            if (bits == 8) {
                weights[base + i] = q0;
                weights[base + i + 1] = q1;
            } else {
                weights[base / 2 + i / 2] = q0 | (q1 << 4);
            }
        }
    }
}

/// One output row of the dense engine's packed_weights Q4/Q8 projection.
/// Inputs and outputs are BF16, matching the current Vulkan projection boundary.
pub fn qmatvec(bits: u8, weights: []const u8, scales: []align(1) const u16, biases: []align(1) const u16, input_bf16: []const u16, output_bf16: []u16, n: usize, k: usize) !void {
    if ((bits != 4 and bits != 8) or k == 0 or k % group_size != 0) return error.InvalidMatrix;
    const elements = std.math.mul(usize, n, k) catch return error.InvalidMatrix;
    const weight_bytes = if (bits == 8) elements else elements / 2;
    const groups = std.math.mul(usize, n, k / group_size) catch return error.InvalidMatrix;
    if (weights.len != weight_bytes or scales.len != groups or biases.len != groups or
        input_bf16.len != k or output_bf16.len != n) return error.InvalidMatrix;

    const groups_per_row = k / group_size;
    for (0..n) |row| {
        var total: f32 = 0.0;
        for (0..groups_per_row) |g| {
            var dot: f32 = 0.0;
            var input_sum: f32 = 0.0;
            const input_base = g * group_size;
            const weight_base = row * (k * @as(usize, bits) / 8) + g * (group_size * @as(usize, bits) / 8);
            for (0..group_size) |i| {
                const x = bf16ToF32(input_bf16[input_base + i]);
                const q: u8 = if (bits == 8) weights[weight_base + i] else blk: {
                    const packed_byte = weights[weight_base + i / 2];
                    break :blk if (i & 1 == 0) packed_byte & 0x0f else packed_byte >> 4;
                };
                dot = @mulAdd(f32, @as(f32, @floatFromInt(q)), x, dot);
                input_sum += x;
            }
            const group_index = row * groups_per_row + g;
            const scale = bf16ToF32(scales[group_index]);
            const bias = bf16ToF32(biases[group_index]);
            total += @mulAdd(f32, dot, scale, bias * input_sum);
        }
        output_bf16[row] = f32ToBf16(total);
    }
}

/// RMSNorm over f32 residual rows, writing BF16 activations like dn_norm.comp.
pub fn rmsNorm(input_f32: []const f32, weight_f32: []const f32, output_bf16: []u16, rows: usize, width: usize, epsilon: f32) !void {
    if (width == 0) return error.InvalidNorm;
    const elements = std.math.mul(usize, rows, width) catch return error.InvalidNorm;
    if (input_f32.len != elements or weight_f32.len != width or output_bf16.len != elements)
        return error.InvalidNorm;
    for (0..rows) |row| {
        const base = row * width;
        var sum_sq: f32 = 0.0;
        for (0..width) |i| sum_sq = @mulAdd(f32, input_f32[base + i], input_f32[base + i], sum_sq);
        const inv = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(width)) + epsilon);
        for (0..width) |i| {
            const normalized_bf16 = f32ToBf16(input_f32[base + i] * inv);
            output_bf16[base + i] = f32ToBf16(weight_f32[i] * bf16ToF32(normalized_bf16));
        }
    }
}

/// SwiGLU for BF16 gate/up rows, preserving the Vulkan kernel's BF16 output boundary.
pub fn swiglu(gate_bf16: []const u16, up_bf16: []const u16, output_bf16: []u16) !void {
    if (gate_bf16.len != up_bf16.len or gate_bf16.len != output_bf16.len) return error.InvalidSwiGlu;
    for (gate_bf16, up_bf16, output_bf16) |g_bits, u_bits, *out| {
        const g = bf16ToF32(g_bits);
        const u = bf16ToF32(u_bits);
        const e = @exp(-@abs(g));
        const silu = if (g < 0) (g * e) / (1.0 + e) else g / (1.0 + e);
        const silu_bf16 = bf16ToF32(f32ToBf16(silu));
        out.* = f32ToBf16(silu_bf16 * u);
    }
}

/// LFM3 attention preparation: optional Q/K RMSNorm, rotate-half RoPE, and K/V cache writes.
/// The QKV row is [Q(nh*128) | K(nkv*128) | V(nkv*128) | optional gate].
pub fn lfm3Prep(qkv_bf16: []const u16, rope_cos_sin: []const f32, norm_weights: []const f32, q_out_f32: []f32, k_cache_bf16: []u16, v_cache_bf16: []u16, gate_out_bf16: []u16, nh: usize, nkv: usize, qkv_stride: usize, tokens: usize, pos0: usize, qk_norm: bool, epsilon: f32) !void {
    const d: usize = 128;
    const half: usize = 64;
    if (nh == 0 or nkv == 0 or nh % nkv != 0) return error.InvalidPrep;
    const q_heads_width = std.math.mul(usize, nh, d) catch return error.InvalidPrep;
    const kv_heads_width = std.math.mul(usize, nkv, d) catch return error.InvalidPrep;
    const required_stride = std.math.add(usize, q_heads_width, std.math.mul(usize, kv_heads_width, 2) catch return error.InvalidPrep) catch return error.InvalidPrep;
    const required_with_gate = std.math.add(usize, required_stride, nh) catch return error.InvalidPrep;
    const cache_positions = std.math.add(usize, pos0, tokens) catch return error.InvalidPrep;
    if (qkv_stride < required_stride) return error.InvalidPrep;
    const qkv_count = std.math.mul(usize, qkv_stride, tokens) catch return error.InvalidPrep;
    const q_count = std.math.mul(usize, q_heads_width, tokens) catch return error.InvalidPrep;
    const cache_count = std.math.mul(usize, kv_heads_width, cache_positions) catch return error.InvalidPrep;
    const rope_count = std.math.mul(usize, cache_positions, half * 2) catch return error.InvalidPrep;
    if (qkv_bf16.len != qkv_count or q_out_f32.len != q_count or
        k_cache_bf16.len < cache_count or v_cache_bf16.len < cache_count or
        rope_cos_sin.len < rope_count or (qk_norm and norm_weights.len < 2 * d) or
        (gate_out_bf16.len != 0 and gate_out_bf16.len != (std.math.mul(usize, tokens, nh) catch return error.InvalidPrep)) or
        (gate_out_bf16.len != 0 and qkv_stride < required_with_gate))
        return error.InvalidPrep;

    for (0..tokens) |t| {
        const row = t * qkv_stride;
        const pos = pos0 + t;
        if (gate_out_bf16.len != 0) {
            const gate_base = row + (nh + 2 * nkv) * d;
            for (0..nh) |head| gate_out_bf16[t * nh + head] = qkv_bf16[gate_base + head];
        }
        for (0..nh + nkv) |head_index| {
            const is_q = head_index < nh;
            const head = if (is_q) head_index else head_index - nh;
            const src = if (is_q) row + head * d else row + nh * d + head * d;
            var norm_sum: f32 = 0.0;
            if (qk_norm) {
                for (0..half) |i| {
                    const a = bf16ToF32(qkv_bf16[src + i]);
                    const b = bf16ToF32(qkv_bf16[src + i + half]);
                    norm_sum = @mulAdd(f32, a, a, norm_sum);
                    norm_sum = @mulAdd(f32, b, b, norm_sum);
                }
            }
            const inv = if (qk_norm) 1.0 / @sqrt(norm_sum / @as(f32, @floatFromInt(d)) + epsilon) else 1.0;
            const norm_base = if (is_q) 0 else d;
            for (0..half) |i| {
                var a = bf16ToF32(qkv_bf16[src + i]);
                var b = bf16ToF32(qkv_bf16[src + i + half]);
                if (qk_norm) {
                    const na = bf16ToF32(f32ToBf16(a * inv));
                    const nb = bf16ToF32(f32ToBf16(b * inv));
                    a = bf16ToF32(f32ToBf16(norm_weights[norm_base + i] * na));
                    b = bf16ToF32(f32ToBf16(norm_weights[norm_base + i + half] * nb));
                }
                const rope_index = (pos * half + i) * 2;
                const cosine = rope_cos_sin[rope_index];
                const sine = rope_cos_sin[rope_index + 1];
                const ra = @mulAdd(f32, -b, sine, a * cosine);
                const rb = @mulAdd(f32, a, sine, b * cosine);
                if (is_q) {
                    const dst = (t * nh + head) * d;
                    q_out_f32[dst + i] = bf16ToF32(f32ToBf16(ra));
                    q_out_f32[dst + i + half] = bf16ToF32(f32ToBf16(rb));
                } else {
                    const dst = pos * (nkv * d) + head * d;
                    k_cache_bf16[dst + i] = f32ToBf16(ra);
                    k_cache_bf16[dst + i + half] = f32ToBf16(rb);
                    const value_src = row + nh * d + nkv * d + head * d;
                    v_cache_bf16[dst + i] = qkv_bf16[value_src + i];
                    v_cache_bf16[dst + i + half] = qkv_bf16[value_src + i + half];
                }
            }
        }
    }
}

/// Causal grouped-query attention for the LFM3 dense path, including the optional per-head output gate.
/// A zero-length gate slice disables gating; otherwise it must contain tokens*nh BF16 values.
pub fn lfm3Attention(q_f32: []const f32, k_cache_bf16: []const u16, v_cache_bf16: []const u16, gate_bf16: []const u16, output_bf16: []u16, nh: usize, nkv: usize, tokens: usize, pos0: usize, window: usize) !void {
    const d: usize = 128;
    if (nh == 0 or nkv == 0 or nh % nkv != 0) return error.InvalidAttention;
    const q_width = std.math.mul(usize, nh, d) catch return error.InvalidAttention;
    const cache_stride = std.math.mul(usize, nkv, d) catch return error.InvalidAttention;
    const q_count = std.math.mul(usize, tokens, q_width) catch return error.InvalidAttention;
    const out_count = q_count;
    const gate_count = std.math.mul(usize, tokens, nh) catch return error.InvalidAttention;
    if (k_cache_bf16.len != v_cache_bf16.len or k_cache_bf16.len % cache_stride != 0)
        return error.InvalidAttention;
    const capacity = k_cache_bf16.len / cache_stride;
    if (pos0 > capacity or tokens > capacity - pos0 or q_f32.len != q_count or output_bf16.len != out_count or
        (gate_bf16.len != 0 and gate_bf16.len != gate_count))
        return error.InvalidAttention;

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    var accum: [d]f32 = undefined;
    for (0..tokens) |t| {
        const pos = pos0 + t;
        const lo = if (window > 0 and pos + 1 > window) pos + 1 - window else 0;
        for (0..nh) |head| {
            const kv_head = head / (nh / nkv);
            const q_base = (t * nh + head) * d;
            var max_score: f32 = -3.0e38;
            for (lo..pos + 1) |key_pos| {
                const k_base = key_pos * cache_stride + kv_head * d;
                var score: f32 = 0.0;
                for (0..d) |i| score = @mulAdd(f32, q_f32[q_base + i], bf16ToF32(k_cache_bf16[k_base + i]), score);
                max_score = @max(max_score, score * scale);
            }
            @memset(&accum, 0.0);
            var denominator: f32 = 0.0;
            for (lo..pos + 1) |key_pos| {
                const k_base = key_pos * cache_stride + kv_head * d;
                var score: f32 = 0.0;
                for (0..d) |i| score = @mulAdd(f32, q_f32[q_base + i], bf16ToF32(k_cache_bf16[k_base + i]), score);
                const probability = @exp(score * scale - max_score);
                denominator += probability;
                const v_base = key_pos * cache_stride + kv_head * d;
                for (0..d) |i| accum[i] = @mulAdd(f32, probability, bf16ToF32(v_cache_bf16[v_base + i]), accum[i]);
            }
            const gate = if (gate_bf16.len == 0) 1.0 else blk: {
                const x = bf16ToF32(gate_bf16[t * nh + head]);
                const e = @exp(-@abs(x));
                const sigmoid = (if (x < 0) e else 1.0) / (1.0 + e);
                break :blk bf16ToF32(f32ToBf16(sigmoid));
            };
            for (0..d) |i| {
                const attended = bf16ToF32(f32ToBf16(accum[i] / denominator));
                output_bf16[q_base + i] = f32ToBf16(attended * gate);
            }
        }
    }
}

test "LFM3 prep writes rotate-half Q and K plus unmodified V" {
    const d: usize = 128;
    var qkv: [d * 3]u16 = undefined;
    for (0..d) |i| {
        qkv[i] = f32ToBf16(0.25);
        qkv[d + i] = f32ToBf16(0.5);
        qkv[2 * d + i] = f32ToBf16(-0.75);
    }
    var rope: [64 * 2]f32 = undefined;
    for (0..64) |i| {
        rope[i * 2] = 1.0;
        rope[i * 2 + 1] = 0.0;
    }
    var q: [d]f32 = undefined;
    var kc: [d]u16 = undefined;
    var vc: [d]u16 = undefined;
    try lfm3Prep(&qkv, &rope, &.{}, &q, &kc, &vc, &.{}, 1, 1, d * 3, 1, 0, false, 1e-5);
    for (q) |x| try std.testing.expectApproxEqAbs(@as(f32, 0.25), x, 0.001);
    for (kc) |x| try std.testing.expectEqual(f32ToBf16(0.5), x);
    for (vc) |x| try std.testing.expectEqual(f32ToBf16(-0.75), x);
}

test "LFM3 causal attention with one cached token returns its value" {
    const d: usize = 128;
    var q: [d]f32 = undefined;
    var k: [d]u16 = undefined;
    var v: [d]u16 = undefined;
    var out: [d]u16 = undefined;
    for (0..d) |i| {
        q[i] = 1.0;
        k[i] = f32ToBf16(0.0);
        v[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.125);
    }
    try lfm3Attention(&q, &k, &v, &.{}, &out, 1, 1, 1, 0, 0);
    try std.testing.expectEqualSlices(u16, &v, &out);
}

/// LFM3 gated short convolution. State stores the last L-1 BF16-rounded B*x values per channel.
pub fn lfm3Conv(bcx_bf16: []const u16, weights_f32: []const f32, state_f32: []f32, output_bf16: []u16, hidden: usize, tokens: usize, taps: usize) !void {
    if (hidden == 0 or taps == 0 or taps > 8) return error.InvalidConv;
    const input_stride = std.math.mul(usize, hidden, 3) catch return error.InvalidConv;
    const input_count = std.math.mul(usize, input_stride, tokens) catch return error.InvalidConv;
    const weight_count = std.math.mul(usize, hidden, taps) catch return error.InvalidConv;
    const state_count = std.math.mul(usize, hidden, taps - 1) catch return error.InvalidConv;
    const output_count = std.math.mul(usize, hidden, tokens) catch return error.InvalidConv;
    if (bcx_bf16.len != input_count or weights_f32.len != weight_count or
        state_f32.len != state_count or output_bf16.len != output_count) return error.InvalidConv;

    for (0..tokens) |t| {
        const input_base = t * input_stride;
        for (0..hidden) |ch| {
            const state_base = ch * (taps - 1);
            const bx = bf16ToF32(f32ToBf16(
                bf16ToF32(bcx_bf16[input_base + ch]) *
                    bf16ToF32(bcx_bf16[input_base + 2 * hidden + ch]),
            ));
            var acc: f32 = 0.0;
            for (0..taps - 1) |tap| {
                acc = @mulAdd(f32, weights_f32[ch * taps + tap], state_f32[state_base + tap], acc);
            }
            acc = @mulAdd(f32, weights_f32[ch * taps + taps - 1], bx, acc);
            const rounded_acc = bf16ToF32(f32ToBf16(acc));
            output_bf16[t * hidden + ch] = f32ToBf16(
                bf16ToF32(bcx_bf16[input_base + hidden + ch]) * rounded_acc,
            );
            if (taps > 1) {
                for (0..taps - 2) |tap| state_f32[state_base + tap] = state_f32[state_base + tap + 1];
                state_f32[state_base + taps - 2] = bx;
            }
        }
    }
}

test "LFM3 convolution preserves streaming state across token batches" {
    const bcx = [_]u16{
        f32ToBf16(0.5), f32ToBf16(-1),   f32ToBf16(1),  f32ToBf16(2),   f32ToBf16(0.25), f32ToBf16(-0.5),
        f32ToBf16(1.5), f32ToBf16(0.75), f32ToBf16(-2), f32ToBf16(0.5), f32ToBf16(1),    f32ToBf16(2),
    };
    const weights = [_]f32{ 0.25, -0.5, 0.75, 0.1, 0.2, 0.3 };
    var whole_state = [_]f32{ 0, 0, 0, 0 };
    var split_state = [_]f32{ 0, 0, 0, 0 };
    var whole_out: [4]u16 = undefined;
    var split_out: [4]u16 = undefined;
    try lfm3Conv(&bcx, &weights, &whole_state, &whole_out, 2, 2, 3);
    try lfm3Conv(bcx[0..6], &weights, &split_state, split_out[0..2], 2, 1, 3);
    try lfm3Conv(bcx[6..12], &weights, &split_state, split_out[2..4], 2, 1, 3);
    try std.testing.expectEqualSlices(u16, &whole_out, &split_out);
    try std.testing.expectEqualSlices(f32, &whole_state, &split_state);
}

fn expectBf16Close(actual: u16, expected: f32, tolerance: f32) !void {
    try std.testing.expectApproxEqAbs(expected, bf16ToF32(actual), tolerance);
}

test "Q4 and Q8 packed_weights row projections match dequantized CPU reference" {
    const allocator = std.testing.allocator;
    const n: usize = 3;
    const k: usize = 128;
    const raw = try allocator.alloc(u16, n * k);
    defer allocator.free(raw);
    for (raw, 0..) |*v, i| {
        const x = @as(f32, @floatFromInt(@as(i32, @intCast(i % 97)) - 48)) * 0.03125;
        v.* = f32ToBf16(x);
    }
    const input = try allocator.alloc(u16, k);
    defer allocator.free(input);
    for (input, 0..) |*v, i| v.* = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 31)) - 15)) * 0.0625);

    inline for (.{ @as(u8, 4), @as(u8, 8) }) |bits| {
        const w = try allocator.alloc(u8, n * k * bits / 8);
        defer allocator.free(w);
        const g = n * (k / group_size);
        const s = try allocator.alloc(u16, g);
        defer allocator.free(s);
        const b = try allocator.alloc(u16, g);
        defer allocator.free(b);
        const out = try allocator.alloc(u16, n);
        defer allocator.free(out);
        try quantizeRows(bits, raw, w, s, b, n, k);
        try qmatvec(bits, w, s, b, input, out, n, k);

        for (0..n) |row| {
            var reference: f32 = 0.0;
            for (0..k) |i| {
                const group = row * (k / group_size) + i / group_size;
                const wb = row * (k * @as(usize, bits) / 8);
                const q: u8 = if (bits == 8) w[wb + i] else blk: {
                    const packed_byte = w[wb + i / 2];
                    break :blk if (i & 1 == 0) packed_byte & 0x0f else packed_byte >> 4;
                };
                const dequant = @mulAdd(f32, @as(f32, @floatFromInt(q)), bf16ToF32(s[group]), bf16ToF32(b[group]));
                reference = @mulAdd(f32, dequant, bf16ToF32(input[i]), reference);
            }
            try expectBf16Close(out[row], reference, 0.12);
        }
    }
}

test "RMSNorm writes finite BF16 rows" {
    const input = [_]f32{ 1, -2, 3, -4, 0.5, 0.25, -0.5, 2 };
    const weight = [_]f32{ 1, 0.5, 2, 1 };
    var out: [8]u16 = undefined;
    try rmsNorm(&input, &weight, &out, 2, 4, 1e-5);
    for (out) |v| try std.testing.expect(std.math.isFinite(bf16ToF32(v)));
}

test "SwiGLU matches scalar reference and handles negative gates" {
    const gate = [_]u16{ f32ToBf16(-4), f32ToBf16(-1), f32ToBf16(0), f32ToBf16(2) };
    const up = [_]u16{ f32ToBf16(1), f32ToBf16(2), f32ToBf16(3), f32ToBf16(-1) };
    var out: [4]u16 = undefined;
    try swiglu(&gate, &up, &out);
    for (gate, up, out) |g_bits, u_bits, actual| {
        const g = bf16ToF32(g_bits);
        const e = @exp(-@abs(g));
        const silu = if (g < 0) (g * e) / (1.0 + e) else g / (1.0 + e);
        const expected = bf16ToF32(f32ToBf16(silu)) * bf16ToF32(u_bits);
        try expectBf16Close(actual, expected, 0.01);
    }
}

test "LFM3 attention is causal across a two-token batch" {
    const d: usize = 128;
    var q: [2 * d]f32 = @splat(0.0);
    var k: [2 * d]u16 = @splat(f32ToBf16(0.0));
    var v: [2 * d]u16 = undefined;
    var out: [2 * d]u16 = undefined;
    for (0..d) |i| {
        v[i] = f32ToBf16(1.0);
        v[d + i] = f32ToBf16(3.0);
    }
    try lfm3Attention(&q, &k, &v, &.{}, &out, 1, 1, 2, 0, 0);
    for (0..d) |i| {
        try std.testing.expectEqual(f32ToBf16(1.0), out[i]);
        try std.testing.expectEqual(f32ToBf16(2.0), out[d + i]);
    }
}

test "Q4 and Q8 kernels reject malformed dimensions and buffers" {
    var raw: [64]u16 = @splat(f32ToBf16(0.5));
    var weights: [32]u8 = @splat(0);
    var scales: [1]u16 = .{f32ToBf16(0.0)};
    var biases: [1]u16 = .{f32ToBf16(0.5)};
    var output: [1]u16 = undefined;

    try std.testing.expectError(
        error.InvalidQuantization,
        quantizeRows(4, &raw, &weights, &scales, &biases, 1, 63),
    );
    try std.testing.expectError(
        error.InvalidQuantization,
        quantizeRows(4, &raw, weights[0..31], &scales, &biases, 1, 64),
    );
    try std.testing.expectError(
        error.InvalidMatrix,
        qmatvec(4, weights[0..31], &scales, &biases, &raw, &output, 1, 64),
    );
}

/// Dequantize one packed_weights embedding row from the same group-64 Q4/Q8 layout as qmatvec.
/// The checkpoint reader supplies the row's token ID and validated tensor buffers.
pub fn dequantRow(bits: u8, weights: []const u8, scales: []align(1) const u16, biases: []align(1) const u16, row: usize, output_bf16: []u16, rows: usize, k: usize) !void {
    if ((bits != 4 and bits != 8) or k == 0 or k % group_size != 0 or row >= rows)
        return error.InvalidEmbedding;
    const elements = std.math.mul(usize, rows, k) catch return error.InvalidEmbedding;
    const weight_bytes = if (bits == 8) elements else elements / 2;
    const groups_per_row = k / group_size;
    const groups = std.math.mul(usize, rows, groups_per_row) catch return error.InvalidEmbedding;
    if (weights.len != weight_bytes or scales.len != groups or biases.len != groups or output_bf16.len != k)
        return error.InvalidEmbedding;

    const row_weight_stride = if (bits == 8) k else k / 2;
    const row_weight_base = row * row_weight_stride;
    const row_group_base = row * groups_per_row;
    for (0..k) |i| {
        const q: u8 = if (bits == 8) weights[row_weight_base + i] else blk: {
            const packed_byte = weights[row_weight_base + i / 2];
            break :blk if (i & 1 == 0) packed_byte & 0x0f else packed_byte >> 4;
        };
        const group = row_group_base + i / group_size;
        const value = @mulAdd(f32, @as(f32, @floatFromInt(q)), bf16ToF32(scales[group]), bf16ToF32(biases[group]));
        output_bf16[i] = f32ToBf16(value);
    }
}

test "Q4 and Q8 embedding row dequantization matches the selected packed_weights matrix row" {
    const allocator = std.testing.allocator;
    const rows: usize = 3;
    const k: usize = 128;
    const raw = try allocator.alloc(u16, rows * k);
    defer allocator.free(raw);
    for (raw, 0..) |*v, i| v.* = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 43)) - 21)) * 0.0625);

    inline for (.{ @as(u8, 4), @as(u8, 8) }) |bits| {
        const packed_weights = try allocator.alloc(u8, rows * k * bits / 8);
        defer allocator.free(packed_weights);
        const groups = rows * (k / group_size);
        const scales = try allocator.alloc(u16, groups);
        defer allocator.free(scales);
        const biases = try allocator.alloc(u16, groups);
        defer allocator.free(biases);
        try quantizeRows(bits, raw, packed_weights, scales, biases, rows, k);

        var selected: [k]u16 = undefined;
        var matrix: [rows * k]u16 = undefined;
        for (0..rows) |row| try dequantRow(bits, packed_weights, scales, biases, row, matrix[row * k ..][0..k], rows, k);
        try dequantRow(bits, packed_weights, scales, biases, 1, &selected, rows, k);
        try std.testing.expectEqualSlices(u16, matrix[k .. 2 * k], &selected);
    }
}

test "embedding row rejects out-of-range token IDs and malformed buffers" {
    var weights: [32]u8 = @splat(0);
    var scales: [1]u16 = .{f32ToBf16(1)};
    var biases: [1]u16 = .{f32ToBf16(0)};
    var output: [64]u16 = undefined;
    try std.testing.expectError(error.InvalidEmbedding, dequantRow(4, &weights, &scales, &biases, 1, &output, 1, 64));
    try std.testing.expectError(error.InvalidEmbedding, dequantRow(4, weights[0..31], &scales, &biases, 0, &output, 1, 64));
}

/// Add a BF16 operator result into the f32 residual stream, matching dn_resid.comp mode 0.
pub fn residualAdd(residual_f32: []f32, update_bf16: []const u16) !void {
    if (residual_f32.len != update_bf16.len) {
        return error.InvalidResidual;
    }
    for (residual_f32, update_bf16) |*residual, value| {
        residual.* += bf16ToF32(value);
    }
}

/// Add an RMS-normalized BF16 operator result into the f32 residual stream,
/// matching dn_resid.comp mode 1 (LFM3 sandwich norm).
pub fn residualAddNorm(residual_f32: []f32, update_bf16: []const u16, weight_f32: []const f32, epsilon: f32) !void {
    if (residual_f32.len == 0 or residual_f32.len != update_bf16.len or residual_f32.len != weight_f32.len) {
        return error.InvalidResidual;
    }
    var sum_sq: f32 = 0;
    for (update_bf16) |bits| {
        const value = bf16ToF32(bits);
        sum_sq = @mulAdd(f32, value, value, sum_sq);
    }
    const inv = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(update_bf16.len)) + epsilon);
    for (residual_f32, update_bf16, weight_f32) |*residual, bits, weight| {
        const normalized = bf16ToF32(f32ToBf16(bf16ToF32(bits) * inv));
        residual.* += bf16ToF32(f32ToBf16(weight * normalized));
    }
}

test "residual add preserves BF16 update rounding" {
    var residual = [_]f32{ 1.0, -2.0, 0.25 };
    const update = [_]u16{
        f32ToBf16(0.5),
        f32ToBf16(-0.25),
        f32ToBf16(2.0),
    };
    try residualAdd(&residual, &update);
    try std.testing.expectEqualSlices(f32, &.{ 1.5, -2.25, 2.25 }, &residual);
}

test "sandwich residual add matches the two BF16 rounding boundaries" {
    var residual = [_]f32{ 1.0, -2.0, 0.25, 3.0 };
    const update = [_]u16{
        f32ToBf16(1),
        f32ToBf16(-2),
        f32ToBf16(3),
        f32ToBf16(-4),
    };
    const weights = [_]f32{ 1, 0.5, 2, 1 };
    try residualAddNorm(&residual, &update, &weights, 1e-5);

    var sum_sq: f32 = 0;
    for (update) |bits| {
        const value = bf16ToF32(bits);
        sum_sq = @mulAdd(f32, value, value, sum_sq);
    }
    const inv = 1.0 / @sqrt(sum_sq / 4.0 + 1e-5);
    var expected = [_]f32{ 1.0, -2.0, 0.25, 3.0 };
    for (update, weights, 0..) |bits, weight, i| {
        const normalized = bf16ToF32(f32ToBf16(bf16ToF32(bits) * inv));
        expected[i] += bf16ToF32(f32ToBf16(weight * normalized));
    }
    try std.testing.expectEqualSlices(f32, &expected, &residual);
}

test "residual operations reject mismatched or empty rows" {
    var residual = [_]f32{ 1, 2 };
    const update = [_]u16{f32ToBf16(1)};
    try std.testing.expectError(error.InvalidResidual, residualAdd(&residual, &update));
    try std.testing.expectError(error.InvalidResidual, residualAddNorm(&residual, &update, &.{ 1, 1 }, 1e-5));
    try std.testing.expectError(error.InvalidResidual, residualAddNorm(&.{}, &.{}, &.{}, 1e-5));
}
