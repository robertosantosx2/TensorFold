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

/// One output row of the dense engine's packed Q4/Q8 projection.
/// Inputs and outputs are BF16, matching the current Vulkan projection boundary.
pub fn qmatvec(bits: u8, weights: []const u8, scales: []const u16, biases: []const u16,
    input_bf16: []const u16, output_bf16: []u16, n: usize, k: usize) !void
{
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
                    const packed = weights[weight_base + i / 2];
                    break :blk if (i & 1 == 0) packed & 0x0f else packed >> 4;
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


/// LFM3 gated short convolution. State stores the last L-1 BF16-rounded B*x values per channel.
pub fn lfm3Conv(bcx_bf16: []const u16, weights_f32: []const f32, state_f32: []f32,
    output_bf16: []u16, hidden: usize, tokens: usize, taps: usize) !void
{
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
        f32ToBf16(0.5), f32ToBf16(-1), f32ToBf16(1), f32ToBf16(2), f32ToBf16(0.25), f32ToBf16(-0.5),
        f32ToBf16(1.5), f32ToBf16(0.75), f32ToBf16(-2), f32ToBf16(0.5), f32ToBf16(1), f32ToBf16(2),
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

test "Q4 and Q8 packed row projections match dequantized CPU reference" {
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
                    const packed = w[wb + i / 2];
                    break :blk if (i & 1 == 0) packed & 0x0f else packed >> 4;
                };
                const dequant = @mulAdd(@as(f32, @floatFromInt(q)), bf16ToF32(s[group]), bf16ToF32(b[group]));
                reference = @mulAdd(f32, dequant, bf16ToF32(input[i]), reference);
            }
            try expectBf16Close(out[row], reference, 0.12);
        }
    }
}

test "RMSNorm writes finite BF16 rows" {
    const input = [_]f32{ 1, -2, 3, -4, 0.5, 0.25, -0.5, 2 };
    const weight = [_]f32{ 1, 0.5, 2, 1, 1, 1, 0.5, 1 };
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
