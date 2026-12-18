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
        for (0..width) |i| output_bf16[base + i] = f32ToBf16(weight_f32[i] * (input_f32[base + i] * inv));
    }
}

/// SwiGLU for BF16 gate/up rows, preserving the Vulkan kernel's BF16 output boundary.
pub fn swiglu(gate_bf16: []const u16, up_bf16: []const u16, output_bf16: []u16) !void {
    if (gate_bf16.len != up_bf16.len or gate_bf16.len != output_bf16.len) return error.InvalidSwiGlu;
    for (gate_bf16, up_bf16, output_bf16) |g_bits, u_bits, *out| {
        const g = bf16ToF32(g_bits);
        const u = bf16ToF32(u_bits);
        const silu = g / (1.0 + @exp(-g));
        out.* = f32ToBf16(silu * u);
    }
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
        const expected = (g / (1.0 + @exp(-g))) * bf16ToF32(u_bits);
        try expectBf16Close(actual, expected, 0.01);
    }
}
