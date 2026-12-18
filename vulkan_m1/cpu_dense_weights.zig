//! Zero-copy adapters from mapped LFM3 Safetensors tensor views to the Raphael CPU forward ABI.
const std = @import("std");
const cpu = @import("cpu_forward");
const k = @import("cpu_kernels");
const st = @import("safetensors");

pub const DType = enum { u32, bf16, other };

/// A non-owning tensor view. Its bytes must remain valid for the lifetime of the resulting CPU model.
pub const TensorView = struct {
    dtype: DType,
    shape: [6]usize = @splat(0),
    rank: usize = 0,
    bytes: []const u8,
};

pub fn view(tensor: st.Tensor) TensorView {
    return .{
        .dtype = switch (tensor.dtype) {
            .u32 => .u32,
            .bf16 => .bf16,
            else => .other,
        },
        .shape = tensor.shape,
        .rank = tensor.rank,
        .bytes = tensor.bytes,
    };
}

fn shapeIs(t: TensorView, expected: []const usize) bool {
    return t.rank == expected.len and std.mem.eql(usize, t.shape[0..t.rank], expected);
}


/// Retrieve a projection's three mapped tensors from a multi-shard Hugging Face checkpoint.
pub fn matrixFromCheckpoint(
    checkpoint: *st.Checkpoint,
    weight_name: []const u8,
    scale_name: []const u8,
    bias_name: []const u8,
    rows: usize,
    cols: usize,
    bits: u8,
) !cpu.Matrix {
    const weights = try checkpoint.get(weight_name);
    const scales = try checkpoint.get(scale_name);
    const biases = try checkpoint.get(bias_name);
    return matrix(view(weights), view(scales), view(biases), rows, cols, bits);
}

/// Retrieve and convert a small BF16 tensor while the checkpoint mmap remains alive.
pub fn bf16WeightsFromCheckpoint(a: std.mem.Allocator, checkpoint: *st.Checkpoint, name: []const u8, elements: usize) ![]f32 {
    return bf16Weights(a, view(try checkpoint.get(name)), elements);
}

/// Build an MLX affine-4 group-64 matrix view without copying packed_weights words, scales or biases.
pub fn matrix(weights: TensorView, scales: TensorView, biases: TensorView, rows: usize, cols: usize, bits: u8) !cpu.Matrix {
    if (rows == 0 or cols == 0 or cols % k.group_size != 0 or (bits != 4 and bits != 8)) return error.BadMatrixShape;
    const packed_bits = std.math.mul(usize, cols, bits) catch return error.BadMatrixShape;
    if (packed_bits % 32 != 0) return error.BadMatrixShape;
    const weight_cols = packed_bits / 32;
    const groups_per_row = cols / k.group_size;
    const weight_bytes = std.math.mul(usize, rows, packed_bits / 8) catch return error.BadMatrixShape;
    const scale_count = std.math.mul(usize, rows, groups_per_row) catch return error.BadMatrixShape;
    const scale_bytes = std.math.mul(usize, scale_count, 2) catch return error.BadMatrixShape;
    if (weights.dtype != .u32 or !shapeIs(weights, &.{ rows, weight_cols }) or weights.bytes.len != weight_bytes or
        scales.dtype != .bf16 or !shapeIs(scales, &.{ rows, groups_per_row }) or scales.bytes.len != scale_bytes or
        biases.dtype != .bf16 or !shapeIs(biases, &.{ rows, groups_per_row }) or biases.bytes.len != scale_bytes)
    {
        return error.BadMatrixTensor;
    }
    return .{
        .bits = bits,
        .rows = rows,
        .cols = cols,
        .weights = weights.bytes,
        .scales = std.mem.bytesAsSlice(u16, scales.bytes),
        .biases = std.mem.bytesAsSlice(u16, biases.bytes),
    };
}

/// Convert small BF16 norm/conv tensors to f32; large packed_weights projections stay mapped and zero-copy.
pub fn bf16Weights(a: std.mem.Allocator, tensor: TensorView, elements: usize) ![]f32 {
    if (tensor.rank == 0 or tensor.rank > tensor.shape.len) return error.BadWeightShape;
    const bytes = std.math.mul(usize, elements, 2) catch return error.BadWeightShape;
    if (tensor.dtype != .bf16 or tensor.bytes.len != bytes) return error.BadWeightTensor;
    var shape_count: usize = 1;
    for (tensor.shape[0..tensor.rank]) |dim| shape_count = std.math.mul(usize, shape_count, dim) catch return error.BadWeightShape;
    if (shape_count != elements) return error.BadWeightShape;
    const source = std.mem.bytesAsSlice(u16, tensor.bytes);
    const output = try a.alloc(f32, elements);
    for (source, output) |bits, *value| value.* = k.bf16ToF32(bits);
    return output;
}

/// Keep independent checkpoint tensors as row segments; never concatenate their packed_weights weights.
pub fn projection(parts: []const cpu.Matrix) !cpu.Projection {
    if (parts.len == 0 or parts.len > 4) return error.BadProjection;
    var out: cpu.Projection = .{
        .parts = undefined,
        .part_count = @intCast(parts.len),
        .rows = 0,
        .cols = parts[0].cols,
    };
    for (parts, 0..) |part, i| {
        if (!part.valid() or part.cols != out.cols) return error.BadProjection;
        out.rows = std.math.add(usize, out.rows, part.rows) catch return error.BadProjection;
        out.parts[i] = part;
    }
    return out;
}

/// Decode one token's embedding directly from the tied affine-4 embedding table.
pub fn embeddingRow(embedding: cpu.Matrix, token_id: usize, output_bf16: []u16) !void {
    try k.dequantRow(
        embedding.bits,
        embedding.weights,
        embedding.scales,
        embedding.biases,
        token_id,
        output_bf16,
        embedding.rows,
        embedding.cols,
    );
}

fn testMatrix(a: std.mem.Allocator, bits: u8, rows: usize, cols: usize, seed: usize) !struct { matrix: cpu.Matrix, packed_weights: []u8, scales: []u16, biases: []u16 } {
    const raw = try a.alloc(u16, rows * cols);
    defer a.free(raw);
    for (raw, 0..) |*value, i| {
        const sample = @as(f32, @floatFromInt(@as(i32, @intCast((i + seed) % 29)) - 14)) * 0.015625;
        value.* = k.f32ToBf16(sample);
    }
    const packed_weights = try a.alloc(u8, rows * cols * bits / 8);
    const groups = rows * (cols / k.group_size);
    const scales = try a.alloc(u16, groups);
    const biases = try a.alloc(u16, groups);
    try k.quantizeRows(bits, raw, packed_weights, scales, biases, rows, cols);
    const scale_bytes = std.mem.sliceAsBytes(scales);
    const bias_bytes = std.mem.sliceAsBytes(biases);
    const weight_view: TensorView = .{ .dtype = .u32, .shape = .{ rows, cols * bits / 32, 0, 0, 0, 0 }, .rank = 2, .bytes = packed_weights };
    const scale_view: TensorView = .{ .dtype = .bf16, .shape = .{ rows, cols / k.group_size, 0, 0, 0, 0 }, .rank = 2, .bytes = scale_bytes };
    const bias_view: TensorView = .{ .dtype = .bf16, .shape = .{ rows, cols / k.group_size, 0, 0, 0, 0 }, .rank = 2, .bytes = bias_bytes };
    return .{ .matrix = try matrix(weight_view, scale_view, bias_view, rows, cols, bits), .packed_weights = packed_weights, .scales = scales, .biases = biases };
}

test "MLX affine-4 tensor adapter keeps mapped buffers zero-copy" {
    const a = std.testing.allocator;
    const loaded = try testMatrix(a, 4, 3, 128, 7);
    defer a.free(loaded.packed_weights);
    defer a.free(loaded.scales);
    defer a.free(loaded.biases);
    try std.testing.expectEqual(@intFromPtr(loaded.packed_weights.ptr), @intFromPtr(loaded.matrix.weights.ptr));
    try std.testing.expectEqual(@intFromPtr(loaded.scales.ptr), @intFromPtr(loaded.matrix.scales.ptr));
    try std.testing.expectEqual(@intFromPtr(loaded.biases.ptr), @intFromPtr(loaded.matrix.biases.ptr));
}

test "embedding row adapter uses the mapped affine table and refuses invalid IDs" {
    const a = std.testing.allocator;
    const loaded = try testMatrix(a, 4, 3, 128, 13);
    defer a.free(loaded.packed_weights);
    defer a.free(loaded.scales);
    defer a.free(loaded.biases);
    var actual: [128]u16 = undefined;
    var expected: [128]u16 = undefined;
    try embeddingRow(loaded.matrix, 1, &actual);
    try k.dequantRow(4, loaded.packed_weights, loaded.scales, loaded.biases, 1, &expected, 3, 128);
    try std.testing.expectEqualSlices(u16, &expected, &actual);
    try std.testing.expectError(error.InvalidEmbedding, embeddingRow(loaded.matrix, 3, &actual));
}

test "segmented checkpoint tensors become a bounded projection without concatenation" {
    const a = std.testing.allocator;
    const first = try testMatrix(a, 4, 2, 128, 3);
    defer a.free(first.packed_weights);
    defer a.free(first.scales);
    defer a.free(first.biases);
    const second = try testMatrix(a, 4, 3, 128, 5);
    defer a.free(second.packed_weights);
    defer a.free(second.scales);
    defer a.free(second.biases);
    const parts = [_]cpu.Matrix{ first.matrix, second.matrix };
    const joined = try projection(&parts);
    try std.testing.expectEqual(@as(usize, 5), joined.rows);
    try std.testing.expectEqual(@as(usize, 128), joined.cols);
    try std.testing.expectEqual(@as(u8, 2), joined.part_count);
    try std.testing.expectEqual(@intFromPtr(first.packed_weights.ptr), @intFromPtr(joined.parts[0].weights.ptr));
    try std.testing.expectEqual(@intFromPtr(second.packed_weights.ptr), @intFromPtr(joined.parts[1].weights.ptr));
}

test "BF16 small weights convert with exact shape checks" {
    const bits = [_]u16{ k.f32ToBf16(1.0), k.f32ToBf16(-0.5), k.f32ToBf16(0.25) };
    const tensor: TensorView = .{ .dtype = .bf16, .shape = .{ 1, 3, 0, 0, 0, 0 }, .rank = 2, .bytes = std.mem.sliceAsBytes(&bits) };
    const values = try bf16Weights(std.testing.allocator, tensor, 3);
    defer std.testing.allocator.free(values);
    try std.testing.expectEqualSlices(f32, &.{ 1.0, -0.5, 0.25 }, values);
    try std.testing.expectError(error.BadWeightShape, bf16Weights(std.testing.allocator, tensor, 4));
}

test "Q8 affine tensor adapter retains the full byte row and dequantizes embeddings" {
    const a = std.testing.allocator;
    const loaded = try testMatrix(a, 8, 3, 128, 23);
    defer a.free(loaded.packed_weights);
    defer a.free(loaded.scales);
    defer a.free(loaded.biases);
    try std.testing.expectEqual(@as(u8, 8), loaded.matrix.bits);
    try std.testing.expectEqual(@as(usize, 3 * 128), loaded.matrix.weights.len);
    var actual: [128]u16 = undefined;
    var expected: [128]u16 = undefined;
    try embeddingRow(loaded.matrix, 2, &actual);
    try k.dequantRow(8, loaded.packed_weights, loaded.scales, loaded.biases, 2, &expected, 3, 128);
    try std.testing.expectEqualSlices(u16, &expected, &actual);
}
