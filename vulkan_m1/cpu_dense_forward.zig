//! One-token LFM3 CPU forward orchestration over caller-loaded dense weights and per-layer state.
const std = @import("std");
const k = @import("cpu_kernels");

const D: usize = 128;

pub const Matrix = struct {
    bits: u8,
    rows: usize,
    cols: usize,
    weights: []const u8,
    scales: []align(1) const u16,
    biases: []align(1) const u16,

    pub fn valid(m: Matrix) bool {
        if ((m.bits != 4 and m.bits != 8) or m.rows == 0 or m.cols == 0 or m.cols % k.group_size != 0) {
            return false;
        }
        const elems = std.math.mul(usize, m.rows, m.cols) catch return false;
        const packed_len = if (m.bits == 8) elems else elems / 2;
        const groups = std.math.mul(usize, m.rows, m.cols / k.group_size) catch return false;
        return m.weights.len == packed_len and m.scales.len == groups and m.biases.len == groups;
    }
};

pub const Projection = struct {
    parts: [4]Matrix = undefined,
    part_count: u8,
    rows: usize,
    cols: usize,

    pub fn single(matrix: Matrix) Projection {
        return .{ .parts = .{ matrix, undefined, undefined, undefined }, .part_count = 1, .rows = matrix.rows, .cols = matrix.cols };
    }

    fn valid(p: Projection) bool {
        const count: usize = p.part_count;
        if (count == 0 or count > p.parts.len or p.rows == 0 or p.cols == 0) return false;
        var rows: usize = 0;
        for (p.parts[0..count]) |part| {
            if (!part.valid() or part.cols != p.cols) return false;
            rows = std.math.add(usize, rows, part.rows) catch return false;
        }
        return rows == p.rows;
    }
};

pub const LayerKind = enum {
    convolution,
    full_attention,
    sliding_attention,
};

pub const Layer = struct {
    kind: LayerKind,
    operator_norm: []const f32,
    ffn_norm: []const f32,
    post_operator_norm: ?[]const f32 = null,
    post_ffn_norm: ?[]const f32 = null,
    mix_in: Projection,
    mix_out: Projection,
    gate_up: Projection,
    down: Projection,
    conv_kernel: ?[]const f32 = null,
    conv_state: ?[]f32 = null,
    qk_norm: ?[]const f32 = null,
    k_cache: ?[]u16 = null,
    v_cache: ?[]u16 = null,
};

pub const Model = struct {
    hidden: usize,
    intermediate: usize,
    vocabulary: usize,
    query_heads: usize,
    kv_heads: usize,
    max_context: usize,
    sliding_window: usize = 256,
    conv_taps: usize = 7,
    epsilon: f32 = 1e-5,
    final_norm: []const f32,
    lm_head: Matrix,
    rope_full: []const f32,
    rope_sliding: []const f32,
    layers: []Layer,
    position: usize = 0,

    pub fn validate(m: *const Model) !void {
        if (m.hidden == 0 or m.intermediate == 0 or m.vocabulary == 0 or m.max_context == 0 or
            m.hidden % D != 0 or m.intermediate % k.group_size != 0 or m.query_heads == 0 or
            m.kv_heads == 0 or m.query_heads % m.kv_heads != 0 or m.query_heads != m.hidden / D or
            m.conv_taps < 2 or m.conv_taps > 8)
        {
            return error.UnsupportedGeometry;
        }
        if (m.final_norm.len != m.hidden or !m.lm_head.valid() or
            m.lm_head.rows != m.vocabulary or m.lm_head.cols != m.hidden)
        {
            return error.BadModelShape;
        }
        const rope_len = std.math.mul(usize, m.max_context, D) catch return error.BadModelShape;
        if (m.rope_full.len < rope_len or m.rope_sliding.len < rope_len) {
            return error.BadModelShape;
        }

        const kv_width = std.math.mul(usize, m.kv_heads, D) catch return error.BadModelShape;
        const qkv_rows = m.hidden + 2 * kv_width + m.query_heads;
        const cache_len = std.math.mul(usize, m.max_context, kv_width) catch return error.BadModelShape;

        for (m.layers) |*layer| {
            if (layer.operator_norm.len != m.hidden or layer.ffn_norm.len != m.hidden or
                (layer.post_operator_norm != null and layer.post_operator_norm.?.len != m.hidden) or
                (layer.post_ffn_norm != null and layer.post_ffn_norm.?.len != m.hidden) or
                !layer.mix_in.valid() or !layer.mix_out.valid() or !layer.gate_up.valid() or !layer.down.valid() or
                layer.gate_up.rows != 2 * m.intermediate or layer.gate_up.cols != m.hidden or
                layer.down.rows != m.hidden or layer.down.cols != m.intermediate)
            {
                return error.BadLayerShape;
            }

            switch (layer.kind) {
                .convolution => {
                    if (layer.mix_in.rows != 3 * m.hidden or layer.mix_in.cols != m.hidden or
                        layer.mix_out.rows != m.hidden or layer.mix_out.cols != m.hidden or
                        layer.conv_kernel == null or layer.conv_kernel.?.len != m.hidden * m.conv_taps or
                        layer.conv_state == null or layer.conv_state.?.len != m.hidden * (m.conv_taps - 1))
                    {
                        return error.BadLayerShape;
                    }
                },
                .full_attention, .sliding_attention => {
                    if (layer.mix_in.rows != qkv_rows or layer.mix_in.cols != m.hidden or
                        layer.mix_out.rows != m.hidden or layer.mix_out.cols != m.hidden or
                        layer.k_cache == null or layer.v_cache == null or
                        layer.k_cache.?.len < cache_len or layer.v_cache.?.len < cache_len or
                        (layer.qk_norm != null and layer.qk_norm.?.len != 2 * D))
                    {
                        return error.BadLayerShape;
                    }
                },
            }
        }
    }

    pub fn reset(m: *Model) void {
        m.position = 0;
        for (m.layers) |*layer| {
            if (layer.conv_state) |state| {
                @memset(state, 0);
            }
            if (layer.k_cache) |cache| {
                @memset(cache, 0);
            }
            if (layer.v_cache) |cache| {
                @memset(cache, 0);
            }
        }
    }
};

pub const Scratch = struct {
    allocator: std.mem.Allocator,
    residual: []f32 = &.{},
    norm: []u16 = &.{},
    mix: []u16 = &.{},
    q: []f32 = &.{},
    gate: []u16 = &.{},
    attention_output: []u16 = &.{},
    y: []u16 = &.{},
    gate_up: []u16 = &.{},
    activation: []u16 = &.{},
    logits: []u16 = &.{},

    pub fn init(a: std.mem.Allocator, m: *const Model) !Scratch {
        try m.validate();
        const qkv_rows = m.hidden + 2 * m.kv_heads * D + m.query_heads;
        const mix_len = @max(@max(3 * m.hidden, qkv_rows), 2 * m.intermediate);

        var scratch = Scratch{ .allocator = a };
        errdefer scratch.deinit();
        scratch.residual = try a.alloc(f32, m.hidden);
        scratch.norm = try a.alloc(u16, m.hidden);
        scratch.mix = try a.alloc(u16, mix_len);
        scratch.q = try a.alloc(f32, m.hidden);
        scratch.gate = try a.alloc(u16, m.query_heads);
        scratch.attention_output = try a.alloc(u16, m.hidden);
        scratch.y = try a.alloc(u16, m.hidden);
        scratch.gate_up = try a.alloc(u16, 2 * m.intermediate);
        scratch.activation = try a.alloc(u16, m.intermediate);
        scratch.logits = try a.alloc(u16, m.vocabulary);
        return scratch;
    }

    pub fn deinit(s: *Scratch) void {
        const a = s.allocator;
        a.free(s.residual);
        a.free(s.norm);
        a.free(s.mix);
        a.free(s.q);
        a.free(s.gate);
        a.free(s.attention_output);
        a.free(s.y);
        a.free(s.gate_up);
        a.free(s.activation);
        a.free(s.logits);
        s.* = undefined;
    }
};

fn projectMatrix(matrix: Matrix, input: []const u16, output: []u16) !void {
    try k.qmatvec(matrix.bits, matrix.weights, matrix.scales, matrix.biases, input, output, matrix.rows, matrix.cols);
}

fn project(projection: Projection, input: []const u16, output: []u16) !void {
    if (!projection.valid() or output.len != projection.rows or input.len != projection.cols) return error.InvalidProjection;
    var at: usize = 0;
    const count: usize = projection.part_count;
    for (projection.parts[0..count]) |part| {
        try projectMatrix(part, input, output[at .. at + part.rows]);
        at += part.rows;
    }
}

fn addResidual(residual: []f32, update: []const u16, norm: ?[]const f32, epsilon: f32) !void {
    if (norm) |weights| {
        try k.residualAddNorm(residual, update, weights, epsilon);
    } else {
        try k.residualAdd(residual, update);
    }
}

fn pick(logits: []const u16) u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (logits, 0..) |bits, i| {
        const value = k.bf16ToF32(bits);
        if (value > best) {
            best = value;
            id = @intCast(i);
        }
    }
    return id;
}

/// Execute one incremental token. The loader supplies its BF16 embedding row, RoPE tables and state arrays.
pub fn forwardToken(m: *Model, s: *Scratch, embedding_bf16: []const u16) !u32 {
    if (m.position >= m.max_context) {
        return error.ContextFull;
    }
    if (embedding_bf16.len != m.hidden) {
        return error.BadEmbeddingRow;
    }
    for (embedding_bf16, s.residual) |value, *residual| {
        residual.* = k.bf16ToF32(value);
    }

    const qkv_rows = m.hidden + 2 * m.kv_heads * D + m.query_heads;
    for (m.layers) |*layer| {
        try k.rmsNorm(s.residual, layer.operator_norm, s.norm, 1, m.hidden, m.epsilon);
        try project(layer.mix_in, s.norm, s.mix[0..layer.mix_in.rows]);

        switch (layer.kind) {
            .convolution => {
                try k.lfm3Conv(
                    s.mix[0 .. 3 * m.hidden],
                    layer.conv_kernel.?,
                    layer.conv_state.?,
                    s.attention_output,
                    m.hidden,
                    1,
                    m.conv_taps,
                );
            },
            .full_attention, .sliding_attention => {
                const rope = if (layer.kind == .sliding_attention) m.rope_sliding else m.rope_full;
                try k.lfm3Prep(
                    s.mix[0..qkv_rows],
                    rope,
                    layer.qk_norm orelse &.{},
                    s.q,
                    layer.k_cache.?,
                    layer.v_cache.?,
                    s.gate,
                    m.query_heads,
                    m.kv_heads,
                    qkv_rows,
                    1,
                    m.position,
                    layer.qk_norm != null,
                    m.epsilon,
                );
                try k.lfm3Attention(
                    s.q,
                    layer.k_cache.?,
                    layer.v_cache.?,
                    s.gate,
                    s.attention_output,
                    m.query_heads,
                    m.kv_heads,
                    1,
                    m.position,
                    if (layer.kind == .sliding_attention) m.sliding_window else 0,
                );
            },
        }

        try project(layer.mix_out, s.attention_output, s.y);
        try addResidual(s.residual, s.y, layer.post_operator_norm, m.epsilon);
        try k.rmsNorm(s.residual, layer.ffn_norm, s.norm, 1, m.hidden, m.epsilon);
        try project(layer.gate_up, s.norm, s.gate_up);
        try k.swiglu(
            s.gate_up[0..m.intermediate],
            s.gate_up[m.intermediate .. 2 * m.intermediate],
            s.activation,
        );
        try project(layer.down, s.activation, s.y);
        try addResidual(s.residual, s.y, layer.post_ffn_norm, m.epsilon);
    }

    try k.rmsNorm(s.residual, m.final_norm, s.norm, 1, m.hidden, m.epsilon);
    try projectMatrix(m.lm_head, s.norm, s.logits);
    m.position += 1;
    return pick(s.logits);
}

fn makeMatrix(a: std.mem.Allocator, rows: usize, cols: usize, seed: usize) !Matrix {
    const n = rows * cols;
    const raw = try a.alloc(u16, n);
    for (raw, 0..) |*value, i| {
        const sample = @as(f32, @floatFromInt(@as(i32, @intCast((i + seed) % 31)) - 15)) * 0.00390625;
        value.* = k.f32ToBf16(sample);
    }
    const weights = try a.alloc(u8, n / 2);
    const groups = rows * (cols / k.group_size);
    const scales = try a.alloc(u16, groups);
    const biases = try a.alloc(u16, groups);
    try k.quantizeRows(4, raw, weights, scales, biases, rows, cols);
    return .{
        .bits = 4,
        .rows = rows,
        .cols = cols,
        .weights = weights,
        .scales = scales,
        .biases = biases,
    };
}

fn identityRope(a: std.mem.Allocator, context: usize) ![]f32 {
    const rope = try a.alloc(f32, context * D);
    for (0..context) |position| {
        for (0..D / 2) |i| {
            rope[(position * D / 2 + i) * 2] = 1;
            rope[(position * D / 2 + i) * 2 + 1] = 0;
        }
    }
    return rope;
}

test "synthetic LFM3 forward covers conv, full/sliding attention, sandwich norm and reset" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hidden: usize = 128;
    const intermediate: usize = 128;
    const vocabulary: usize = 128;
    const context: usize = 4;
    const layers = try a.alloc(Layer, 3);

    for (layers, 0..) |*layer, i| {
        const kind: LayerKind = if (i == 0) .convolution else if (i == 1) .full_attention else .sliding_attention;
        const operator_norm = try a.alloc(f32, hidden);
        const ffn_norm = try a.alloc(f32, hidden);
        @memset(operator_norm, 1);
        @memset(ffn_norm, 1);

        const conv_kernel: ?[]const f32 = if (i == 0) try a.alloc(f32, hidden * 3) else null;
        const conv_state: ?[]f32 = if (i == 0) try a.alloc(f32, hidden * 2) else null;
        if (conv_kernel) |values| {
            @memset(@constCast(values), 0.01);
        }
        if (conv_state) |values| {
            @memset(values, 0);
        }

        const qk_norm: ?[]const f32 = if (i == 0) null else blk: {
            const values = try a.alloc(f32, 2 * D);
            @memset(values, 1);
            break :blk values;
        };
        const k_cache: ?[]u16 = if (i == 0) null else try a.alloc(u16, context * D);
        const v_cache: ?[]u16 = if (i == 0) null else try a.alloc(u16, context * D);
        if (k_cache) |values| {
            @memset(values, 0);
        }
        if (v_cache) |values| {
            @memset(values, 0);
        }

        const post_operator_norm: ?[]const f32 = if (i == 1) try a.alloc(f32, hidden) else null;
        const post_ffn_norm: ?[]const f32 = if (i == 2) try a.alloc(f32, hidden) else null;
        if (post_operator_norm) |values| {
            @memset(@constCast(values), 1);
        }
        if (post_ffn_norm) |values| {
            @memset(@constCast(values), 1);
        }

        const input_rows = if (i == 0) 3 * hidden else hidden + 2 * D + 1;
        layer.* = .{
            .kind = kind,
            .operator_norm = operator_norm,
            .ffn_norm = ffn_norm,
            .post_operator_norm = post_operator_norm,
            .post_ffn_norm = post_ffn_norm,
            .mix_in = Projection.single(try makeMatrix(a, input_rows, hidden, i + 1)),
            .mix_out = Projection.single(try makeMatrix(a, hidden, hidden, i + 2)),
            .gate_up = Projection.single(try makeMatrix(a, 2 * intermediate, hidden, i + 3)),
            .down = Projection.single(try makeMatrix(a, hidden, intermediate, i + 4)),
            .conv_kernel = conv_kernel,
            .conv_state = conv_state,
            .qk_norm = qk_norm,
            .k_cache = k_cache,
            .v_cache = v_cache,
        };
    }

    const final_norm = try a.alloc(f32, hidden);
    @memset(final_norm, 1);
    var model = Model{
        .hidden = hidden,
        .intermediate = intermediate,
        .vocabulary = vocabulary,
        .query_heads = 1,
        .kv_heads = 1,
        .max_context = context,
        .sliding_window = 2,
        .conv_taps = 3,
        .final_norm = final_norm,
        .lm_head = try makeMatrix(a, vocabulary, hidden, 99),
        .rope_full = try identityRope(a, context),
        .rope_sliding = try identityRope(a, context),
        .layers = layers,
    };
    try model.validate();

    var scratch = try Scratch.init(a, &model);
    defer scratch.deinit();
    const embedding = try a.alloc(u16, hidden);
    @memset(embedding, k.f32ToBf16(0.25));

    const first = try forwardToken(&model, &scratch, embedding);
    try std.testing.expect(first < vocabulary);
    const second = try forwardToken(&model, &scratch, embedding);
    try std.testing.expect(second < vocabulary);
    try std.testing.expectEqual(@as(usize, 2), model.position);

    model.reset();
    const replay = try forwardToken(&model, &scratch, embedding);
    try std.testing.expectEqual(first, replay);
}

test "forward refuses malformed embedding and context overflow" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hidden: usize = 128;
    const norm = try a.alloc(f32, hidden);
    @memset(norm, 1);
    const rope = try identityRope(a, 1);
    const layers = try a.alloc(Layer, 0);

    var model = Model{
        .hidden = hidden,
        .intermediate = 128,
        .vocabulary = 128,
        .query_heads = 1,
        .kv_heads = 1,
        .max_context = 1,
        .final_norm = norm,
        .lm_head = try makeMatrix(a, 128, hidden, 1),
        .rope_full = rope,
        .rope_sliding = rope,
        .layers = layers,
    };
    try model.validate();
    var scratch = try Scratch.init(a, &model);
    defer scratch.deinit();

    try std.testing.expectError(error.BadEmbeddingRow, forwardToken(&model, &scratch, &.{}));
    const embedding = try a.alloc(u16, hidden);
    @memset(embedding, k.f32ToBf16(0.5));
    _ = try forwardToken(&model, &scratch, embedding);
    try std.testing.expectError(error.ContextFull, forwardToken(&model, &scratch, embedding));
}

test "segmented projection preserves stacked row order without copying packed weights" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const first = try makeMatrix(a, 2, 128, 11);
    const second = try makeMatrix(a, 3, 128, 17);
    const projection = Projection{
        .parts = .{ first, second, undefined, undefined },
        .part_count = 2,
        .rows = 5,
        .cols = 128,
    };
    var input: [128]u16 = undefined;
    for (&input, 0..) |*value, i| value.* = k.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.125);
    var actual: [5]u16 = undefined;
    var expected_first: [2]u16 = undefined;
    var expected_second: [3]u16 = undefined;
    try project(projection, &input, &actual);
    try projectMatrix(first, &input, &expected_first);
    try projectMatrix(second, &input, &expected_second);
    try std.testing.expectEqualSlices(u16, &expected_first, actual[0..2]);
    try std.testing.expectEqualSlices(u16, &expected_second, actual[2..5]);
    try std.testing.expect(projection.valid());
}

