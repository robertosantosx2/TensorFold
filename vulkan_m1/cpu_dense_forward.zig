//! One-token LFM3 CPU forward orchestration over caller-loaded dense weights and per-layer state.
const std = @import("std");
const k = @import("cpu_kernels");
const D: usize = 128;

pub const Matrix = struct {
    bits: u8, rows: usize, cols: usize,
    weights: []const u8, scales: []const u16, biases: []const u16,
    fn valid(m: Matrix) bool {
        if ((m.bits != 4 and m.bits != 8) or m.rows == 0 or m.cols == 0 or m.cols % k.group_size != 0) return false;
        const elems = std.math.mul(usize, m.rows, m.cols) catch return false;
        const packed_len = if (m.bits == 8) elems else elems / 2;
        const groups = std.math.mul(usize, m.rows, m.cols / k.group_size) catch return false;
        return m.weights.len == packed_len and m.scales.len == groups and m.biases.len == groups;
    }
};
pub const LayerKind = enum { convolution, full_attention, sliding_attention };
pub const Layer = struct {
    kind: LayerKind,
    operator_norm: []const f32, ffn_norm: []const f32,
    post_operator_norm: ?[]const f32 = null, post_ffn_norm: ?[]const f32 = null,
    mix_in: Matrix, mix_out: Matrix, gate_up: Matrix, down: Matrix,
    conv_kernel: ?[]const f32 = null, conv_state: ?[]f32 = null,
    qk_norm: ?[]const f32 = null, k_cache: ?[]u16 = null, v_cache: ?[]u16 = null,
};
pub const Model = struct {
    hidden: usize, intermediate: usize, vocabulary: usize,
    query_heads: usize, kv_heads: usize, max_context: usize,
    sliding_window: usize = 256, conv_taps: usize = 7, epsilon: f32 = 1e-5,
    final_norm: []const f32, lm_head: Matrix, rope_full: []const f32, rope_sliding: []const f32,
    layers: []Layer, position: usize = 0,

    pub fn validate(m: *const Model) !void {
        if (m.hidden == 0 or m.intermediate == 0 or m.vocabulary == 0 or m.max_context == 0 or
            m.hidden % D != 0 or m.intermediate % k.group_size != 0 or m.query_heads == 0 or
            m.kv_heads == 0 or m.query_heads % m.kv_heads != 0 or m.query_heads != m.hidden / D or
            m.conv_taps < 2 or m.conv_taps > 8) return error.UnsupportedGeometry;
        if (m.final_norm.len != m.hidden or !m.lm_head.valid() or
            m.lm_head.rows != m.vocabulary or m.lm_head.cols != m.hidden) return error.BadModelShape;
        const rope_len = std.math.mul(usize, m.max_context, D) catch return error.BadModelShape;
        if (m.rope_full.len < rope_len or m.rope_sliding.len < rope_len) return error.BadModelShape;
        const qkv_rows = m.hidden + 2 * m.kv_heads * D + m.query_heads;
        const cache_len = std.math.mul(usize, m.max_context, m.kv_heads * D) catch return error.BadModelShape;
        for (m.layers) |*l| {
            if (l.operator_norm.len != m.hidden or l.ffn_norm.len != m.hidden or
                (l.post_operator_norm != null and l.post_operator_norm.?.len != m.hidden) or
                (l.post_ffn_norm != null and l.post_ffn_norm.?.len != m.hidden) or
                !l.mix_in.valid() or !l.mix_out.valid() or !l.gate_up.valid() or !l.down.valid() or
                l.gate_up.rows != 2 * m.intermediate or l.gate_up.cols != m.hidden or
                l.down.rows != m.hidden or l.down.cols != m.intermediate) return error.BadLayerShape;
            switch (l.kind) {
                .convolution => if (l.mix_in.rows != 3 * m.hidden or l.mix_in.cols != m.hidden or
                    l.mix_out.rows != m.hidden or l.mix_out.cols != m.hidden or
                    l.conv_kernel == null or l.conv_kernel.?.len != m.hidden * m.conv_taps or
                    l.conv_state == null or l.conv_state.?.len != m.hidden * (m.conv_taps - 1))
                    return error.BadLayerShape,
                .full_attention, .sliding_attention => if (l.mix_in.rows != qkv_rows or l.mix_in.cols != m.hidden or
                    l.mix_out.rows != m.hidden or l.mix_out.cols != m.hidden or l.k_cache == null or
                    l.v_cache == null or l.k_cache.?.len < cache_len or l.v_cache.?.len < cache_len or
                    (l.qk_norm != null and l.qk_norm.?.len != 2 * D)) return error.BadLayerShape,
            }
        }
    }
    pub fn reset(m: *Model) void {
        m.position = 0;
        for (m.layers) |*l| {
            if (l.conv_state) |x| @memset(x, 0);
            if (l.k_cache) |x| @memset(x, 0);
            if (l.v_cache) |x| @memset(x, 0);
        }
    }
};
pub const Scratch = struct {
    allocator: std.mem.Allocator,
    residual: []f32, norm: []u16, mix: []u16, q: []f32, gate: []u16,
    attention_output: []u16, y: []u16, gate_up: []u16, activation: []u16, logits: []u16,
    pub fn init(a: std.mem.Allocator, m: *const Model) !Scratch {
        try m.validate();
        const qkv_rows = m.hidden + 2 * m.kv_heads * D + m.query_heads;
        const mix_len = @max(@max(3 * m.hidden, qkv_rows), 2 * m.intermediate);
        return .{
            .allocator = a,
            .residual = try a.alloc(f32, m.hidden),
            .norm = try a.alloc(u16, m.hidden),
            .mix = try a.alloc(u16, mix_len),
            .q = try a.alloc(f32, m.hidden),
            .gate = try a.alloc(u16, m.query_heads),
            .attention_output = try a.alloc(u16, m.hidden),
            .y = try a.alloc(u16, m.hidden),
            .gate_up = try a.alloc(u16, 2 * m.intermediate),
            .activation = try a.alloc(u16, m.intermediate),
            .logits = try a.alloc(u16, m.vocabulary),
        };
    }
    pub fn deinit(s: *Scratch) void {
        const a = s.allocator;
        a.free(s.residual); a.free(s.norm); a.free(s.mix); a.free(s.q); a.free(s.gate);
        a.free(s.attention_output); a.free(s.y); a.free(s.gate_up); a.free(s.activation); a.free(s.logits);
        s.* = undefined;
    }
};
fn project(m: Matrix, input: []const u16, output: []u16) !void {
    try k.qmatvec(m.bits, m.weights, m.scales, m.biases, input, output, m.rows, m.cols);
}
fn addResidual(r: []f32, y: []const u16, norm: ?[]const f32, eps: f32) !void {
    if (r.len != y.len) return error.InvalidResidual;
    if (norm) |w| {
        if (w.len != r.len or r.len == 0) return error.InvalidResidual;
        var sum: f32 = 0;
        for (y) |bits| { const v = k.bf16ToF32(bits); sum = @mulAdd(f32, v, v, sum); }
        const inv = 1.0 / @sqrt(sum / @as(f32, @floatFromInt(y.len)) + eps);
        for (r, y, w) |*rv, bits, weight| {
            const n = k.bf16ToF32(k.f32ToBf16(k.bf16ToF32(bits) * inv));
            rv.* += k.bf16ToF32(k.f32ToBf16(weight * n));
        }
    } else for (r, y) |*rv, bits| rv.* += k.bf16ToF32(bits);
}
fn pick(logits: []const u16) u32 {
    var best: f32 = -std.math.inf(f32); var id: u32 = 0;
    for (logits, 0..) |bits, i| { const v = k.bf16ToF32(bits); if (v > best) { best = v; id = @intCast(i); } }
    return id;
}

/// Execute one incremental token. The loader supplies its BF16 embedding row, RoPE tables and state arrays.
pub fn forwardToken(m: *Model, s: *Scratch, embedding_bf16: []const u16) !u32 {
    if (m.position >= m.max_context) return error.ContextFull;
    if (embedding_bf16.len != m.hidden) return error.BadEmbeddingRow;
    for (embedding_bf16, s.residual) |v, *r| r.* = k.bf16ToF32(v);
    const qkv_rows = m.hidden + 2 * m.kv_heads * D + m.query_heads;
    for (m.layers) |*l| {
        try k.rmsNorm(s.residual, l.operator_norm, s.norm, 1, m.hidden, m.epsilon);
        try project(l.mix_in, s.norm, s.mix[0..l.mix_in.rows]);
        switch (l.kind) {
            .convolution => try k.lfm3Conv(s.mix[0 .. 3 * m.hidden], l.conv_kernel.?, l.conv_state.?, s.attention_output, m.hidden, 1, m.conv_taps),
            .full_attention, .sliding_attention => {
                const rope = if (l.kind == .sliding_attention) m.rope_sliding else m.rope_full;
                try k.lfm3Prep(s.mix[0..qkv_rows], rope, l.qk_norm orelse &.{}, s.q, l.k_cache.?, l.v_cache.?, s.gate,
                    m.query_heads, m.kv_heads, qkv_rows, 1, m.position, l.qk_norm != null, m.epsilon);
                try k.lfm3Attention(s.q, l.k_cache.?, l.v_cache.?, s.gate, s.attention_output,
                    m.query_heads, m.kv_heads, 1, m.position, if (l.kind == .sliding_attention) m.sliding_window else 0);
            },
        }
        try project(l.mix_out, s.attention_output, s.y);
        try addResidual(s.residual, s.y, l.post_operator_norm, m.epsilon);
        try k.rmsNorm(s.residual, l.ffn_norm, s.norm, 1, m.hidden, m.epsilon);
        try project(l.gate_up, s.norm, s.gate_up);
        try k.swiglu(s.gate_up[0..m.intermediate], s.gate_up[m.intermediate .. 2 * m.intermediate], s.activation);
        try project(l.down, s.activation, s.y);
        try addResidual(s.residual, s.y, l.post_ffn_norm, m.epsilon);
    }
    try k.rmsNorm(s.residual, m.final_norm, s.norm, 1, m.hidden, m.epsilon);
    try project(m.lm_head, s.norm, s.logits);
    m.position += 1;
    return pick(s.logits);
}

fn makeMatrix(a: std.mem.Allocator, rows: usize, cols: usize, seed: usize) !Matrix {
    const n = rows * cols; const raw = try a.alloc(u16, n);
    for (raw, 0..) |*v, i| v.* = k.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i + seed) % 31)) - 15)) * 0.00390625);
    const weights = try a.alloc(u8, n / 2); const groups = rows * (cols / k.group_size);
    const scales = try a.alloc(u16, groups); const biases = try a.alloc(u16, groups);
    try k.quantizeRows(4, raw, weights, scales, biases, rows, cols);
    return .{ .bits = 4, .rows = rows, .cols = cols, .weights = weights, .scales = scales, .biases = biases };
}
fn identityRope(a: std.mem.Allocator, ctx: usize) ![]f32 {
    const out = try a.alloc(f32, ctx * D);
    for (0..ctx) |p| for (0..D / 2) |i| { out[(p * D / 2 + i) * 2] = 1; out[(p * D / 2 + i) * 2 + 1] = 0; };
    return out;
}

test "synthetic LFM3 forward covers conv, full/sliding attention, sandwich norm and reset" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator); defer arena.deinit(); const a = arena.allocator();
    const h: usize = 128; const inter: usize = 128; const vocab: usize = 128; const ctx: usize = 4;
    const layers = try a.alloc(Layer, 3);
    for (layers, 0..) |*l, i| {
        const kind: LayerKind = if (i == 0) .convolution else if (i == 1) .full_attention else .sliding_attention;
        const op = try a.alloc(f32, h); const ff = try a.alloc(f32, h); @memset(op, 1); @memset(ff, 1);
        const convw = if (i == 0) try a.alloc(f32, h * 3) else null; const convs = if (i == 0) try a.alloc(f32, h * 2) else null;
        if (convw) |x| @memset(x, 0.01); if (convs) |x| @memset(x, 0);
        const qkn = if (i == 0) null else blk: { const x = try a.alloc(f32, 2 * D); @memset(x, 1); break :blk x; };
        const kc = if (i == 0) null else try a.alloc(u16, ctx * D); const vc = if (i == 0) null else try a.alloc(u16, ctx * D);
        if (kc) |x| @memset(x, 0); if (vc) |x| @memset(x, 0);
        const po = if (i == 1) try a.alloc(f32, h) else null; const pf = if (i == 2) try a.alloc(f32, h) else null;
        if (po) |x| @memset(x, 1); if (pf) |x| @memset(x, 1);
        const in_rows = if (i == 0) 3 * h else h + 2 * D + 1;
        l.* = .{ .kind = kind, .operator_norm = op, .ffn_norm = ff, .post_operator_norm = po, .post_ffn_norm = pf,
            .mix_in = try makeMatrix(a, in_rows, h, i + 1), .mix_out = try makeMatrix(a, h, h, i + 2),
            .gate_up = try makeMatrix(a, 2 * inter, h, i + 3), .down = try makeMatrix(a, h, inter, i + 4),
            .conv_kernel = convw, .conv_state = convs, .qk_norm = qkn, .k_cache = kc, .v_cache = vc };
    }
    const norm = try a.alloc(f32, h); @memset(norm, 1);
    var model = Model{ .hidden = h, .intermediate = inter, .vocabulary = vocab, .query_heads = 1, .kv_heads = 1,
        .max_context = ctx, .sliding_window = 2, .conv_taps = 3, .final_norm = norm,
        .lm_head = try makeMatrix(a, vocab, h, 99), .rope_full = try identityRope(a, ctx),
        .rope_sliding = try identityRope(a, ctx), .layers = layers };
    try model.validate(); var scratch = try Scratch.init(a, &model); defer scratch.deinit();
    const embedding = try a.alloc(u16, h); @memset(embedding, k.f32ToBf16(0.25));
    const first = try forwardToken(&model, &scratch, embedding); try std.testing.expect(first < vocab);
    const second = try forwardToken(&model, &scratch, embedding); try std.testing.expect(second < vocab);
    try std.testing.expectEqual(@as(usize, 2), model.position);
    model.reset(); const replay = try forwardToken(&model, &scratch, embedding);
    try std.testing.expectEqual(first, replay);
}

test "forward refuses malformed embedding and context overflow" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator); defer arena.deinit(); const a = arena.allocator();
    const h: usize = 128; const norm = try a.alloc(f32, h); @memset(norm, 1);
    const rope = try identityRope(a, 1); const layers = try a.alloc(Layer, 0);
    var model = Model{ .hidden = h, .intermediate = 128, .vocabulary = 128, .query_heads = 1, .kv_heads = 1,
        .max_context = 1, .final_norm = norm, .lm_head = try makeMatrix(a, 128, h, 1),
        .rope_full = rope, .rope_sliding = rope, .layers = layers };
    try model.validate(); var scratch = try Scratch.init(a, &model); defer scratch.deinit();
    try std.testing.expectError(error.BadEmbeddingRow, forwardToken(&model, &scratch, &.{}));
    const embedding = try a.alloc(u16, h); @memset(embedding, k.f32ToBf16(0.5));
    _ = try forwardToken(&model, &scratch, embedding);
    try std.testing.expectError(error.ContextFull, forwardToken(&model, &scratch, embedding));
}
