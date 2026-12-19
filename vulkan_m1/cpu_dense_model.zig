//! Assemble the admitted LFM3 text decoder from mapped Safetensors tensors for Raphael's CPU path.
//! The caller owns the Checkpoint and must keep it mapped until ModelOwner.deinit().
const std = @import("std");
const cpu = @import("cpu_forward");
const adapter = @import("cpu_dense_weights");
const budget = @import("cpu_memory_budget");
const st = @import("safetensors");
const lfm = @import("lfm3_config");

const Allocator = std.mem.Allocator;

pub const ModelOwner = struct {
    arena: std.heap.ArenaAllocator,
    model: cpu.Model,
    scratch: cpu.Scratch,
    estimate: budget.Estimate,

    /// Build all 24 text layers after validating the complete tensor manifest and admitting peak memory.
    /// available_bytes must be a fresh MemAvailable snapshot supplied by the caller.
    pub fn init(
        gpa: Allocator,
        checkpoint: *st.Checkpoint,
        config: *const lfm.Config,
        context_tokens: usize,
        available_bytes: u64,
        system_reserve_bytes: u64,
    ) !ModelOwner {
        if (config.kind != .text) return error.UnsupportedModelKind;
        if (context_tokens == 0 or context_tokens > config.context) return error.InvalidContext;
        if (config.scheme != .mlx_affine or config.quant.modules.count() != 0 or
            config.quant.global.group != 64 or (config.quant.global.bits != 4 and config.quant.global.bits != 8))
            return error.UnsupportedQuantization;

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        // Detect the two checkpoint namespaces used by LFM3 text exports. The mapped
        // Safetensors parser has already checked each tensor's byte range and shape product.
        const bare = checkpoint.getOptional("model.embed_tokens.weight") != null;
        const wrapped = checkpoint.getOptional("language_model.model.embed_tokens.weight") != null;
        if (bare == wrapped) return error.InvalidTensorNamespace;
        const namespace: []const u8 = if (bare) "model." else "language_model.model.";

        const converted_elements = convertedElements();
        const converted_bytes = std.math.mul(u64, converted_elements, 4) catch return error.SizeOverflow;
        const resident = std.math.add(u64, @intCast(checkpointBytes(checkpoint)), converted_bytes) catch return error.SizeOverflow;
        const scratch_bytes = try scratchBytes(context_tokens);
        const estimate = try budget.estimate(.{
            .resident_weights_bytes = resident,
            .context_tokens = @intCast(context_tokens),
            .available_bytes = available_bytes,
            .system_reserve_bytes = system_reserve_bytes,
            .scratch_bytes = scratch_bytes,
            .load_temporary_bytes = 0,
            .layout = .{
                .full_attention_layers = @intCast(lfm.count(.full_attention)),
                .sliding_attention_layers = @intCast(lfm.count(.sliding_attention)),
                .convolution_layers = @intCast(lfm.count(.conv)),
                .kv_heads = lfm.kv_heads,
                .head_dim = lfm.head_dim,
                .hidden = lfm.hidden,
                .conv_taps = lfm.conv_taps,
                .sliding_window = lfm.sliding_window,
                .vocabulary = lfm.vocab,
            },
        });
        if (!estimate.fits) return error.InsufficientMemoryBudget;

        const embed_prefix = try std.fmt.allocPrint(a, "{s}embed_tokens", .{namespace});
        const embedding = try matrix(a, checkpoint, config, embed_prefix, lfm.vocab, lfm.hidden);
        const final_norm = try bf16(a, checkpoint, namespace, "embedding_norm.weight", lfm.hidden);

        const layers = try a.alloc(cpu.Layer, lfm.layers);
        for (layers, config.layer_types, 0..) |*layer, kind, index| {
            const prefix = try std.fmt.allocPrint(a, "{s}layers.{d}.", .{ namespace, index });
            const operator_norm = try bf16(a, checkpoint, prefix, "operator_norm.weight", lfm.hidden);
            const ffn_norm = try bf16(a, checkpoint, prefix, "ffn_norm.weight", lfm.hidden);
            const post_operator_norm = try bf16(a, checkpoint, prefix, "post_operator_norm.weight", lfm.hidden);
            const post_ffn_norm = try bf16(a, checkpoint, prefix, "post_ffn_norm.weight", lfm.hidden);

            const w1 = try matrix(a, checkpoint, config, try join(a, prefix, "feed_forward.w1"), lfm.intermediate, lfm.hidden);
            const w3 = try matrix(a, checkpoint, config, try join(a, prefix, "feed_forward.w3"), lfm.intermediate, lfm.hidden);
            const w2 = try matrix(a, checkpoint, config, try join(a, prefix, "feed_forward.w2"), lfm.hidden, lfm.intermediate);
            const gate_parts = [_]cpu.Matrix{ w1, w3 };
            const gate_up = try adapter.projection(&gate_parts);

            switch (kind) {
                .conv => {
                    const conv_in = try matrix(a, checkpoint, config, try join(a, prefix, "conv.in_proj"), 3 * lfm.hidden, lfm.hidden);
                    const conv_out = try matrix(a, checkpoint, config, try join(a, prefix, "conv.out_proj"), lfm.hidden, lfm.hidden);
                    const kernel = try bf16(a, checkpoint, prefix, "conv.conv.weight", lfm.hidden * lfm.conv_taps);
                    const state = try a.alloc(f32, lfm.hidden * (lfm.conv_taps - 1));
                    @memset(state, 0);
                    layer.* = .{
                        .kind = .convolution,
                        .operator_norm = operator_norm,
                        .ffn_norm = ffn_norm,
                        .post_operator_norm = post_operator_norm,
                        .post_ffn_norm = post_ffn_norm,
                        .mix_in = cpu.Projection.single(conv_in),
                        .mix_out = cpu.Projection.single(conv_out),
                        .gate_up = gate_up,
                        .down = cpu.Projection.single(w2),
                        .conv_kernel = kernel,
                        .conv_state = state,
                    };
                },
                .full_attention, .sliding_attention => {
                    const q_rows = lfm.query_heads * lfm.head_dim;
                    const kv_rows = lfm.kv_heads * lfm.head_dim;
                    const q = try matrix(a, checkpoint, config, try join(a, prefix, "self_attn.q_proj"), q_rows, lfm.hidden);
                    const k = try matrix(a, checkpoint, config, try join(a, prefix, "self_attn.k_proj"), kv_rows, lfm.hidden);
                    const v = try matrix(a, checkpoint, config, try join(a, prefix, "self_attn.v_proj"), kv_rows, lfm.hidden);
                    const gate = try matrix(a, checkpoint, config, try join(a, prefix, "self_attn.gate_proj"), lfm.query_heads, lfm.hidden);
                    const mix_parts = [_]cpu.Matrix{ q, k, v, gate };
                    const mix_in = try adapter.projection(&mix_parts);
                    const mix_out = try matrix(a, checkpoint, config, try join(a, prefix, "self_attn.o_proj"), lfm.hidden, q_rows);
                    const q_norm = try bf16(a, checkpoint, prefix, "self_attn.q_norm.weight", lfm.head_dim);
                    const k_norm = try bf16(a, checkpoint, prefix, "self_attn.k_norm.weight", lfm.head_dim);
                    const qk_norm = try a.alloc(f32, 2 * lfm.head_dim);
                    @memcpy(qk_norm[0..lfm.head_dim], q_norm);
                    @memcpy(qk_norm[lfm.head_dim..], k_norm);
                    const cache_elems = std.math.mul(usize, context_tokens, lfm.kv_heads * lfm.head_dim) catch return error.SizeOverflow;
                    const k_cache = try a.alloc(u16, cache_elems);
                    const v_cache = try a.alloc(u16, cache_elems);
                    @memset(k_cache, 0);
                    @memset(v_cache, 0);
                    layer.* = .{
                        .kind = if (kind == .sliding_attention) .sliding_attention else .full_attention,
                        .operator_norm = operator_norm,
                        .ffn_norm = ffn_norm,
                        .post_operator_norm = post_operator_norm,
                        .post_ffn_norm = post_ffn_norm,
                        .mix_in = mix_in,
                        .mix_out = cpu.Projection.single(mix_out),
                        .gate_up = gate_up,
                        .down = cpu.Projection.single(w2),
                        .qk_norm = qk_norm,
                        .k_cache = k_cache,
                        .v_cache = v_cache,
                    };
                },
            }
        }

        const rope_full = try ropeTable(a, context_tokens, config.full_rotary);
        const rope_sliding = try ropeTable(a, context_tokens, config.sliding_rotary);
        var model = cpu.Model{
            .hidden = lfm.hidden,
            .intermediate = lfm.intermediate,
            .vocabulary = lfm.vocab,
            .query_heads = lfm.query_heads,
            .kv_heads = lfm.kv_heads,
            .max_context = context_tokens,
            .sliding_window = lfm.sliding_window,
            .conv_taps = lfm.conv_taps,
            .epsilon = lfm.eps,
            .final_norm = final_norm,
            .lm_head = embedding,
            .rope_full = rope_full,
            .rope_sliding = rope_sliding,
            .layers = layers,
        };
        try model.validate();
        const scratch = try cpu.Scratch.init(a, &model);
        return .{ .arena = arena, .model = model, .scratch = scratch, .estimate = estimate };
    }

    pub fn deinit(self: *ModelOwner) void {
        self.scratch.deinit();
        self.arena.deinit();
        self.* = undefined;
    }
};


fn checkpointBytes(checkpoint: *const st.Checkpoint) usize {
    var total: usize = 0;
    var it = checkpoint.tensors.valueIterator();
    while (it.next()) |tensor| total += tensor.bytes.len;
    return total;
}

fn join(a: Allocator, prefix: []const u8, suffix: []const u8) ![]const u8 {
    return std.mem.concat(a, u8, &.{ prefix, suffix });
}

fn matrix(
    a: Allocator,
    checkpoint: *st.Checkpoint,
    config: *const lfm.Config,
    name: []const u8,
    rows: usize,
    cols: usize,
) !cpu.Matrix {
    const width = try config.width(name);
    if (width.group != 64 or (width.bits != 4 and width.bits != 8)) return error.UnsupportedQuantization;
    const weight = try std.fmt.allocPrint(a, "{s}.weight", .{name});
    const scales = try std.fmt.allocPrint(a, "{s}.scales", .{name});
    const biases = try std.fmt.allocPrint(a, "{s}.biases", .{name});
    return adapter.matrixFromCheckpoint(checkpoint, weight, scales, biases, rows, cols, width.bits);
}

fn bf16(a: Allocator, checkpoint: *st.Checkpoint, prefix: []const u8, suffix: []const u8, elements: usize) ![]f32 {
    const name = try join(a, prefix, suffix);
    return adapter.bf16WeightsFromCheckpoint(a, checkpoint, name, elements);
}

fn convertedElements() u64 {
    // embedding norm + four sandwich norms per layer + q/k norms on 11 attention layers + 13 conv kernels.
    return lfm.hidden * (1 + 4 * lfm.layers + lfm.count(.conv) * lfm.conv_taps) +
        2 * lfm.head_dim * (lfm.count(.full_attention) + lfm.count(.sliding_attention));
}

fn scratchBytes(context: usize) !u64 {
    const qkv_rows = lfm.hidden + 2 * lfm.kv_heads * lfm.head_dim + lfm.query_heads;
    const mix_len = @max(@max(3 * lfm.hidden, qkv_rows), 2 * lfm.intermediate);
    var bytes: u64 = 0;
    const parts = [_]u64{
        lfm.hidden * 4, lfm.hidden * 2, mix_len * 2, lfm.hidden * 4,
        lfm.query_heads * 2, lfm.hidden * 2, lfm.hidden * 2,
        2 * lfm.intermediate * 2, lfm.intermediate * 2, lfm.vocab * 2,
        2 * context * lfm.head_dim * 4, // full and sliding RoPE tables
        64 * 1024, // layer descriptors, allocator bookkeeping and alignment slack
    };
    for (parts) |part| bytes = std.math.add(u64, bytes, part) catch return error.SizeOverflow;
    return bytes;
}

fn ropeTable(a: Allocator, context: usize, rotary: lfm.Rotary) ![]f32 {
    const len = std.math.mul(usize, context, lfm.head_dim) catch return error.SizeOverflow;
    const table = try a.alloc(f32, len);
    const inverse = rotary.inverseFrequencies();
    for (0..context) |position| {
        for (inverse, 0..) |frequency, pair| {
            const angle = @as(f32, @floatFromInt(position)) * frequency;
            table[position * lfm.head_dim + pair * 2] = @cos(angle);
            table[position * lfm.head_dim + pair * 2 + 1] = @sin(angle);
        }
    }
    return table;
}

test "Raphael LFM3 loader memory envelope includes converted BF16, scratch and both RoPE tables" {
    const expected = convertedElements();
    try std.testing.expectEqual(@as(u64,
        lfm.hidden * (1 + 4 * 24 + 13 * 7) + 2 * 128 * 11,
    ), expected);
    const bytes = try scratchBytes(2048);
    try std.testing.expect(bytes > 2 * 2048 * lfm.head_dim * 4);
}

test "Raphael LFM3 RoPE table stores interleaved cosine and sine pairs" {
    const a = std.testing.allocator;
    const table = try ropeTable(a, 2, .{ .theta = 1e6, .partial = 0.5 });
    defer a.free(table);
    try std.testing.expectEqual(@as(usize, 2 * lfm.head_dim), table.len);
    try std.testing.expectEqual(@as(f32, 1), table[0]);
    try std.testing.expectEqual(@as(f32, 0), table[1]);
    try std.testing.expect(table[lfm.head_dim] != 1 or table[lfm.head_dim + 1] != 0);
}


test "Raphael LFM3 model owner rejects unsupported kind, context and quantization before tensor access" {
    const a = std.testing.allocator;
    var checkpoint = st.Checkpoint{ .a = a };
    defer checkpoint.close();

    var vision = lfm.Config{
        .arena = std.heap.ArenaAllocator.init(a),
        .kind = .vision_language,
        .context = 2048,
        .quant = .{ .global = .{ .bits = 4, .group = 64 } },
    };
    defer vision.deinit();
    try std.testing.expectError(
        error.UnsupportedModelKind,
        ModelOwner.init(a, &checkpoint, &vision, 128, 8 << 30, 1 << 30),
    );

    var invalid_context = lfm.Config{
        .arena = std.heap.ArenaAllocator.init(a),
        .kind = .text,
        .context = 2048,
        .quant = .{ .global = .{ .bits = 4, .group = 64 } },
    };
    defer invalid_context.deinit();
    try std.testing.expectError(
        error.InvalidContext,
        ModelOwner.init(a, &checkpoint, &invalid_context, 0, 8 << 30, 1 << 30),
    );

    var unsupported_quant = lfm.Config{
        .arena = std.heap.ArenaAllocator.init(a),
        .kind = .text,
        .context = 2048,
        .quant = .{ .global = .{ .bits = 3, .group = 64 } },
    };
    defer unsupported_quant.deinit();
    try std.testing.expectError(
        error.UnsupportedQuantization,
        ModelOwner.init(a, &checkpoint, &unsupported_quant, 128, 8 << 30, 1 << 30),
    );

    var module_quant = lfm.Config{
        .arena = std.heap.ArenaAllocator.init(a),
        .kind = .text,
        .context = 2048,
        .quant = .{ .global = .{ .bits = 4, .group = 64 } },
    };
    defer module_quant.deinit();
    try module_quant.quant.modules.put(
        module_quant.arena.allocator(),
        "layers.0.feed_forward.w1",
        .{ .bits = 8, .group = 64 },
    );
    try std.testing.expectError(
        error.UnsupportedQuantization,
        ModelOwner.init(a, &checkpoint, &module_quant, 128, 8 << 30, 1 << 30),
    );
}

test "Raphael LFM3 model owner refuses missing and ambiguous tensor namespaces" {
    const a = std.testing.allocator;
    var config = lfm.Config{
        .arena = std.heap.ArenaAllocator.init(a),
        .kind = .text,
        .context = 2048,
        .quant = .{ .global = .{ .bits = 4, .group = 64 } },
    };
    defer config.deinit();

    var missing = st.Checkpoint{ .a = a };
    defer missing.close();
    try std.testing.expectError(
        error.InvalidTensorNamespace,
        ModelOwner.init(a, &missing, &config, 128, 8 << 30, 1 << 30),
    );

    var ambiguous = st.Checkpoint{ .a = a };
    defer ambiguous.close();
    try ambiguous.tensors.put(a, try a.dupe(u8, "model.embed_tokens.weight"), .{
        .bytes = &.{},
        .dtype = .bf16,
    });
    try ambiguous.tensors.put(a, try a.dupe(u8, "language_model.model.embed_tokens.weight"), .{
        .bytes = &.{},
        .dtype = .bf16,
    });
    try std.testing.expectError(
        error.InvalidTensorNamespace,
        ModelOwner.init(a, &ambiguous, &config, 128, 8 << 30, 1 << 30),
    );
}

test "Raphael LFM3 model owner performs memory refusal before tensor materialization" {
    const a = std.testing.allocator;
    var config = lfm.Config{
        .arena = std.heap.ArenaAllocator.init(a),
        .kind = .text,
        .context = 2048,
        .quant = .{ .global = .{ .bits = 4, .group = 64 } },
    };
    defer config.deinit();

    var checkpoint = st.Checkpoint{ .a = a };
    defer checkpoint.close();
    try checkpoint.tensors.put(a, try a.dupe(u8, "model.embed_tokens.weight"), .{
        .bytes = &.{},
        .dtype = .bf16,
    });

    // The empty tensor payload makes any adapter access fail; admission must refuse first.
    try std.testing.expectError(
        error.InsufficientMemoryBudget,
        ModelOwner.init(a, &checkpoint, &config, 128, 1, 0),
    );
}
