// Appended to the unmodified Sol shader so the direct loaders and reduction
// arithmetic come from the same implementation as its fused FFN kernels.
kernel void probe_projection(device const uchar *arena [[buffer(0)]],
                             constant MatrixDesc &matrix [[buffer(1)]],
                             constant uint2 &shape [[buffer(2)]],
                             device const uchar *codes [[buffer(3)]],
                             device const uchar *scales [[buffer(4)]],
                             device float *output [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x * simds_per_threadgroup + simd;
    if (row >= shape.x) return;

    const uint groups = shape.y / group_width;
    float sum = 0;
    for (uint base = 0; base < groups; base += blocks_per_simd) {
        const uint block = base + lane / lanes_per_block;
        const uint safe = min(block, groups - 1);
        const auto weight = load_weights(arena, matrix, row * groups + safe, lane);
        const auto input = load_activation(codes, scales, tg.y * groups + safe, lane);
        if (block < groups) sum += partial_dot(weight, input);
    }
    const float result = simd_sum(sum);
    if (lane == 0) output[tg.y * shape.x + row] = result;
}
