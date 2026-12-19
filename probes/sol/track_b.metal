#include <metal_stdlib>
#include "track_b_abi.h"

using namespace metal;
using namespace track_b;

namespace {

enum : uint {
    simds_per_threadgroup = 4,
    lanes_per_block = 4,
    values_per_lane = group_width / lanes_per_block,
    blocks_per_simd = group_width / lanes_per_block,
    corrected = 1u << 11
};

float bf16(float value) {
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return as_type<float>((bits & 0xffff0000u) | 0x00400000u);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

float e4_positive(uint code) {
    const uint exponent = code >> 3;
    const uint fraction = code & 7;
    if (exponent == 0) return float(fraction) * 0x1p-9f;
    return as_type<float>(((exponent + 120u) << 23) | (fraction << 20));
}

float e4(uint code) {
    if ((code & 127u) == 127u) return as_type<float>(0x7fc00000u);
    return as_type<float>(as_type<uint>(e4_positive(code & 127u)) | ((code & 128u) << 24));
}

uchar to_e4(float value) {
    const float magnitude = fabs(value);
    uint lo = 0, hi = 126;
    while (lo < hi) {
        const uint mid = (lo + hi) / 2;
        if (e4_positive(mid) < magnitude) lo = mid + 1;
        else hi = mid;
    }
    if (lo != 0) {
        const float lower = magnitude - e4_positive(lo - 1);
        const float upper = e4_positive(lo) - magnitude;
        if (lower < upper || (lower == upper && (lo & 1u))) --lo;
    }
    return uchar(lo | ((as_type<uint>(value) >> 24) & 128u));
}

int native_half(uint code) {
    const int magnitude = native_levels[code & 7u];
    return (code & 8u) ? -magnitude : magnitude;
}

int code_half(uint format, uint palette, uint code) {
    const uint magnitudes = (format == codebook2 || format == integer2) ? 2 : 4;
    const uint index = code & (magnitudes - 1);
    int magnitude = int(2 * index + 1);
    if (format == codebook2) magnitude = native_levels[palette2[palette][index]];
    if (format == codebook3) magnitude = native_levels[palette3[palette][index]];
    return (code & magnitudes) ? -magnitude : magnitude;
}

struct WeightChunk {
    float values[values_per_lane];
    int scale;
};

WeightChunk load_weights(device const uchar *arena, MatrixDesc matrix, uint group, uint lane) {
    const uint sublane = lane % lanes_per_block;
    const ushort leader = ushort(lane - sublane);
    const ushort start = ushort(sublane * values_per_lane);
    device const uint *words = reinterpret_cast<device const uint *>(arena + matrix.codes);
    WeightChunk result;
    // Codes, correction and scale each have at most one reader per datum.
    const uint scale = sublane == 0 ? uint(arena[matrix.scales + group]) : 0u;
    result.scale = int(simd_shuffle(scale, leader));
    if (matrix.format == native_fp4) {
        const uint nibbles = words[4 * group + sublane];
        for (ushort j = 0; j < values_per_lane; ++j)
            result.values[j] = float(native_half((nibbles >> (4 * j)) & 15u));
        return result;
    }

    const uint bits = (matrix.format == codebook2 || matrix.format == integer2) ? 2 : 3;
    const uint word = sublane < bits ? words[group * bits + sublane] : 0u;
    uint low = simd_shuffle(word, leader) >> start;
    uint mid = simd_shuffle(word, ushort(leader + 1)) >> start;
    uint high = bits == 3 ? simd_shuffle(word, ushort(leader + 2)) >> start : 0u;
    device const ushort *meta_words = reinterpret_cast<device const ushort *>(arena + matrix.corrections);
    const uint meta_word = matrix.corrections && sublane == 0 ? uint(meta_words[group]) : 0;
    const uint meta = simd_shuffle(meta_word, leader);
    for (ushort j = 0; j < values_per_lane; ++j) {
        const uint code = (low & 1u) | ((mid & 1u) << 1) | ((high & 1u) << 2);
        result.values[j] = float(code_half(matrix.format, meta & 3u, code));
        low >>= 1;
        mid >>= 1;
        high >>= 1;
    }
    const uint position = (meta >> 2) & 31u;
    if ((meta & corrected) && position / values_per_lane == sublane)
        result.values[position % values_per_lane] = float(native_half((meta >> 7) & 15u));
    return result;
}

struct ActivationChunk {
    float values[values_per_lane];
    int scale;
};

ActivationChunk load_activation(device const uchar *codes, device const uchar *scales,
                                uint group, uint lane) {
    const uint sublane = lane % lanes_per_block;
    const ushort leader = ushort(lane - sublane);
    device const uint2 *words = reinterpret_cast<device const uint2 *>(codes);
    const uint2 bytes = words[group * lanes_per_block + sublane];
    ActivationChunk result;
    for (ushort j = 0; j < 4; ++j) {
        result.values[j] = e4((bytes.x >> (8 * j)) & 255u);
        result.values[4 + j] = e4((bytes.y >> (8 * j)) & 255u);
    }
    const uint scale = sublane == 0 ? uint(scales[group]) : 0u;
    result.scale = int(simd_shuffle(scale, leader));
    return result;
}

float partial_dot(WeightChunk w, ActivationChunk x) {
    if (x.scale == 255) return as_type<float>(0x7fc00000u);
    float sum = 0;
    for (ushort j = 0; j < values_per_lane; ++j) sum = fma(w.values[j], x.values[j], sum);
    // Weights are in half units. Both scales are unsigned exponents with bias 127.
    return ldexp(sum, w.scale + x.scale - 255);
}

template <uint Width>
void gate_up(device const uchar *arena, ExpertDesc expert, device const Route *routes, Tile tile,
             Dimensions dims, uint row, device const uchar *codes, device const uchar *scales,
             device float *mid, uint lane) {
    float gate[Width] = {};
    float up[Width] = {};
    const uint groups = dims.hidden / group_width;
    for (uint base = 0; base < groups; base += blocks_per_simd) {
        const uint block = base + lane / lanes_per_block;
        // All lanes reach every shuffle even if K contains a partial SIMD tile.
        const uint safe = min(block, groups - 1);
        const auto w1 = load_weights(arena, expert.gate, row * groups + safe, lane);
        const auto w3 = load_weights(arena, expert.up, row * groups + safe, lane);
        for (uint i = 0; i < Width && i < tile.count; ++i) {
            const uint group = routes[tile.first_route + i].input_row * groups + safe;
            const auto x = load_activation(codes, scales, group, lane);
            if (block < groups) {
                gate[i] += partial_dot(w1, x);
                up[i] += partial_dot(w3, x);
            }
        }
    }
    for (uint i = 0; i < Width && i < tile.count; ++i) {
        const float g = bf16(simd_sum(gate[i]));
        const float u = bf16(simd_sum(up[i]));
        if (lane == 0) {
            const uint route = tile.first_route + i;
            float result = as_type<float>(0x7fc00000u);
            if (isfinite(g) && isfinite(u)) {
                const float v = min(g, 10.0f);
                const float sigmoid = 1.0f / (1.0f + exp(-v));
                result = bf16(routes[route].weight * ((v * sigmoid) * clamp(u, -10.0f, 10.0f)));
            }
            mid[route * dims.intermediate + row] = result;
        }
    }
}

template <uint Width>
void down(device const uchar *arena, MatrixDesc matrix, Tile tile, Dimensions dims, uint row,
          device const uchar *codes, device const uchar *scales, device float *output, uint lane) {
    float sum[Width] = {};
    const uint groups = dims.intermediate / group_width;
    for (uint base = 0; base < groups; base += blocks_per_simd) {
        const uint block = base + lane / lanes_per_block;
        const uint safe = min(block, groups - 1);
        const auto weight = load_weights(arena, matrix, row * groups + safe, lane);
        for (uint i = 0; i < Width && i < tile.count; ++i) {
            const auto x = load_activation(codes, scales, (tile.first_route + i) * groups + safe, lane);
            if (block < groups) sum[i] += partial_dot(weight, x);
        }
    }
    for (uint i = 0; i < Width && i < tile.count; ++i) {
        const float result = bf16(simd_sum(sum[i]));
        if (lane == 0) output[(tile.first_route + i) * dims.hidden + row] = result;
    }
}

}  // namespace

kernel void track_b_gate_up(device const uchar *arena [[buffer(0)]],
                            device const ExpertDesc *experts [[buffer(1)]],
                            device const Route *routes [[buffer(2)]],
                            device const Tile *tiles [[buffer(3)]],
                            constant Dimensions &dims [[buffer(4)]],
                            device const uchar *codes [[buffer(5)]],
                            device const uchar *scales [[buffer(6)]],
                            device float *mid [[buffer(7)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x * simds_per_threadgroup + simd;
    if (row >= dims.intermediate) return;
    const Tile tile = tiles[tg.y];
    const ExpertDesc expert = experts[routes[tile.first_route].expert_slot];
    if (tile.count == 1) gate_up<1>(arena, expert, routes, tile, dims, row, codes, scales, mid, lane);
    else gate_up<max_tile_rows>(arena, expert, routes, tile, dims, row, codes, scales, mid, lane);
}

kernel void track_b_quantize_mid(device const float *mid [[buffer(0)]],
                                device uchar *codes [[buffer(1)]],
                                device uchar *scales [[buffer(2)]],
                                constant uint &total_groups [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint group = tg.x * simds_per_threadgroup + simd;
    if (group >= total_groups) return;
    const uint index = group * group_width + lane;
    const float value = mid[index];
    if (!simd_all(isfinite(value))) {
        if (lane == 0) scales[group] = 255;
        codes[index] = 0;
        return;
    }
    const float maximum = simd_max(fabs(value));
    const uint bits = as_type<uint>(max(maximum, 1e-4f) * (1.0f / 448.0f));
    const uint exponent = (bits >> 23) + ((bits & 0x007fffffu) != 0);
    if (lane == 0) scales[group] = uchar(exponent);
    codes[index] = to_e4(ldexp(value, 127 - int(exponent)));
}

kernel void track_b_down(device const uchar *arena [[buffer(0)]],
                         device const ExpertDesc *experts [[buffer(1)]],
                         device const Route *routes [[buffer(2)]],
                         device const Tile *tiles [[buffer(3)]],
                         constant Dimensions &dims [[buffer(4)]],
                         device const uchar *codes [[buffer(5)]],
                         device const uchar *scales [[buffer(6)]],
                         device float *output [[buffer(7)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x * simds_per_threadgroup + simd;
    if (row >= dims.hidden) return;
    const Tile tile = tiles[tg.y];
    const MatrixDesc matrix = experts[routes[tile.first_route].expert_slot].down;
    if (tile.count == 1) down<1>(arena, matrix, tile, dims, row, codes, scales, output, lane);
    else down<max_tile_rows>(arena, matrix, tile, dims, row, codes, scales, output, lane);
}
