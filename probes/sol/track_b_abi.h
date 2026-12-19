#ifndef WARPGRID_TRACK_B_ABI_H
#define WARPGRID_TRACK_B_ABI_H

#ifdef __METAL_VERSION__
using TrackBWord = uint;
#else
#include <cstdint>
using TrackBWord = std::uint32_t;
#endif

namespace track_b {

enum : TrackBWord {
    group_width = 32,
    max_tile_rows = 4,
    codebook2 = 1,
    codebook3 = 2,
    native_fp4 = 3,
    integer2 = 4,
    integer3 = 5
};

// Nibbles address native E2M1 values in half units. Palette order is the
// historical probe order, also used for deterministic encoder ties.
#ifdef __METAL_VERSION__
#define TRACK_B_TABLE constant
#else
#define TRACK_B_TABLE inline constexpr
#endif
TRACK_B_TABLE int native_levels[8] = {0, 1, 2, 3, 4, 6, 8, 12};
TRACK_B_TABLE unsigned char palette2[4][2] = {{1, 4}, {2, 5}, {2, 6}, {3, 7}};
TRACK_B_TABLE unsigned char palette3[4][4] = {
    {0, 2, 4, 6}, {1, 3, 5, 7}, {1, 3, 4, 6}, {0, 3, 5, 7}
};
#undef TRACK_B_TABLE

struct MatrixDesc {
    TrackBWord codes, corrections, scales;  // Byte offsets in the GPU arena.
    TrackBWord format;
};

struct ExpertDesc {
    MatrixDesc gate, up, down;
};

struct Route {
    TrackBWord expert_slot, input_row;
    float weight;
};

struct Tile {
    TrackBWord first_route, count;
};

struct Dimensions {
    TrackBWord hidden, intermediate;
};

}  // namespace track_b

#endif  // WARPGRID_TRACK_B_ABI_H
