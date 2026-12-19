#include "track_b.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <utility>

namespace track_b {
namespace {

constexpr std::uint32_t header_size = 64;
constexpr std::array<Byte, 8> magic{'W', 'G', '1', '2', '1', '4', 'B', 0};
constexpr unsigned correction_present = 1u << 11;
constexpr float inverse_fp8_max = 1.0f / 448.0f;

void require(bool ok, const char *message) {
    if (!ok) throw std::invalid_argument(message);
}

std::uint32_t get(const Byte *bytes, unsigned size) {
    std::uint32_t value = 0;
    for (unsigned i = 0; i < size; ++i) value |= std::uint32_t(bytes[i]) << (8 * i);
    return value;
}

void put(Byte *bytes, std::uint32_t value, unsigned size) {
    for (unsigned i = 0; i < size; ++i) bytes[i] = static_cast<Byte>(value >> (8 * i));
}

std::uint32_t crc32c(std::span<const Byte> bytes) {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> table{};
        for (unsigned i = 0; i < table.size(); ++i) {
            std::uint32_t value = i;
            for (unsigned j = 0; j < 8; ++j)
                value = (value >> 1) ^ ((value & 1) ? 0x82f63b78u : 0);
            table[i] = value;
        }
        return table;
    }();
    std::uint32_t crc = ~0u;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const unsigned byte = i >= 48 && i < 52 ? 0 : bytes[i];
        crc = table[(crc ^ byte) & 255] ^ (crc >> 8);
    }
    return ~crc;
}

bool codebook(Format format) {
    return format == Format::Codebook2 || format == Format::Codebook3;
}

unsigned bit_width(Format format) {
    switch (format) {
        case Format::Codebook2:
        case Format::Int2: return 2;
        case Format::Codebook3:
        case Format::Int3: return 3;
        case Format::Native: return 4;
    }
    throw std::invalid_argument("unknown matrix format");
}

struct Layout {
    std::uint32_t groups, corrections, scales, size;
};

Layout layout(std::uint32_t rows, std::uint32_t cols, Format format) {
    require(rows && rows <= max_dimension && cols && cols <= max_dimension &&
                cols % group_width == 0 && std::uint64_t(rows) * cols <= max_weights,
            "invalid matrix dimensions");
    const std::uint32_t groups = rows * (cols / group_width);
    const std::uint32_t code_end = header_size + groups * 4 * bit_width(format);
    const std::uint32_t scales = code_end + (codebook(format) ? 2 * groups : 0);
    return {groups, codebook(format) ? code_end : 0, scales, scales + groups};
}

void validate_identity(Identity id) {
    require(id.layer < 40 && id.expert < 384 &&
                (id.role == Role::W1 || id.role == Role::W2 || id.role == Role::W3),
            "invalid routed tensor identity");
}

Identity read_identity(const Byte *bytes) {
    return {static_cast<std::uint16_t>(get(bytes + 16, 2)),
            static_cast<std::uint16_t>(get(bytes + 18, 2)), static_cast<Role>(bytes[13])};
}

Layout read_header(std::span<const Byte> header) {
    require(header.size() >= header_size, "short matrix header");
    const Byte *bytes = header.data();
    require(std::equal(magic.begin(), magic.end(), bytes) && get(bytes + 8, 2) == 1 &&
                get(bytes + 10, 2) == header_size, "unknown matrix magic or version");
    const Format format = static_cast<Format>(bytes[12]);
    const Layout shape = layout(get(bytes + 20, 4), get(bytes + 24, 4), format);
    validate_identity(read_identity(bytes));
    require(bytes[14] <= 1 && (!bytes[14] || codebook(format)) && bytes[15] == group_width &&
                std::all_of(bytes + 52, bytes + header_size, [](Byte v) { return v == 0; }),
            "invalid matrix flags, group size or reserved bytes");
    require(get(bytes + 28, 4) == shape.groups && get(bytes + 32, 4) == header_size &&
                get(bytes + 36, 4) == shape.corrections && get(bytes + 40, 4) == shape.scales &&
                get(bytes + 44, 4) == shape.size, "noncanonical matrix layout");
    return shape;
}

int native_half(unsigned nibble) {
    const int magnitude = native_levels[nibble & 7];
    return (nibble & 8) ? -magnitude : magnitude;
}

int quant_half(Format format, unsigned palette, unsigned code) {
    const unsigned magnitudes = (format == Format::Codebook2 || format == Format::Int2) ? 2 : 4;
    const unsigned index = code & (magnitudes - 1);
    int magnitude = 2 * static_cast<int>(index) + 1;
    if (format == Format::Codebook2) magnitude = native_levels[palette2[palette][index]];
    if (format == Format::Codebook3) magnitude = native_levels[palette3[palette][index]];
    return (code & magnitudes) ? -magnitude : magnitude;
}

using Nibbles = std::array<Byte, group_width>;

struct Choice {
    Byte code;
    int squared_error;
};

using CodeChoices = std::array<std::array<Choice, 16>, 4>;

CodeChoices code_choices(Format format) {
    CodeChoices choices{};
    for (unsigned palette = 0; palette < choices.size(); ++palette) {
        for (unsigned nibble = 0; nibble < 16; ++nibble) {
            Choice best{0, std::numeric_limits<int>::max()};
            for (unsigned c = 0; c < (1u << (bit_width(format) - 1)); ++c) {
                const unsigned code = c | ((nibble >> 3) << (bit_width(format) - 1));
                const int delta = native_half(nibble) - quant_half(format, palette, code);
                if (delta * delta < best.squared_error) best = {static_cast<Byte>(code), delta * delta};
            }
            choices[palette][nibble] = best;
        }
    }
    return choices;
}

unsigned choose_palette(const CodeChoices &choices, const Nibbles &nibbles,
                        bool correct, Nibbles &indices) {
    int best_error = std::numeric_limits<int>::max();
    unsigned best_meta = 0;
    for (unsigned palette = 0; palette < choices.size(); ++palette) {
        int loss = 0, worst = 0;
        unsigned worst_index = 0;
        for (unsigned j = 0; j < group_width; ++j) {
            const int error = choices[palette][nibbles[j]].squared_error;
            loss += error;
            if (error > worst) {
                worst = error;
                worst_index = j;
            }
        }
        if (correct) loss -= worst;
        if (loss >= best_error) continue;
        best_error = loss;
        best_meta = palette;
        if (correct && worst)
            best_meta |= correction_present | (worst_index << 2) | (unsigned(nibbles[worst_index]) << 7);
    }
    for (unsigned j = 0; j < group_width; ++j)
        indices[j] = choices[best_meta & 3][nibbles[j]].code;
    return best_meta;
}

constexpr std::array<int, 5> integer_shifts{0, -1, 1, -2, 2};
using IntegerChoices = std::array<std::array<Choice, 16>, integer_shifts.size()>;

IntegerChoices integer_choices(Format format) {
    // Errors are in units of 1/8 of the source normalized value, so each
    // candidate shift has exact integer scoring.
    IntegerChoices result{};
    const unsigned magnitudes = 1u << (bit_width(format) - 1);
    for (unsigned i = 0; i < integer_shifts.size(); ++i) {
        const int step = 1 << (integer_shifts[i] + 2);
        for (unsigned nibble = 0; nibble < 16; ++nibble) {
            auto &best = result[i][nibble];
            best.squared_error = std::numeric_limits<int>::max();
            for (unsigned c = 0; c < magnitudes; ++c) {
                const unsigned code = c | ((nibble & 8) ? magnitudes : 0);
                const int delta = 4 * native_half(nibble) - step * quant_half(format, 0, code);
                if (delta * delta < best.squared_error) best = {static_cast<Byte>(code), delta * delta};
            }
        }
    }
    return result;
}

Byte fit_integer(const IntegerChoices &table, const Nibbles &nibbles, Byte scale, Nibbles &indices) {
    int best_error = std::numeric_limits<int>::max();
    unsigned selected = 0;
    for (unsigned i = 0; i < integer_shifts.size(); ++i) {
        const int exponent = int(scale) + integer_shifts[i];
        if (exponent < 0 || exponent > 254) continue;
        int loss = 0;
        for (const Byte nibble : nibbles) loss += table[i][nibble].squared_error;
        if (loss < best_error) {
            best_error = loss;
            selected = i;
        }
    }
    for (unsigned j = 0; j < group_width; ++j) indices[j] = table[selected][nibbles[j]].code;
    return static_cast<Byte>(int(scale) + integer_shifts[selected]);
}

void write_planes(Byte *dest, const Nibbles &indices, unsigned bits) {
    for (unsigned p = 0; p < bits; ++p) {
        std::uint32_t plane = 0;
        for (unsigned j = 0; j < group_width; ++j)
            plane |= ((std::uint32_t(indices[j]) >> p) & 1) << j;
        put(dest + 4 * p, plane, 4);
    }
}

std::size_t activation_size(std::uint32_t rows, std::uint32_t cols) {
    require(rows && rows <= max_input_rows && cols && cols <= max_dimension &&
                cols % group_width == 0, "invalid activation dimensions");
    return std::size_t(rows) * cols;
}

float e4_positive(unsigned code) {
    const int exp = int(code >> 3);
    const int man = int(code & 7);
    return std::ldexp(static_cast<float>(exp ? 8 + man : man), exp ? exp - 10 : -9);
}

const auto fp8_table = [] {
    std::array<float, 127> table{};
    for (unsigned i = 0; i < table.size(); ++i) table[i] = e4_positive(i);
    return table;
}();

bool fp8_finite(Byte code) { return (code & 127) != 127; }

unsigned activation_exponent(float absolute_max) {
    const float normalized = std::max(absolute_max, 1e-4f) * inverse_fp8_max;
    const auto bits = std::bit_cast<std::uint32_t>(normalized);
    return (bits >> 23) + ((bits & 0x007fffffu) != 0);
}

void check_dot(const Matrix &matrix, std::uint32_t row, const Activation &x,
               std::uint32_t input_row) {
    require(row < matrix.rows() && input_row < x.rows() && matrix.cols() == x.cols(),
            "dot shape or row out of bounds");
}

int correction_delta(unsigned meta, int base) {
    return native_half((meta >> 7) & 15) - base;
}

}  // namespace

Matrix Matrix::parse(std::vector<Byte> file) {
    const Layout shape = read_header(file);
    require(file.size() == shape.size, "matrix file length mismatch");
    require(get(file.data() + 48, 4) == crc32c(file), "matrix CRC32C mismatch");
    if (shape.corrections) {
        for (std::uint32_t i = 0; i < shape.groups; ++i) {
            const unsigned meta = get(file.data() + shape.corrections + 2 * i, 2);
            require(meta < (1u << 12) &&
                        ((meta & correction_present) ? file[14] == 1 : (meta >> 2) == 0),
                    "invalid codebook correction");
        }
    }
    require(std::find(file.begin() + shape.scales, file.end(), Byte{255}) == file.end(),
            "invalid E8M0 weight scale");
    Matrix result;
    result.id_ = read_identity(file.data());
    result.format_ = static_cast<Format>(file[12]);
    result.rows_ = get(file.data() + 20, 4);
    result.cols_ = get(file.data() + 24, 4);
    result.corrections_ = shape.corrections;
    result.scales_ = shape.scales;
    result.file_ = std::move(file);
    return result;
}

Matrix Matrix::read(std::istream &input) {
    std::array<Byte, header_size> header;
    require(bool(input.read(reinterpret_cast<char *>(header.data()), header.size())), "short matrix header");
    const Layout shape = read_header(header);
    std::vector<Byte> file(shape.size);
    std::copy(header.begin(), header.end(), file.begin());
    require(bool(input.read(reinterpret_cast<char *>(file.data() + header_size), shape.size - header_size)),
            "short matrix payload");
    require(input.peek() == std::char_traits<char>::eof() && input.eof() && !input.bad(),
            "trailing bytes or matrix stream error");
    return parse(std::move(file));
}

void Matrix::write(std::ostream &output) const {
    if (!output.write(reinterpret_cast<const char *>(file_.data()), file_.size()))
        throw std::runtime_error("could not write matrix");
}

MatrixDesc Matrix::descriptor(std::uint32_t arena_start) const {
    require(arena_start % 4 == 0 && std::uint64_t(arena_start) + payload().size() <= max_arena_bytes,
            "matrix arena offset out of bounds");
    return {arena_start, corrections_ ? arena_start + corrections_ - header_size : 0,
            arena_start + scales_ - header_size, static_cast<TrackBWord>(format_)};
}

Matrix Matrix::pack(Identity id, std::uint32_t rows, std::uint32_t cols, Format format,
                    bool correct_outlier, std::span<const Byte> nibbles, std::span<const Byte> scales) {
    validate_identity(id);
    const Layout shape = layout(rows, cols, format);
    const unsigned bits = bit_width(format);
    require(!correct_outlier || codebook(format), "outlier correction requires a codebook");
    require(nibbles.size() == std::size_t(shape.groups) * 16 && scales.size() == shape.groups,
            "native matrix payload lengths do not match shape");
    require(std::find(scales.begin(), scales.end(), Byte{255}) == scales.end(),
            "invalid native E8M0 weight scale");

    std::vector<Byte> file(shape.size, 0);
    std::copy(magic.begin(), magic.end(), file.begin());
    put(file.data() + 8, 1, 2);
    put(file.data() + 10, header_size, 2);
    file[12] = static_cast<Byte>(format);
    file[13] = static_cast<Byte>(id.role);
    file[14] = static_cast<Byte>(correct_outlier);
    file[15] = group_width;
    put(file.data() + 16, id.layer, 2);
    put(file.data() + 18, id.expert, 2);
    put(file.data() + 20, rows, 4);
    put(file.data() + 24, cols, 4);
    put(file.data() + 28, shape.groups, 4);
    put(file.data() + 32, header_size, 4);
    put(file.data() + 36, shape.corrections, 4);
    put(file.data() + 40, shape.scales, 4);
    put(file.data() + 44, shape.size, 4);
    std::copy(scales.begin(), scales.end(), file.begin() + shape.scales);

    if (format == Format::Native) {
        std::copy(nibbles.begin(), nibbles.end(), file.begin() + header_size);
    } else {
        const CodeChoices choices = codebook(format) ? code_choices(format) : CodeChoices{};
        const IntegerChoices integer = codebook(format) ? IntegerChoices{} : integer_choices(format);
        for (std::uint32_t i = 0; i < shape.groups; ++i) {
            Nibbles native, indices;
            for (unsigned j = 0; j < group_width; ++j)
                native[j] = (nibbles[16 * i + j / 2] >> (4 * (j % 2))) & 15;
            if (shape.corrections) {
                const unsigned meta = choose_palette(choices, native, correct_outlier, indices);
                put(file.data() + shape.corrections + 2 * i, meta, 2);
            } else {
                file[shape.scales + i] = fit_integer(integer, native, scales[i], indices);
            }
            write_planes(file.data() + header_size + 4 * bits * i, indices, bits);
        }
    }
    put(file.data() + 48, crc32c(file), 4);
    return parse(std::move(file));
}

float round_bf16(float x) {
    auto bits = std::bit_cast<std::uint32_t>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return std::bit_cast<float>((bits & 0xffff0000u) | 0x00400000u);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return std::bit_cast<float>(bits & 0xffff0000u);
}

float decode_e4m3fn(Byte code) {
    if (!fp8_finite(code)) return std::numeric_limits<float>::quiet_NaN();
    const float magnitude = fp8_table[code & 127];
    return (code & 128) ? -magnitude : magnitude;
}

Byte encode_e4m3fn(float value) {
    require(std::isfinite(value), "nonfinite FP8 quantization input");
    const float magnitude = std::abs(value);
    const auto high = std::lower_bound(fp8_table.begin(), fp8_table.end(), magnitude);
    unsigned code = static_cast<unsigned>(high - fp8_table.begin());
    if (code == fp8_table.size()) {
        --code;
    } else if (code) {
        const float lower = magnitude - high[-1];
        const float upper = *high - magnitude;
        if (lower < upper || (lower == upper && (code & 1))) --code;
    }
    return static_cast<Byte>(code | (std::signbit(value) ? 128 : 0));
}

Activation Activation::from_mxfp8(std::uint32_t rows, std::uint32_t cols,
                                  std::span<const Byte> codes, std::span<const Byte> scales) {
    const auto size = activation_size(rows, cols);
    require(codes.size() == size && scales.size() == size / group_width, "invalid FP8 payload lengths");
    require(std::all_of(codes.begin(), codes.end(), fp8_finite) &&
                std::find(scales.begin(), scales.end(), Byte{255}) == scales.end(),
            "invalid FP8 code or E8M0 activation scale");
    Activation result;
    result.rows_ = rows;
    result.cols_ = cols;
    result.codes_.assign(codes.begin(), codes.end());
    result.scales_.assign(scales.begin(), scales.end());
    return result;
}

Activation Activation::quantize(std::uint32_t rows, std::uint32_t cols,
                                std::span<const float> values) {
    const auto size = activation_size(rows, cols);
    require(values.size() == size, "invalid float activation payload length");
    Activation result;
    result.rows_ = rows;
    result.cols_ = cols;
    result.codes_.resize(size);
    result.scales_.resize(size / group_width);
    for (std::size_t g = 0; g < result.scales_.size(); ++g) {
        std::array<float, group_width> rounded;
        float maximum = 0;
        for (unsigned j = 0; j < group_width; ++j) {
            rounded[j] = round_bf16(values[g * group_width + j]);
            require(std::isfinite(rounded[j]), "nonfinite BF16 activation");
            maximum = std::max(maximum, std::abs(rounded[j]));
        }
        const unsigned exponent = activation_exponent(maximum);
        result.scales_[g] = static_cast<Byte>(exponent);
        for (unsigned j = 0; j < group_width; ++j)
            result.codes_[g * group_width + j] = encode_e4m3fn(std::ldexp(rounded[j], 127 - int(exponent)));
    }
    return result;
}

double oracle_dot(const Matrix &matrix, std::uint32_t row, const Activation &x,
                  std::uint32_t input_row) {
    check_dot(matrix, row, x, input_row);
    const auto payload = matrix.payload();
    const auto desc = matrix.descriptor();
    const Format format = matrix.format();
    const auto bits = bit_width(format);
    const auto groups = matrix.cols() / group_width;
    double sum = 0;
    for (std::uint32_t col = 0; col < matrix.cols(); ++col) {
        const std::uint32_t g = row * groups + col / group_width;
        const std::uint32_t a = input_row * groups + col / group_width;
        const unsigned j = col % group_width;
        const Byte *codes = payload.data() + g * (4 * bits);
        int half;
        if (format == Format::Native) {
            half = native_half((codes[j / 2] >> ((j % 2) * 4)) & 15);
        } else {
            unsigned index = 0;
            for (unsigned p = 0; p < bits; ++p)
                index |= unsigned((codes[4 * p + j / 8] >> (j % 8)) & 1) << p;
            const unsigned meta = codebook(format) ? get(payload.data() + desc.corrections + 2 * g, 2) : 0;
            half = quant_half(format, meta & 3, index);
            if ((meta & correction_present) && ((meta >> 2) & 31) == j)
                half = native_half((meta >> 7) & 15);
        }
        const int exponent = int(payload[desc.scales + g]) + int(x.scales()[a]) - 255;
        sum += std::ldexp(double(half) * decode_e4m3fn(x.codes()[input_row * matrix.cols() + col]), exponent);
    }
    return sum;
}

float packed_dot(const Matrix &matrix, std::uint32_t row, const Activation &x,
                 std::uint32_t input_row) {
    check_dot(matrix, row, x, input_row);
    const auto payload = matrix.payload();
    const auto desc = matrix.descriptor();
    const Format format = matrix.format();
    const auto bits = bit_width(format);
    const auto groups = matrix.cols() / group_width;
    float sum = 0;
    for (std::uint32_t block = 0; block < groups; ++block) {
        const std::uint32_t g = row * groups + block;
        const std::uint32_t a = input_row * groups + block;
        const Byte *act = x.codes().data() + a * group_width;
        const Byte *codes = payload.data() + g * (4 * bits);
        float subtotal = 0;
        if (format == Format::Native) {
            for (unsigned j = 0; j < group_width; j += 2) {
                const Byte pair = codes[j / 2];
                subtotal += native_half(pair & 15) * decode_e4m3fn(act[j]);
                subtotal += native_half(pair >> 4) * decode_e4m3fn(act[j + 1]);
            }
        } else {
            std::uint32_t low = get(codes, 4), middle = get(codes + 4, 4);
            std::uint32_t high = bits == 3 ? get(codes + 8, 4) : 0;
            const unsigned meta = codebook(format) ? get(payload.data() + desc.corrections + 2 * g, 2) : 0;
            int base = 0;
            const unsigned position = (meta >> 2) & 31;
            for (unsigned j = 0; j < group_width; ++j) {
                const unsigned code = (low & 1) | ((middle & 1) << 1) | ((high & 1) << 2);
                const int weight = quant_half(format, meta & 3, code);
                if (j == position) base = weight;
                subtotal += weight * decode_e4m3fn(act[j]);
                low >>= 1;
                middle >>= 1;
                high >>= 1;
            }
            if (meta & correction_present) subtotal += correction_delta(meta, base) * decode_e4m3fn(act[position]);
        }
        const int exponent = int(payload[desc.scales + g]) + int(x.scales()[a]) - 255;
        sum += std::ldexp(subtotal, exponent);
    }
    return sum;
}

Dimensions validate_experts(std::span<const Expert> experts) {
    require(!experts.empty() && experts.size() <= max_experts, "expert count out of bounds");
    const auto hidden = experts.front().w1.cols();
    const auto intermediate = experts.front().w1.rows();
    const auto layer = experts.front().w1.identity().layer;
    require(intermediate % group_width == 0, "intermediate dimension must be group aligned");
    std::array<bool, 384> seen{};
    std::size_t arena_bytes = 0;
    for (const Expert &expert : experts) {
        const auto id = expert.w1.identity().expert;
        require(!seen[id], "duplicate expert ID");
        seen[id] = true;
        const auto check = [&](const Matrix &matrix, Role role, std::uint32_t rows, std::uint32_t cols) {
            const auto actual = matrix.identity();
            require(actual.layer == layer && actual.expert == id && actual.role == role &&
                        matrix.rows() == rows && matrix.cols() == cols, "mismatched expert projection");
            arena_bytes = ((arena_bytes + 3) & ~std::size_t(3)) + matrix.payload().size();
            require(arena_bytes <= max_arena_bytes, "expert arena byte budget exceeded");
        };
        check(expert.w1, Role::W1, intermediate, hidden);
        check(expert.w3, Role::W3, intermediate, hidden);
        check(expert.w2, Role::W2, hidden, intermediate);
    }
    return {hidden, intermediate};
}

std::vector<Tile> make_tiles(std::span<const Route> routes, std::uint32_t expert_count,
                             std::uint32_t input_rows) {
    require(expert_count && expert_count <= max_experts && input_rows && input_rows <= max_input_rows &&
                !routes.empty() && routes.size() <= max_routes, "invalid grouped route counts");
    std::vector<Tile> tiles;
    std::array<std::uint64_t, max_experts> seen{};
    std::array<unsigned, max_input_rows> fanout{};
    for (std::uint32_t i = 0; i < routes.size(); ++i) {
        const auto [expert, row, weight] = routes[i];
        require(expert < expert_count && row < input_rows && std::isfinite(weight) &&
                    weight >= 0 && weight <= 1.5f, "invalid route slot, input row or weight");
        require(i == 0 || expert >= routes[i - 1].expert_slot, "routes are not grouped by expert");
        const std::uint64_t bit = std::uint64_t(1) << row;
        require(!(seen[expert] & bit) && ++fanout[row] <= 6, "duplicate route or excess fanout");
        seen[expert] |= bit;
        if (i == 0 || expert != routes[i - 1].expert_slot || tiles.back().count == max_tile_rows)
            tiles.push_back({i, 0});
        ++tiles.back().count;
    }
    return tiles;
}

std::vector<float> grouped_ffn(std::span<const Expert> experts, const Activation &x,
                               std::span<const Route> routes, bool scalar_oracle) {
    const auto [hidden, intermediate] = validate_experts(experts);
    require(x.cols() == hidden, "invalid grouped activation width");
    const auto tiles = make_tiles(routes, static_cast<std::uint32_t>(experts.size()), x.rows());
    const auto dot = [scalar_oracle](const Matrix &w, std::uint32_t row, const Activation &act,
                                     std::uint32_t token) {
        const float result = scalar_oracle ? static_cast<float>(oracle_dot(w, row, act, token))
                                          : packed_dot(w, row, act, token);
        const float rounded = round_bf16(result);
        if (!std::isfinite(rounded)) throw std::overflow_error("nonfinite expert projection");
        return rounded;
    };
    std::vector<float> output(routes.size() * hidden);
    for (const Tile &tile : tiles) {
        const Expert &expert = experts[routes[tile.first_route].expert_slot];
        std::vector<float> mid(tile.count * intermediate);
        for (std::uint32_t token = 0; token < tile.count; ++token) {
            const auto &route = routes[tile.first_route + token];
            for (std::uint32_t i = 0; i < intermediate; ++i) {
                const float gate = std::min(dot(expert.w1, i, x, route.input_row), 10.0f);
                const float up = std::clamp(dot(expert.w3, i, x, route.input_row), -10.0f, 10.0f);
                const float sigmoid = 1.0f / (1.0f + std::exp(-gate));
                mid[token * intermediate + i] = round_bf16(route.weight * ((gate * sigmoid) * up));
            }
        }
        const auto act = Activation::quantize(tile.count, intermediate, mid);
        for (std::uint32_t token = 0; token < tile.count; ++token)
            for (std::uint32_t i = 0; i < hidden; ++i)
                output[(tile.first_route + token) * hidden + i] = dot(expert.w2, i, act, token);
    }
    return output;
}

}  // namespace track_b
