#pragma once

#include "track_b_abi.h"

#include <iosfwd>
#include <span>
#include <vector>

namespace track_b {

using Byte = std::uint8_t;

enum class Format : Byte {
    Codebook2 = codebook2, Codebook3 = codebook3, Native = native_fp4,
    Int2 = integer2, Int3 = integer3
};
enum class Role : Byte { W1 = 1, W2 = 2, W3 = 3 };

struct Identity {
    std::uint16_t layer, expert;
    Role role;
};

constexpr std::uint32_t max_dimension = 8192;
constexpr std::uint32_t max_weights = 16u << 20;
constexpr std::uint32_t max_input_rows = 64;
constexpr std::uint32_t max_experts = 32;
constexpr std::uint32_t max_routes = max_input_rows * 6;
constexpr std::size_t max_arena_bytes = 128u << 20;

class Matrix {
public:
    static Matrix parse(std::vector<Byte> file);
    static Matrix read(std::istream &input);
    static Matrix pack(Identity id, std::uint32_t rows, std::uint32_t cols,
                       Format format, bool correct_outlier, std::span<const Byte> nibbles,
                       std::span<const Byte> scales);

    void write(std::ostream &output) const;
    std::span<const Byte> file() const { return file_; }
    std::span<const Byte> payload() const { return std::span(file_).subspan(64); }
    MatrixDesc descriptor(std::uint32_t arena_start = 0) const;
    Identity identity() const { return id_; }
    Format format() const { return format_; }
    std::uint32_t rows() const { return rows_; }
    std::uint32_t cols() const { return cols_; }

private:
    Matrix() = default;
    std::vector<Byte> file_;
    Identity id_{};
    Format format_{};
    std::uint32_t rows_{}, cols_{}, corrections_{}, scales_{};
};

class Activation {
public:
    // From the model's BF16 boundary, represented as float. The cast here also
    // lets a standalone caller supply FP32. Row-major codes and scales.
    static Activation quantize(std::uint32_t rows, std::uint32_t cols,
                               std::span<const float> values);
    static Activation from_mxfp8(std::uint32_t rows, std::uint32_t cols,
                                 std::span<const Byte> codes, std::span<const Byte> scales);

    std::uint32_t rows() const { return rows_; }
    std::uint32_t cols() const { return cols_; }
    std::span<const Byte> codes() const { return codes_; }
    std::span<const Byte> scales() const { return scales_; }

private:
    Activation() = default;
    std::uint32_t rows_{}, cols_{};
    std::vector<Byte> codes_, scales_;
};

float round_bf16(float x);
float decode_e4m3fn(Byte code);
Byte encode_e4m3fn(float value);

// Scalar reference decodes one coordinate at a time and sums in FP64.
// Packed CPU path processes whole groups, applies scales in FP32, and returns
// FP32. The caller controls the subsequent BF16 boundary.
double oracle_dot(const Matrix &matrix, std::uint32_t row, const Activation &x,
                  std::uint32_t input_row);
float packed_dot(const Matrix &matrix, std::uint32_t row, const Activation &x,
                 std::uint32_t input_row);

struct Expert {
    const Matrix &w1, &w2, &w3;
};

Dimensions validate_experts(std::span<const Expert> experts);
std::vector<Tile> make_tiles(std::span<const Route> routes, std::uint32_t expert_count,
                             std::uint32_t input_rows);
// Output is [route][hidden] in the input route order with BF16 precision as
// FP32 values. The model accumulates them in its existing per-token order.
std::vector<float> grouped_ffn(std::span<const Expert> experts, const Activation &x,
                               std::span<const Route> routes, bool scalar_oracle);

}  // namespace track_b
