// basis_probe.cpp - bounded, read-only redundancy probe for DeepSeek-V4.1-Flash-1214
// routed MXFP4 experts (E2M1 nibbles, low nibble first, E8M0 scale per 32 along K).
//
// Questions it answers, per sampled layer:
//   exact      - order-0/conditional entropies of codes and scales, realizable static
//                Huffman size, 16-byte block duplication, and the exact-residual cost of
//                coding one expert given another expert, the layer mean or the shared
//                expert (aligned positions and after neuron permutation matching).
//   approximate- aligned cosine and mean/shared-expert residual energy, neuron-level
//                nearest-neighbour cosine against other experts with a coordinate-shuffled
//                null, exact singular spectra (Gram + Householder + QL), held-out energy
//                captured by a hidden-side basis shared across experts, and bit-plane
//                (coarse) reconstruction error computed from exact histograms.
//
// Safety: input files are opened O_RDONLY only, read with pread, never mapped writable,
// never copied to disk. The only file written is --out. Total read volume, estimated
// memory and wall time are bounded up front (--max-read-gib, --max-mem-gib, --deadline-s).
// Dependencies: C++17 standard library and POSIX. Build:
//   c++ -std=c++17 -O3 -pthread basis_probe.cpp -o basis_probe
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bp {
using std::string;
using std::vector;
using u8 = uint8_t;
using u64 = uint64_t;

[[noreturn]] void fail(const string &m) { throw std::runtime_error(m); }
void require(bool ok, const string &m) { if (!ok) fail(m); }

constexpr float kFp4[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
const std::array<float, 256> kFp8 = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; i++) {
        int e = (i >> 3) & 15, m = i & 7;
        float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(float(m), -9);
        t[i] = (i & 127) == 127 ? NAN : ((i & 128) ? -v : v);
    }
    return t;
}();
inline float e8m0(u8 b) {
    if (b == 255) fail("E8M0 NaN scale");
    return std::ldexp(1.f, int(b) - 127);
}
inline int signed_index(u8 c) { int m = c & 7; return (c & 8) ? -m : m; }
inline u8 nearest_fp4(float v) {
    float a = std::fabs(v);
    static const float mid[7] = {.25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
    int m = 0;
    while (m < 7 && a > mid[m]) m++;
    if (m == 0) return 0;
    return u8(m | (v < 0 ? 8 : 0));
}

// ---------------------------------------------------------------- utilities
struct Timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double s() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};
unsigned g_threads = std::max(1u, std::thread::hardware_concurrency());
void parallel_for(size_t n, const std::function<void(size_t)> &fn) {
    unsigned nt = unsigned(std::min<size_t>(g_threads, n));
    if (nt <= 1) { for (size_t i = 0; i < n; i++) fn(i); return; }
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    std::exception_ptr err;
    std::atomic<bool> bad{false};
    for (unsigned t = 0; t < nt; t++)
        pool.emplace_back([&] {
            try {
                for (size_t i; (i = next++) < n && !bad;) fn(i);
            } catch (...) {
                if (!bad.exchange(true)) err = std::current_exception();
            }
        });
    for (auto &th : pool) th.join();
    if (err) std::rethrow_exception(err);
}
struct Rng {  // splitmix64, platform independent
    u64 s;
    explicit Rng(u64 seed) : s(seed) {}
    u64 next() { u64 z = (s += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
    double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() { double u = uni(), v = uni(); if (u < 1e-300) u = 1e-300; return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v); }
    size_t below(size_t n) { return size_t(uni() * n) % n; }
};
inline u64 mix64(u64 h, u64 v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); return h * 0xff51afd7ed558ccdULL; }
double entropy(const u64 *c, size_t n) {
    double tot = 0, h = 0;
    for (size_t i = 0; i < n; i++) tot += double(c[i]);
    if (tot <= 0) return 0;
    for (size_t i = 0; i < n; i++) if (c[i]) { double p = c[i] / tot; h -= p * std::log2(p); }
    return h;
}
double entropy(const vector<u64> &c) { return entropy(c.data(), c.size()); }
// Miller-Madow bias-corrected plug-in entropy, used for large conditional tables.
double entropy_mm(const vector<u64> &c) {
    double tot = 0, m = 0;
    for (u64 x : c) { tot += double(x); m += x > 0; }
    return tot > 0 ? entropy(c) + (m - 1) / (2 * tot * std::log(2.0)) : 0;
}
// H(X | C) from a row-major joint table [ctx][x], Miller-Madow corrected on both terms.
double cond_entropy(const vector<u64> &joint, size_t nctx, size_t nx) {
    vector<u64> marg(nctx, 0);
    for (size_t c = 0; c < nctx; c++) for (size_t x = 0; x < nx; x++) marg[c] += joint[c * nx + x];
    return entropy_mm(joint) - entropy_mm(marg);
}
// Total bits of a static Huffman code built from these counts (table cost excluded).
double huffman_bits(const u64 *c, size_t n) {
    std::priority_queue<std::pair<u64, int>, vector<std::pair<u64, int>>, std::greater<>> q;
    vector<int> parent(2 * n, -1);
    int nodes = 0, used = 0;
    vector<int> leaf(n, -1);
    for (size_t i = 0; i < n; i++) if (c[i]) { leaf[i] = nodes; q.push({c[i], nodes++}); used++; }
    if (used == 0) return 0;
    if (used == 1) { for (size_t i = 0; i < n; i++) if (c[i]) return double(c[i]); }
    parent.assign(2 * used, -1);
    while (q.size() > 1) {
        auto a = q.top(); q.pop();
        auto b = q.top(); q.pop();
        parent[a.second] = parent[b.second] = nodes;
        q.push({a.first + b.first, nodes++});
    }
    double bits = 0;
    for (size_t i = 0; i < n; i++) if (c[i]) { int d = 0; for (int x = leaf[i]; parent[x] >= 0; x = parent[x]) d++; bits += double(c[i]) * d; }
    return bits;
}
double cond_huffman_bits(const vector<u64> &joint, size_t nctx, size_t nx) {
    double b = 0;
    for (size_t c = 0; c < nctx; c++) b += huffman_bits(&joint[c * nx], nx);
    return b;
}

// --------------------------------------------------------------- JSON writer
struct Json {
    std::ostringstream o;
    vector<bool> first{true};
    void sep() { if (!first.back()) o << ','; first.back() = false; }
    Json &begin(const string &k = "") { if (k.empty()) sep(); else { sep(); o << '"' << k << "\":"; } o << '{'; first.push_back(true); return *this; }
    Json &end() { o << '}'; first.pop_back(); return *this; }
    Json &arr(const string &k) { sep(); o << '"' << k << "\":["; first.push_back(true); return *this; }
    Json &earr() { o << ']'; first.pop_back(); return *this; }
    static string num(double v) {
        if (!std::isfinite(v)) return "null";
        char b[64]; std::snprintf(b, sizeof b, "%.9g", v); return b;
    }
    Json &kv(const string &k, double v) { sep(); o << '"' << k << "\":" << num(v); return *this; }
    Json &kv(const string &k, const string &v) { sep(); o << '"' << k << "\":\"" << v << '"'; return *this; }
    Json &kvb(const string &k, bool v) { sep(); o << '"' << k << "\":" << (v ? "true" : "false"); return *this; }
    Json &val(double v) { sep(); o << num(v); return *this; }
};

// ---------------------------------------------------------------- matrices
enum Fmt { MX = 0, F8 = 1 };
struct Mat {
    Fmt fmt = MX;
    int rows = 0, cols = 0;
    vector<u8> w, s;
    bool present() const { return rows > 0; }
    int scols() const { return fmt == MX ? cols / 32 : (cols + 31) / 32; }
    size_t wbytes() const { return fmt == MX ? size_t(rows) * cols / 2 : size_t(rows) * cols; }
    size_t sbytes() const { return fmt == MX ? size_t(rows) * (cols / 32) : size_t((rows + 31) / 32) * scols(); }
    u8 code(size_t r, size_t c) const { u8 b = w[r * (cols / 2) + c / 2]; return (c & 1) ? (b >> 4) : (b & 15); }
    u8 sbyte(size_t r, size_t c) const { return fmt == MX ? s[r * (cols / 32) + c / 32] : s[(r / 32) * scols() + c / 32]; }
    float scale(size_t r, size_t c) const { return e8m0(sbyte(r, c)); }
    void row(int r, float *out) const {
        if (fmt == MX) {
            const u8 *wb = &w[size_t(r) * (cols / 2)], *sb = &s[size_t(r) * (cols / 32)];
            for (int g = 0; g < cols / 32; g++) {
                float sc = e8m0(sb[g]);
                for (int t = 0; t < 16; t++) { u8 b = wb[g * 16 + t]; out[g * 32 + 2 * t] = kFp4[b & 15] * sc; out[g * 32 + 2 * t + 1] = kFp4[b >> 4] * sc; }
            }
        } else {
            const u8 *wb = &w[size_t(r) * cols];
            const u8 *sb = &s[size_t(r / 32) * scols()];
            for (int c = 0; c < cols; c++) {
                float v = kFp8[wb[c]];
                if (!std::isfinite(v)) fail("FP8 NaN weight");
                out[c] = v * e8m0(sb[c / 32]);
            }
        }
    }
};
struct Expert {
    int layer = -1, id = -1;  // id -1 == shared expert
    Mat m[3];                 // w1 (I x H), w3 (I x H), w2 (H x I)
    size_t bytes() const { size_t b = 0; for (auto &x : m) b += x.w.size() + x.s.size(); return b; }
};

// Neuron-major view: part k in {0:w1 row, 1:w3 row, 2:w2 column}, each a vector in R^H.
// Returns I x (3H) floats.
vector<float> neuron_matrix(const Expert &e) {
    const int I = e.m[0].rows, H = e.m[0].cols;
    vector<float> N(size_t(I) * 3 * H);
    parallel_for(size_t(I), [&](size_t n) {
        e.m[0].row(int(n), &N[n * 3 * H]);
        e.m[1].row(int(n), &N[n * 3 * H + H]);
    });
    const size_t chunk = 64;
    parallel_for((size_t(H) + chunk - 1) / chunk, [&](size_t blk) {
        vector<float> tmp(I);
        for (size_t h = blk * chunk; h < std::min<size_t>(H, (blk + 1) * chunk); h++) {
            e.m[2].row(int(h), tmp.data());
            for (int n = 0; n < I; n++) N[size_t(n) * 3 * H + 2 * H + h] = tmp[n];
        }
    });
    return N;
}

// ----------------------------------------------------------- dense kernels
typedef float v4 __attribute__((vector_size(16)));  // GCC/Clang vector extension, maps to SSE/NEON
inline v4 ld4(const float *p) { v4 v; std::memcpy(&v, p, 16); return v; }
inline float hsum(v4 v) { return (v[0] + v[1]) + (v[2] + v[3]); }
// 4x4 register block of dot products: out[a*ldo + b] = <x_a, y_b>
inline void k4x4(const float *const x[4], const float *const y[4], size_t d, float *out, size_t ldo) {
    v4 acc[4][4];
    for (auto &r : acc) for (auto &c : r) c = v4{0, 0, 0, 0};
    size_t t = 0;
    for (; t + 4 <= d; t += 4) {
        v4 a0 = ld4(x[0] + t), a1 = ld4(x[1] + t), a2 = ld4(x[2] + t), a3 = ld4(x[3] + t);
        v4 b0 = ld4(y[0] + t), b1 = ld4(y[1] + t), b2 = ld4(y[2] + t), b3 = ld4(y[3] + t);
        acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
        acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
        acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
        acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
    }
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) {
            float s = hsum(acc[a][b]);
            for (size_t q = t; q < d; q++) s += x[a][q] * y[b][q];
            out[a * ldo + b] = s;
        }
}
inline float dot(const float *a, const float *b, size_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1]; s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4]; s5 += a[i + 5] * b[i + 5]; s6 += a[i + 6] * b[i + 6]; s7 += a[i + 7] * b[i + 7];
    }
    float s = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
inline void dot4(const float *a, const float *b0, const float *b1, const float *b2, const float *b3, size_t n, float *out) {
    float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0}, s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};
    size_t i = 0;
    for (; i + 4 <= n; i += 4)
        for (int t = 0; t < 4; t++) {
            float x = a[i + t];
            s0[t] += x * b0[i + t]; s1[t] += x * b1[i + t]; s2[t] += x * b2[i + t]; s3[t] += x * b3[i + t];
        }
    float r0 = (s0[0] + s0[1]) + (s0[2] + s0[3]), r1 = (s1[0] + s1[1]) + (s1[2] + s1[3]);
    float r2 = (s2[0] + s2[1]) + (s2[2] + s2[3]), r3 = (s3[0] + s3[1]) + (s3[2] + s3[3]);
    for (; i < n; i++) { r0 += a[i] * b0[i]; r1 += a[i] * b1[i]; r2 += a[i] * b2[i]; r3 += a[i] * b3[i]; }
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}
// out[i*m + j] = <X_i, Y_j>; X: n rows (stride ldx), Y: m rows (stride ldy), length d.
// If upper is set, only j >= i is required (Gram).
void gemm_nt(const float *X, size_t ldx, size_t n, const float *Y, size_t ldy, size_t m, size_t d, float *out, bool upper = false) {
    const size_t BJ = 32;
    size_t nb = (m + BJ - 1) / BJ;
    parallel_for(nb, [&](size_t jb) {
        size_t j0 = jb * BJ, j1 = std::min(m, j0 + BJ);
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            if (upper && j1 <= i) continue;
            const float *x[4] = {X + i * ldx, X + (i + 1) * ldx, X + (i + 2) * ldx, X + (i + 3) * ldx};
            size_t j = j0;
            for (; j + 4 <= j1; j += 4) {
                const float *y[4] = {Y + j * ldy, Y + (j + 1) * ldy, Y + (j + 2) * ldy, Y + (j + 3) * ldy};
                k4x4(x, y, d, &out[i * m + j], m);
            }
            for (; j < j1; j++) for (int a = 0; a < 4; a++) out[(i + a) * m + j] = dot(x[a], Y + j * ldy, d);
        }
        for (; i < n; i++) {
            if (upper && j1 <= i) continue;
            const float *x = X + i * ldx;
            size_t j = j0;
            for (; j + 4 <= j1; j += 4) dot4(x, Y + j * ldy, Y + (j + 1) * ldy, Y + (j + 2) * ldy, Y + (j + 3) * ldy, d, &out[i * m + j]);
            for (; j < j1; j++) out[i * m + j] = dot(x, Y + j * ldy, d);
        }
    });
}
// Modified Gram-Schmidt (twice) on k rows of length d.
void orthonormalize_mgs(vector<float> &Q, size_t k, size_t d) {
    for (int pass = 0; pass < 2; pass++)
        for (size_t j = 0; j < k; j++) {
            float *q = &Q[j * d];
            for (size_t i = 0; i < j; i++) {
                const float *p = &Q[i * d];
                double c = 0;
                for (size_t t = 0; t < d; t++) c += double(p[t]) * q[t];
                for (size_t t = 0; t < d; t++) q[t] -= float(c) * p[t];
            }
            double nn = 0;
            for (size_t t = 0; t < d; t++) nn += double(q[t]) * q[t];
            float inv = nn > 1e-30 ? float(1 / std::sqrt(nn)) : 0.f;
            for (size_t t = 0; t < d; t++) q[t] *= inv;
        }
}
// Cholesky-QR2 on k rows of length d (parallel); falls back to MGS if the Gram is not PD.
bool cholqr_pass(vector<float> &Q, size_t k, size_t d) {
    vector<float> Gf(k * k);
    gemm_nt(Q.data(), d, k, Q.data(), d, k, d, Gf.data(), true);
    vector<double> L(k * k, 0);
    for (size_t a = 0; a < k; a++)
        for (size_t b = 0; b <= a; b++) {
            double s = Gf[b * k + a];
            for (size_t c = 0; c < b; c++) s -= L[a * k + c] * L[b * k + c];
            if (a == b) { if (!(s > 1e-12)) return false; L[a * k + a] = std::sqrt(s); }
            else L[a * k + b] = s / L[b * k + b];
        }
    // Q <- L^{-1} Q, column by column of length k (parallel over d)
    const size_t chunk = 256;
    parallel_for((d + chunk - 1) / chunk, [&](size_t blk) {
        vector<double> col(k);
        for (size_t h = blk * chunk; h < std::min(d, (blk + 1) * chunk); h++) {
            for (size_t a = 0; a < k; a++) {
                double s = Q[a * d + h];
                for (size_t c = 0; c < a; c++) s -= L[a * k + c] * col[c];
                col[a] = s / L[a * k + a];
            }
            for (size_t a = 0; a < k; a++) Q[a * d + h] = float(col[a]);
        }
    });
    return true;
}
void orthonormalize(vector<float> &Q, size_t k, size_t d) {
    if (!(cholqr_pass(Q, k, d) && cholqr_pass(Q, k, d))) orthonormalize_mgs(Q, k, d);
}
// Symmetric eigen-decomposition with vectors (Householder tred2 + tqli, Numerical Recipes
// formulation). a: row-major n x n, replaced by eigenvectors in columns. Returns eigenvalues.
vector<double> sym_eig_vectors(vector<double> &a, int n) {
    auto A = [&](int i, int j) -> double & { return a[size_t(i) * n + j]; };
    vector<double> d(n), e(n);
    for (int i = n - 1; i > 0; i--) {
        int l = i - 1;
        double h = 0, scale = 0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += std::fabs(A(i, k));
            if (scale == 0.0) e[i] = A(i, l);
            else {
                for (int k = 0; k <= l; k++) { A(i, k) /= scale; h += A(i, k) * A(i, k); }
                double f = A(i, l), g = f >= 0 ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g; h -= f * g; A(i, l) = f - g; f = 0;
                for (int j = 0; j <= l; j++) {
                    A(j, i) = A(i, j) / h;
                    double gg = 0;
                    for (int k = 0; k <= j; k++) gg += A(j, k) * A(i, k);
                    for (int k = j + 1; k <= l; k++) gg += A(k, j) * A(i, k);
                    e[j] = gg / h; f += e[j] * A(i, j);
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    double ff = A(i, j);
                    double gg = e[j] = e[j] - hh * ff;
                    for (int k = 0; k <= j; k++) A(j, k) -= (ff * e[k] + gg * A(i, k));
                }
            }
        } else e[i] = A(i, l);
        d[i] = h;
    }
    d[0] = 0; e[0] = 0;
    for (int i = 0; i < n; i++) {
        int l = i - 1;
        if (d[i] != 0.0) {
            for (int j = 0; j <= l; j++) {
                double g = 0;
                for (int k = 0; k <= l; k++) g += A(i, k) * A(k, j);
                for (int k = 0; k <= l; k++) A(k, j) -= g * A(k, i);
            }
        }
        d[i] = A(i, i); A(i, i) = 1;
        for (int j = 0; j <= l; j++) A(j, i) = A(i, j) = 0;
    }
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0;
    for (int l = 0; l < n; l++) {
        int iter = 0, m;
        do {
            for (m = l; m < n - 1; m++) { double dd = std::fabs(d[m]) + std::fabs(d[m + 1]); if (std::fabs(e[m]) <= 1e-15 * dd) break; }
            if (m != l) {
                if (iter++ == 60) fail("tqli did not converge");
                double g = (d[l + 1] - d[l]) / (2 * e[l]), r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0 ? std::fabs(r) : -std::fabs(r)));
                double s = 1, c = 1, p = 0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i], b = c * e[i];
                    e[i + 1] = (r = std::hypot(f, g));
                    if (r == 0) { d[i + 1] -= p; e[m] = 0; break; }
                    s = f / r; c = g / r; g = d[i + 1] - p; r = (d[i] - g) * s + 2 * c * b; d[i + 1] = g + (p = s * r); g = c * r - b;
                    for (int k = 0; k < n; k++) { double fz = A(k, i + 1); A(k, i + 1) = s * A(k, i) + c * fz; A(k, i) = c * A(k, i) - s * fz; }
                }
                if (r == 0 && i >= l) continue;
                d[l] -= p; e[l] = g; e[m] = 0;
            }
        } while (m != l);
    }
    return d;
}
// Eigenvalues of a symmetric matrix (row-major n x n, destroyed): Householder + implicit QL.
vector<double> sym_eigenvalues(vector<double> &a, int n) {
    vector<double> d(n), e(n);
    auto A = [&](int i, int j) -> double & { return a[size_t(i) * n + j]; };
    for (int i = n - 1; i > 0; i--) {
        int l = i - 1;
        double h = 0, scale = 0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += std::fabs(A(i, k));
            if (scale == 0.0) e[i] = A(i, l);
            else {
                for (int k = 0; k <= l; k++) { A(i, k) /= scale; h += A(i, k) * A(i, k); }
                double f = A(i, l), g = f >= 0 ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g; h -= f * g; A(i, l) = f - g; f = 0;
                for (int j = 0; j <= l; j++) {
                    double gg = 0;
                    for (int k = 0; k <= j; k++) gg += A(j, k) * A(i, k);
                    for (int k = j + 1; k <= l; k++) gg += A(k, j) * A(i, k);
                    e[j] = gg / h; f += e[j] * A(i, j);
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    double ff = A(i, j);
                    double gg = e[j] = e[j] - hh * ff;
                    for (int k = 0; k <= j; k++) A(j, k) -= (ff * e[k] + gg * A(i, k));
                }
            }
        } else e[i] = A(i, l);
        d[i] = h;
    }
    for (int i = 0; i < n; i++) d[i] = A(i, i);
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0;
    for (int l = 0; l < n; l++) {
        int iter = 0, m;
        do {
            for (m = l; m < n - 1; m++) { double dd = std::fabs(d[m]) + std::fabs(d[m + 1]); if (std::fabs(e[m]) <= 1e-15 * dd) break; }
            if (m != l) {
                if (iter++ == 60) fail("QL did not converge");
                double g = (d[l + 1] - d[l]) / (2 * e[l]), r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0 ? std::fabs(r) : -std::fabs(r)));
                double s = 1, c = 1, p = 0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i], b = c * e[i];
                    e[i + 1] = (r = std::hypot(f, g));
                    if (r == 0) { d[i + 1] -= p; e[m] = 0; break; }
                    s = f / r; c = g / r; g = d[i + 1] - p; r = (d[i] - g) * s + 2 * c * b; d[i + 1] = g + (p = s * r); g = c * r - b;
                }
                if (r == 0 && i >= l) continue;
                d[l] -= p; e[l] = g; e[m] = 0;
            }
        } while (m != l);
    }
    std::sort(d.begin(), d.end(), std::greater<>());
    return d;
}
// ------------------------------------------------------------------ input
struct Ref {
    int layer, expert, mat; bool scale; Fmt fmt; int rows, cols; u64 off, len; string path;
};
struct Reader {
    std::map<string, int> fds;
    bool nocache = false;
    u64 bytes = 0;
    double seconds = 0;
    ~Reader() { for (auto &kv : fds) ::close(kv.second); }
    int fd(const string &p) {
        auto it = fds.find(p);
        if (it != fds.end()) return it->second;
        int f = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        require(f >= 0, "open read-only failed: " + p + ": " + std::strerror(errno));
        struct stat st{};
        require(::fstat(f, &st) == 0 && S_ISREG(st.st_mode), "not a regular file: " + p);
#ifdef F_NOCACHE
        if (nocache) ::fcntl(f, F_NOCACHE, 1);
#endif
        fds[p] = f;
        return f;
    }
    void read(const Ref &r, vector<u8> &out) {
        Timer t;
        out.resize(r.len);
        int f = fd(r.path);
        u64 done = 0;
        while (done < r.len) {
            ssize_t n = ::pread(f, out.data() + done, size_t(std::min<u64>(r.len - done, 64ull << 20)), off_t(r.off + done));
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "short pread: " + r.path);
            done += u64(n);
        }
        bytes += r.len;
        seconds += t.s();
    }
};
vector<Ref> parse_plan(const string &path) {
    std::ifstream in(path);
    require(bool(in), "cannot open plan " + path);
    vector<Ref> refs;
    string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        string tag, mat, part, fmt;
        Ref r{};
        require(bool(std::getline(ls, tag, '\t')) && tag == "T", "bad plan line: " + line);
        string f[9];
        for (auto &x : f) require(bool(std::getline(ls, x, '\t')), "short plan line: " + line);
        require(bool(std::getline(ls, r.path)) && !r.path.empty(), "plan path missing: " + line);
        r.layer = std::stoi(f[0]); r.expert = std::stoi(f[1]);
        r.mat = f[2] == "w1" ? 0 : f[2] == "w3" ? 1 : f[2] == "w2" ? 2 : -1;
        require(r.mat >= 0, "bad matrix " + f[2]);
        require(f[3] == "weight" || f[3] == "scale", "bad part " + f[3]);
        r.scale = f[3] == "scale";
        require(f[4] == "mxfp4" || f[4] == "fp8", "bad format " + f[4]);
        r.fmt = f[4] == "mxfp4" ? MX : F8;
        r.rows = std::stoi(f[5]); r.cols = std::stoi(f[6]);
        r.off = std::stoull(f[7]); r.len = std::stoull(f[8]);
        refs.push_back(r);
    }
    require(!refs.empty(), "empty plan");
    return refs;
}

// ------------------------------------------------------------ synthetic
// Families are generated in neuron-part space P_k (I x H) and quantized to MXFP4.
void quantize_mx(const vector<float> &W, int rows, int cols, Mat &m) {
    m.fmt = MX; m.rows = rows; m.cols = cols;
    m.w.assign(m.wbytes(), 0); m.s.assign(m.sbytes(), 0);
    for (int r = 0; r < rows; r++)
        for (int g = 0; g < cols / 32; g++) {
            const float *x = &W[size_t(r) * cols + g * 32];
            float amax = 0;
            for (int t = 0; t < 32; t++) amax = std::max(amax, std::fabs(x[t]));
            int e = amax > 0 ? int(std::ceil(std::log2(amax / 6.f))) : 0;
            e = std::max(-127, std::min(127, e));
            m.s[size_t(r) * (cols / 32) + g] = u8(e + 127);
            float inv = std::ldexp(1.f, -e);
            for (int t = 0; t < 32; t++) {
                u8 c = nearest_fp4(x[t] * inv);
                size_t idx = size_t(r) * cols + g * 32 + t;
                u8 &b = m.w[idx / 2];
                b = (idx & 1) ? u8((b & 15) | (c << 4)) : u8((b & 0xf0) | c);
            }
        }
}
void quantize_f8(const vector<float> &W, int rows, int cols, Mat &m) {
    static vector<std::pair<float, int>> pos = [] {
        vector<std::pair<float, int>> p;
        for (int i = 0; i < 128; i++) if (std::isfinite(kFp8[i])) p.push_back({kFp8[i], i});
        std::sort(p.begin(), p.end());
        return p;
    }();
    m.fmt = F8; m.rows = rows; m.cols = cols;
    m.w.assign(m.wbytes(), 0); m.s.assign(m.sbytes(), 127);
    for (int br = 0; br < (rows + 31) / 32; br++)
        for (int bc = 0; bc < m.scols(); bc++) {
            float amax = 0;
            for (int r = br * 32; r < std::min(rows, br * 32 + 32); r++) for (int c = bc * 32; c < std::min(cols, bc * 32 + 32); c++) amax = std::max(amax, std::fabs(W[size_t(r) * cols + c]));
            int e = amax > 0 ? int(std::ceil(std::log2(amax / 448.f))) : 0;
            m.s[size_t(br) * m.scols() + bc] = u8(e + 127);
            float inv = std::ldexp(1.f, -e);
            for (int r = br * 32; r < std::min(rows, br * 32 + 32); r++)
                for (int c = bc * 32; c < std::min(cols, bc * 32 + 32); c++) {
                    float v = W[size_t(r) * cols + c] * inv, a = std::fabs(v);
                    auto it = std::lower_bound(pos.begin(), pos.end(), std::make_pair(a, -1));
                    int best = it == pos.end() ? pos.back().second : it->second;
                    if (it != pos.begin() && it != pos.end() && a - (it - 1)->first < it->first - a) best = (it - 1)->second;
                    if (it == pos.end()) best = pos.back().second;
                    m.w[size_t(r) * cols + c] = u8(best | (v < 0 && best ? 128 : 0));
                }
        }
}
vector<Expert> synthetic_layer(const string &family, int layer, int K, int I, int H, bool shared, u64 seed) {
    Rng rng(seed * 1000003ULL + u64(layer));
    const int r0 = 64, rb = 128;
    auto gauss = [&](vector<float> &v, float sd) { for (auto &x : v) x = float(rng.gauss() * sd); };
    vector<vector<float>> base(3, vector<float>(size_t(I) * H)), basis(3);
    for (auto &b : base) gauss(b, 0.02f);
    if (family == "sharedbasis") for (auto &v : basis) { v.resize(size_t(rb) * H); gauss(v, 1.f); }
    vector<Expert> out;
    for (int e = 0; e < K + (shared ? 1 : 0); e++) {
        bool is_shared = e == K;
        Expert ex; ex.layer = layer; ex.id = is_shared ? -1 : e;
        vector<int> perm(I);
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = I - 1; i > 0; i--) std::swap(perm[i], perm[rng.below(size_t(i) + 1)]);
        vector<vector<float>> P(3, vector<float>(size_t(I) * H));
        for (int k = 0; k < 3; k++) {
            auto &p = P[k];
            if (family == "iid" || is_shared) gauss(p, 0.02f);
            else if (family == "shared") { gauss(p, 0.006f); for (size_t i = 0; i < p.size(); i++) p[i] += base[k][i]; }
            else if (family == "permuted") { gauss(p, 0.001f); for (int n = 0; n < I; n++) for (int h = 0; h < H; h++) p[size_t(n) * H + h] += base[k][size_t(perm[n]) * H + h]; }
            else if (family == "lowrank") {
                vector<float> U(size_t(I) * r0), V(size_t(r0) * H);
                gauss(U, 1.f); gauss(V, 1.f); gauss(p, 0.001f);
                float sc = 0.02f / std::sqrt(float(r0));
                parallel_for(size_t(I), [&](size_t n) { for (int t = 0; t < r0; t++) { float u = U[n * r0 + t] * sc; for (int h = 0; h < H; h++) p[n * H + h] += u * V[size_t(t) * H + h]; } });
            } else if (family == "sharedbasis") {
                vector<float> A(size_t(I) * rb);
                gauss(A, 1.f); gauss(p, 0.001f);
                float sc = 0.02f / std::sqrt(float(rb));
                parallel_for(size_t(I), [&](size_t n) { for (int t = 0; t < rb; t++) { float a = A[n * rb + t] * sc; for (int h = 0; h < H; h++) p[n * H + h] += a * basis[k][size_t(t) * H + h]; } });
            } else fail("unknown synthetic family " + family);
        }
        vector<float> W2(size_t(H) * I);
        for (int n = 0; n < I; n++) for (int h = 0; h < H; h++) W2[size_t(h) * I + n] = P[2][size_t(n) * H + h];
        if (is_shared) { quantize_f8(P[0], I, H, ex.m[0]); quantize_f8(P[1], I, H, ex.m[1]); quantize_f8(W2, H, I, ex.m[2]); }
        else { quantize_mx(P[0], I, H, ex.m[0]); quantize_mx(P[1], I, H, ex.m[1]); quantize_mx(W2, H, I, ex.m[2]); }
        out.push_back(std::move(ex));
    }
    return out;
}

// --------------------------------------------------------------- options
struct Options {
    string plan, out, synthetic, stages = "lossless,dedup,pairs,neurons,spectrum,subspace";
    int syn_layers = 2, syn_experts = 4, syn_inter = 2304, syn_hidden = 5120;
    bool syn_shared = true, nocache = false;
    int samples = 64, spectrum_experts = 1, subspace_rank = 256, subspace_iters = 1, max_pairs = 28;
    vector<int> subspace_big = {1024, 2048};
    double max_read_gib = 8, max_mem_gib = 4, deadline_s = 3600;
    u64 seed = 1214;
    bool has(const string &st) const { return ("," + stages + ",").find("," + st + ",") != string::npos; }
};

// ------------------------------------------------------------ per layer
const char *kMat[3] = {"w1", "w3", "w2"};
struct LosslessAcc {
    vector<u64> code = vector<u64>(16), sc = vector<u64>(256);
    vector<u64> code_scale = vector<u64>(256 * 16), code_prev = vector<u64>(17 * 16), code_prev2 = vector<u64>(17 * 17 * 16);
    vector<u64> code_above = vector<u64>(17 * 16), sc_prev = vector<u64>(257 * 256), sc_above = vector<u64>(257 * 256);
    u64 elems = 0, scales = 0;
    void add(const LosslessAcc &o) {
        auto plus = [](vector<u64> &a, const vector<u64> &b) { for (size_t i = 0; i < a.size(); i++) a[i] += b[i]; };
        plus(code, o.code); plus(sc, o.sc); plus(code_scale, o.code_scale); plus(code_prev, o.code_prev); plus(code_prev2, o.code_prev2);
        plus(code_above, o.code_above); plus(sc_prev, o.sc_prev); plus(sc_above, o.sc_above);
        elems += o.elems; scales += o.scales;
    }
};
void lossless_stats(const Mat &m, LosslessAcc &a) {
    require(m.fmt == MX, "lossless stats need MXFP4");
    const int R = m.rows, C = m.cols, SC = C / 32;
    for (int r = 0; r < R; r++) {
        int prev = 16, prev2 = 16;
        for (int c = 0; c < C; c++) {
            int x = m.code(r, c);
            int s = m.sbyte(r, c);
            int above = r ? m.code(r - 1, c) : 16;
            a.code[x]++; a.code_scale[s * 16 + x]++;
            a.code_prev[prev * 16 + x]++; a.code_prev2[(prev2 * 17 + prev) * 16 + x]++;
            a.code_above[above * 16 + x]++;
            prev2 = prev; prev = x;
        }
        int sprev = 256;
        for (int g = 0; g < SC; g++) {
            int s = m.s[size_t(r) * SC + g];
            int sab = r ? m.s[size_t(r - 1) * SC + g] : 256;
            a.sc[s]++; a.sc_prev[sprev * 256 + s]++; a.sc_above[sab * 256 + s]++;
            sprev = s;
        }
    }
    a.elems += u64(R) * C; a.scales += u64(R) * SC;
}
// Relative squared error of coarse magnitude partitions with per-scale optimal centroids,
// computed exactly from the (scale, code) histogram. Groups index magnitude m = code & 7.
double coarse_error(const vector<u64> &code_scale, const vector<int> &group) {
    double err = 0, tot = 0;
    for (int s = 0; s < 255; s++) {
        double w = std::ldexp(1.0, 2 * (s - 127));
        int ng = *std::max_element(group.begin(), group.end()) + 1;
        vector<double> num(ng, 0), den(ng, 0);
        for (int c = 0; c < 16; c++) {
            double n = double(code_scale[s * 16 + c]); if (!n) continue;
            double a = std::fabs(kFp4[c]);
            num[group[c & 7]] += n * a; den[group[c & 7]] += n;
            tot += w * n * a * a;
        }
        for (int c = 0; c < 16; c++) {
            double n = double(code_scale[s * 16 + c]); if (!n) continue;
            int g = group[c & 7];
            double cent = den[g] ? num[g] / den[g] : 0, a = std::fabs(kFp4[c]);
            err += w * n * (a - cent) * (a - cent);
        }
    }
    return tot > 0 ? err / tot : NAN;
}
void emit_lossless(Json &j, const LosslessAcc &a) {
    double n = double(a.elems), ns = double(a.scales);
    double h0 = entropy(a.code), hs = cond_entropy(a.code_scale, 256, 16), hp = cond_entropy(a.code_prev, 17, 16);
    double hp2 = cond_entropy(a.code_prev2, 17 * 17, 16), ha = cond_entropy(a.code_above, 17, 16);
    double s0 = entropy(a.sc), sp = cond_entropy(a.sc_prev, 257, 256), sa = cond_entropy(a.sc_above, 257, 256);
    double best_code = std::min({h0, hs, hp, hp2, ha}), best_sc = std::min({s0, sp, sa});
    j.kv("elements", n).kv("H_code_bits", h0).kv("H_code_given_scale", hs).kv("H_code_given_prev", hp)
     .kv("H_code_given_prev2", hp2).kv("H_code_given_above", ha)
     .kv("H_scale_bits", s0).kv("H_scale_given_prev", sp).kv("H_scale_given_above", sa)
     .kv("native_bpw", 4.25).kv("entropy_bound_bpw", best_code + best_sc / 32)
     .kv("huffman0_bpw", (huffman_bits(a.code.data(), 16) + huffman_bits(a.sc.data(), 256)) / n)
     .kv("huffman_scalectx_bpw", (cond_huffman_bits(a.code_scale, 256, 16) + huffman_bits(a.sc.data(), 256)) / n)
     .kv("zero_code_fraction", double(a.code[0] + a.code[8]) / n)
     .kv("scale_distinct", double(std::count_if(a.sc.begin(), a.sc.end(), [](u64 c) { return c > 0; })));
    j.arr("code_hist"); for (auto c : a.code) j.val(double(c)); j.earr();
    j.begin("coarse_rel_err")
     .kv("drop_mantissa_3bit", coarse_error(a.code_scale, {0, 0, 1, 1, 2, 2, 3, 3}))
     .kv("two_level_2bit", coarse_error(a.code_scale, {0, 0, 0, 0, 1, 1, 1, 1}))
     .kv("sign_only_1bit", coarse_error(a.code_scale, {0, 0, 0, 0, 0, 0, 0, 0})).end();
    (void)ns;
}

struct Stats {  // running mean / quantiles helper
    vector<double> v;
    void add(double x) { if (std::isfinite(x)) v.push_back(x); }
    void emit(Json &j, const string &k) {
        j.begin(k);
        if (v.empty()) { j.kv("n", 0).end(); return; }
        auto s = v; std::sort(s.begin(), s.end());
        double mean = std::accumulate(s.begin(), s.end(), 0.0) / s.size();
        auto q = [&](double p) { return s[std::min(s.size() - 1, size_t(p * (s.size() - 1) + 0.5))]; };
        j.kv("n", double(s.size())).kv("mean", mean).kv("p10", q(.1)).kv("p50", q(.5)).kv("p90", q(.9)).kv("max", s.back()).kv("min", s.front()).end();
    }
};

struct LayerRun {
    const Options &o;
    int layer;
    vector<Expert> ex;  // routed experts, then optional shared (id -1)
    Json &j;
    Timer &clock;
    bool truncated = false;
    LayerRun(const Options &o_, int l, vector<Expert> e, Json &j_, Timer &t) : o(o_), layer(l), ex(std::move(e)), j(j_), clock(t) {}
    vector<int> routed() const { vector<int> r; for (size_t i = 0; i < ex.size(); i++) if (ex[i].id >= 0) r.push_back(int(i)); return r; }
    int shared() const { for (size_t i = 0; i < ex.size(); i++) if (ex[i].id < 0) return int(i); return -1; }
    bool time_left(const string &stage) {
        if (clock.s() < o.deadline_s) return true;
        if (!truncated) std::cerr << "deadline reached before stage " << stage << " of layer " << layer << "\n";
        truncated = true;
        return false;
    }

    void run(LosslessAcc global[3], vector<std::pair<string, double>> &timings) {
        auto R = routed();
        j.kv("layer", layer).kv("routed_experts", double(R.size())).kvb("shared_present", shared() >= 0);
        j.arr("expert_ids"); for (int i : R) j.val(ex[i].id); j.earr();
        // fingerprints allow independent decoders to verify byte layout and nibble order
        j.arr("fingerprints");
        for (auto &e : ex) {
            j.begin().kv("id", e.id);
            for (int k = 0; k < 3; k++) {
                double s = 0, s2 = 0;
                vector<float> row(e.m[k].cols);
                for (int r = 0; r < e.m[k].rows; r++) { e.m[k].row(r, row.data()); for (float v : row) { s += v; s2 += double(v) * v; } }
                j.kv(string(kMat[k]) + "_sum", s).kv(string(kMat[k]) + "_sumsq", s2);
            }
            j.end();
        }
        j.earr();
        Timer t;
        if (o.has("lossless") && time_left("lossless")) {
            LosslessAcc acc[3];
            vector<LosslessAcc> per(R.size() * 3);
            parallel_for(per.size(), [&](size_t i) { lossless_stats(ex[R[i / 3]].m[i % 3], per[i]); });
            for (size_t i = 0; i < per.size(); i++) acc[i % 3].add(per[i]);
            j.begin("lossless");
            LosslessAcc all;
            for (int k = 0; k < 3; k++) { j.begin(kMat[k]); emit_lossless(j, acc[k]); j.end(); global[k].add(acc[k]); all.add(acc[k]); }
            j.begin("all"); emit_lossless(j, all); j.end();
            j.end();
            timings.push_back({"lossless", t.s()}); t = Timer();
        }
        if (o.has("dedup") && time_left("dedup")) { dedup(); timings.push_back({"dedup", t.s()}); t = Timer(); }
        if (o.has("pairs") && R.size() >= 2 && time_left("pairs")) { pairs(); timings.push_back({"pairs", t.s()}); t = Timer(); }
        if (o.has("neurons") && R.size() >= 2 && time_left("neurons")) { neurons(); timings.push_back({"neurons", t.s()}); t = Timer(); }
        if (o.has("spectrum") && time_left("spectrum")) { spectrum(); timings.push_back({"spectrum", t.s()}); t = Timer(); }
        if (o.has("subspace") && R.size() >= 2 && time_left("subspace")) { subspace(); timings.push_back({"subspace", t.s()}); t = Timer(); }
        j.kvb("truncated_by_deadline", truncated);
    }

    void dedup() {
        auto R = routed();
        vector<u64> hc, hcs, null_h;
        Rng rng(o.seed ^ u64(layer) * 77);
        for (int i : R)
            for (int k = 0; k < 3; k++) {
                const Mat &m = ex[i].m[k];
                size_t blocks = m.w.size() / 16;
                vector<u64> hist(16, 0);
                for (size_t b = 0; b < blocks; b++) {
                    u64 h = 0x1234567;
                    for (int t = 0; t < 16; t += 8) { u64 v; std::memcpy(&v, &m.w[b * 16 + t], 8); h = mix64(h, v); }
                    hc.push_back(h);
                    hcs.push_back(mix64(h, m.s[b]));
                    for (int t = 0; t < 16; t++) { hist[m.w[b * 16 + t] & 15]++; hist[m.w[b * 16 + t] >> 4]++; }
                }
                // iid null with the same code distribution
                vector<double> cdf(16); double tot = 0;
                for (int c = 0; c < 16; c++) { tot += double(hist[c]); cdf[c] = tot; }
                for (size_t b = 0; b < blocks; b++) {
                    u64 h = 0x1234567;
                    for (int t = 0; t < 32; t++) {
                        double u = rng.uni() * tot;
                        int c = int(std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                        h = mix64(h, u64(std::min(c, 15)));
                    }
                    null_h.push_back(h);
                }
            }
        auto dup_fraction = [](vector<u64> &v) {
            std::sort(v.begin(), v.end());
            size_t dups = 0;
            for (size_t i = 0; i < v.size();) { size_t k = i; while (k < v.size() && v[k] == v[i]) k++; if (k - i > 1) dups += k - i; i = k; }
            return v.empty() ? 0.0 : double(dups) / v.size();
        };
        double n = double(hc.size());
        j.begin("dedup").kv("blocks", n).kv("dup_fraction_codes", dup_fraction(hc))
         .kv("dup_fraction_codes_and_scale", dup_fraction(hcs)).kv("iid_null_dup_fraction", dup_fraction(null_h)).end();
    }

    // aligned cross-expert exact residuals and energies, layer mean, shared expert
    void pairs() {
        auto R = routed();
        const int K = int(R.size());
        Stats cond_pair[3], cos_pair[3], cond_mean[3], dIdx_mean[3], rel_mean[3], cos_mean[3], cond_sh[3], rel_sh[3], cos_sh[3], h0[3];
        // scale-conditioned versions: H(code|scale) and H(code|scale, base). A base quantized on the
        // target's own E8M0 grid leaks the scale, so only the drop below H(code|scale) counts.
        Stats hs_self[3], hs_pair[3], hs_mean[3], hs_sh[3];
        vector<std::pair<int, int>> pr;
        for (int a = 0; a < K; a++) for (int b = a + 1; b < K; b++) pr.push_back({a, b});
        if (int(pr.size()) > o.max_pairs) pr.resize(o.max_pairs);
        for (int k = 0; k < 3; k++) {
            const int rows = ex[R[0]].m[k].rows, cols = ex[R[0]].m[k].cols;
            // pairwise aligned conditional entropy and cosine
            vector<double> pc(pr.size()), ph(pr.size()), phs(pr.size());
            parallel_for(pr.size(), [&](size_t p) {
                const Mat &A = ex[R[pr[p].first]].m[k], &B = ex[R[pr[p].second]].m[k];
                vector<u64> joint(256, 0), jsb(256 * 256, 0);
                vector<float> ra(cols), rb(cols);
                double ab = 0, aa = 0, bb = 0;
                for (int r = 0; r < rows; r++) {
                    A.row(r, ra.data()); B.row(r, rb.data());
                    for (int c = 0; c < cols; c++) {
                        u8 x = A.code(r, c), y = B.code(r, c);
                        joint[y * 16 + x]++; jsb[(size_t(A.sbyte(r, c)) * 16 + y) * 16 + x]++;
                        ab += double(ra[c]) * rb[c]; aa += double(ra[c]) * ra[c]; bb += double(rb[c]) * rb[c];
                    }
                }
                ph[p] = cond_entropy(joint, 16, 16);
                phs[p] = cond_entropy(jsb, 256 * 16, 16);
                pc[p] = ab / std::sqrt(aa * bb);
            });
            for (size_t p = 0; p < pr.size(); p++) { cond_pair[k].add(ph[p]); cos_pair[k].add(pc[p]); hs_pair[k].add(phs[p]); }
            // layer sum for leave-one-out mean
            vector<float> S(size_t(rows) * cols, 0.f);
            parallel_for(size_t(rows), [&](size_t r) {
                vector<float> tmp(cols);
                for (int i : R) { ex[i].m[k].row(int(r), tmp.data()); for (int c = 0; c < cols; c++) S[r * cols + c] += tmp[c]; }
            });
            int sh = shared();
            vector<double> res(K * 12, NAN);
            parallel_for(size_t(K), [&](size_t e) {
                const Mat &A = ex[R[e]].m[k];
                vector<u64> jm(256, 0), dI(29, 0), js(256, 0), hc(16, 0), jself(256 * 16, 0), jsm(256 * 256, 0), jss(256 * 256, 0);
                vector<float> ra(cols), rs(cols);
                double aa = 0, mm = 0, am = 0, dd = 0, ss = 0, as = 0, ds = 0;
                for (int r = 0; r < rows; r++) {
                    A.row(r, ra.data());
                    if (sh >= 0) ex[sh].m[k].row(r, rs.data());
                    for (int c = 0; c < cols; c++) {
                        float a = ra[c], mu = (S[size_t(r) * cols + c] - a) / float(K - 1);
                        float sc = A.scale(r, c);
                        u8 ca = A.code(r, c), cm = nearest_fp4(mu / sc);
                        size_t sb = A.sbyte(r, c);
                        jm[cm * 16 + ca]++; dI[signed_index(ca) - signed_index(cm) + 14]++; hc[ca]++;
                        jself[sb * 16 + ca]++; jsm[(sb * 16 + cm) * 16 + ca]++;
                        aa += double(a) * a; mm += double(mu) * mu; am += double(a) * mu; dd += double(a - mu) * (a - mu);
                        if (sh >= 0) {
                            float s = rs[c];
                            u8 cs = nearest_fp4(s / sc);
                            js[cs * 16 + ca]++; jss[(sb * 16 + cs) * 16 + ca]++;
                            ss += double(s) * s; as += double(a) * s; ds += double(a - s) * (a - s);
                        }
                    }
                }
                double *o = &res[e * 12];
                o[0] = cond_entropy(jm, 16, 16); o[1] = entropy(dI);
                o[2] = dd / aa; o[3] = am / std::sqrt(aa * mm); o[8] = entropy(hc);
                o[9] = cond_entropy(jself, 256, 16); o[10] = cond_entropy(jsm, 256 * 16, 16);
                if (sh >= 0) { o[4] = cond_entropy(js, 16, 16); o[5] = ds / aa; o[6] = as / std::sqrt(aa * ss); o[11] = cond_entropy(jss, 256 * 16, 16); }
            });
            for (int e = 0; e < K; e++) {
                const double *o = &res[e * 12];
                cond_mean[k].add(o[0]); dIdx_mean[k].add(o[1]); rel_mean[k].add(o[2]); cos_mean[k].add(o[3]);
                cond_sh[k].add(o[4]); rel_sh[k].add(o[5]); cos_sh[k].add(o[6]); h0[k].add(o[8]);
                hs_self[k].add(o[9]); hs_mean[k].add(o[10]); hs_sh[k].add(o[11]);
            }
        }
        j.begin("pairs").kv("pairs_used", double(pr.size()));
        for (int k = 0; k < 3; k++) {
            j.begin(kMat[k]);
            h0[k].emit(j, "H_code_self");
            cond_pair[k].emit(j, "H_code_given_other_expert_aligned");
            cos_pair[k].emit(j, "cos_other_expert_aligned");
            cond_mean[k].emit(j, "H_code_given_loo_mean_quantized");
            dIdx_mean[k].emit(j, "H_index_delta_vs_loo_mean");
            rel_mean[k].emit(j, "rel_residual_energy_vs_loo_mean");
            cos_mean[k].emit(j, "cos_loo_mean");
            cond_sh[k].emit(j, "H_code_given_shared_expert_quantized");
            rel_sh[k].emit(j, "rel_residual_energy_vs_shared");
            cos_sh[k].emit(j, "cos_shared_aligned");
            hs_self[k].emit(j, "H_code_given_scale");
            hs_pair[k].emit(j, "H_code_given_scale_and_other_expert");
            hs_mean[k].emit(j, "H_code_given_scale_and_loo_mean");
            hs_sh[k].emit(j, "H_code_given_scale_and_shared");
            j.end();
        }
        j.end();
    }

    // neuron-level nearest neighbours (permutation-aware) with a coordinate-shuffle null
    void neurons() {
        auto R = routed();
        const int K = int(R.size()), I = ex[R[0]].m[0].rows, H = ex[R[0]].m[0].cols, D = 3 * H;
        const int S = std::min(o.samples, I);
        int sh = shared();
        Rng rng(o.seed ^ (u64(layer) << 20));
        // samples: K x S normalized vectors, plus shuffled copies for the null
        vector<int> idx(size_t(K) * S);
        vector<float> smp(size_t(K) * S * D), nul(size_t(K) * S * D);
        vector<int> cperm(D);
        std::iota(cperm.begin(), cperm.end(), 0);
        for (int i = D - 1; i > 0; i--) std::swap(cperm[i], cperm[rng.below(size_t(i) + 1)]);
        for (int e = 0; e < K; e++) {
            vector<int> all(I);
            std::iota(all.begin(), all.end(), 0);
            for (int t = 0; t < S; t++) std::swap(all[t], all[t + rng.below(size_t(I - t))]);
            auto N = neuron_matrix(ex[R[e]]);
            for (int t = 0; t < S; t++) {
                int n = all[t];
                idx[size_t(e) * S + t] = n;
                float *dst = &smp[(size_t(e) * S + t) * D];
                std::memcpy(dst, &N[size_t(n) * D], sizeof(float) * D);
                double nn = 0; for (int q = 0; q < D; q++) nn += double(dst[q]) * dst[q];
                float inv = nn > 0 ? float(1 / std::sqrt(nn)) : 0.f;
                for (int q = 0; q < D; q++) dst[q] *= inv;
                float *nd = &nul[(size_t(e) * S + t) * D];
                for (int q = 0; q < D; q++) nd[q] = dst[cperm[q]];
            }
        }
        // best[e][t][f] and argmax
        const int F = K + (sh >= 0 ? 1 : 0);
        vector<float> best(size_t(K) * S * F, -2.f), bestnull(size_t(K) * S * F, -2.f);
        vector<int> arg(size_t(K) * S * F, -1);
        vector<float> partcos(size_t(K) * S * F * 3, NAN);
        for (int f = 0; f < F; f++) {
            if (!time_left("neurons")) break;
            const Expert &E = f < K ? ex[R[f]] : ex[sh];
            auto N = neuron_matrix(E);
            vector<float> inv(I);
            for (int m = 0; m < I; m++) { double nn = 0; const float *v = &N[size_t(m) * D]; for (int q = 0; q < D; q++) nn += double(v[q]) * v[q]; inv[m] = nn > 0 ? float(1 / std::sqrt(nn)) : 0.f; }
            vector<int> rows;  // sample rows of other experts
            for (int e = 0; e < K; e++) if (e != f) for (int t = 0; t < S; t++) rows.push_back(e * S + t);
            vector<float> pack(rows.size() * size_t(D)), packn(rows.size() * size_t(D));
            for (size_t i = 0; i < rows.size(); i++) { std::memcpy(&pack[i * D], &smp[size_t(rows[i]) * D], sizeof(float) * D); std::memcpy(&packn[i * D], &nul[size_t(rows[i]) * D], sizeof(float) * D); }
            vector<float> G(rows.size() * size_t(I)), Gn(rows.size() * size_t(I));
            gemm_nt(pack.data(), D, rows.size(), N.data(), D, I, D, G.data());
            gemm_nt(packn.data(), D, rows.size(), N.data(), D, I, D, Gn.data());
            for (size_t i = 0; i < rows.size(); i++) {
                float b = -2, bn = -2; int a = -1;
                for (int m = 0; m < I; m++) { float c = G[i * I + m] * inv[m], cn = Gn[i * I + m] * inv[m]; if (c > b) { b = c; a = m; } bn = std::max(bn, cn); }
                size_t at = size_t(rows[i]) * F + f;
                best[at] = b; bestnull[at] = bn; arg[at] = a;
                // per-part cosine for the winner
                const float *x = &smp[size_t(rows[i]) * D], *y = &N[size_t(a) * D];
                for (int p = 0; p < 3; p++) {
                    double xy = 0, xx = 0, yy = 0;
                    for (int q = p * H; q < (p + 1) * H; q++) { xy += double(x[q]) * y[q]; xx += double(x[q]) * x[q]; yy += double(y[q]) * y[q]; }
                    partcos[at * 3 + p] = float(xy / std::sqrt(xx * yy + 1e-300));
                }
            }
        }
        // statistics: routed-vs-routed, union dictionary, shared expert
        Stats rr, rrnull, uni, uninull, shs, shnull, part[3];
        double over5 = 0, over7 = 0, over9 = 0, cnt = 0, u5 = 0, u7 = 0, u9 = 0, ucnt = 0;
        for (int e = 0; e < K; e++)
            for (int t = 0; t < S; t++) {
                float ub = -2, ubn = -2;
                for (int f = 0; f < K; f++) {
                    if (f == e) continue;
                    size_t at = (size_t(e) * S + t) * F + f;
                    if (best[at] < -1.5f) continue;
                    rr.add(best[at]); rrnull.add(bestnull[at]);
                    over5 += best[at] > .5f; over7 += best[at] > .7f; over9 += best[at] > .9f; cnt++;
                    ub = std::max(ub, best[at]); ubn = std::max(ubn, bestnull[at]);
                    for (int p = 0; p < 3; p++) part[p].add(partcos[at * 3 + p]);
                }
                if (ub > -1.5f) { uni.add(ub); uninull.add(ubn); u5 += ub > .5f; u7 += ub > .7f; u9 += ub > .9f; ucnt++; }
                if (sh >= 0) { size_t at = (size_t(e) * S + t) * F + K; if (best[at] > -1.5f) { shs.add(best[at]); shnull.add(bestnull[at]); } }
            }
        // exact residual after permutation matching vs aligned rows, same samples (w1,w3 rows; w2 cols)
        vector<u64> jmatch(256, 0), jalign(256, 0), self(16, 0);
        for (int e = 0; e < K; e++)
            for (int f = 0; f < K; f++) {
                if (f == e) continue;
                for (int t = 0; t < S; t++) {
                    size_t at = (size_t(e) * S + t) * F + f;
                    int n = idx[size_t(e) * S + t], m = arg[at];
                    if (m < 0) continue;
                    const Expert &A = ex[R[e]], &B = ex[R[f]];
                    for (int k = 0; k < 2; k++)
                        for (int c = 0; c < H; c++) { u8 x = A.m[k].code(n, c); jmatch[B.m[k].code(m, c) * 16 + x]++; jalign[B.m[k].code(n, c) * 16 + x]++; self[x]++; }
                    for (int h = 0; h < H; h++) { u8 x = A.m[2].code(h, n); jmatch[B.m[2].code(h, m) * 16 + x]++; jalign[B.m[2].code(h, n) * 16 + x]++; self[x]++; }
                }
            }
        double null_analytic = std::sqrt(2 * std::log(double(I)) / D);
        j.begin("neurons").kv("samples_per_expert", S).kv("dim", D).kv("analytic_null_max_cos", null_analytic);
        rr.emit(j, "max_cos_vs_other_expert"); rrnull.emit(j, "null_max_cos_vs_other_expert");
        uni.emit(j, "max_cos_vs_union_of_others"); uninull.emit(j, "null_max_cos_vs_union");
        shs.emit(j, "max_cos_vs_shared_expert"); shnull.emit(j, "null_max_cos_vs_shared_expert");
        for (int p = 0; p < 3; p++) part[p].emit(j, string("winner_part_cos_") + kMat[p]);
        j.kv("frac_pair_gt_0.5", cnt ? over5 / cnt : NAN).kv("frac_pair_gt_0.7", cnt ? over7 / cnt : NAN).kv("frac_pair_gt_0.9", cnt ? over9 / cnt : NAN)
         .kv("frac_union_gt_0.5", ucnt ? u5 / ucnt : NAN).kv("frac_union_gt_0.7", ucnt ? u7 / ucnt : NAN).kv("frac_union_gt_0.9", ucnt ? u9 / ucnt : NAN)
         .kv("H_code_self_samples", entropy(self)).kv("H_code_given_matched_neuron", cond_entropy(jmatch, 16, 16))
         .kv("H_code_given_aligned_neuron", cond_entropy(jalign, 16, 16)).end();
    }

    // exact singular spectra of the first N routed experts (and the shared expert)
    void spectrum() {
        auto R = routed();
        vector<int> who;
        // choose experts from the held-out half so own-vs-shared-basis comparisons line up
        int T = int(R.size()) / 2;
        for (int t = 0; t < o.spectrum_experts && T + t < int(R.size()); t++) who.push_back(R[T + t]);
        if (R.size() == 1 && o.spectrum_experts > 0) who.push_back(R[0]);
        if (shared() >= 0 && o.spectrum_experts > 0) who.push_back(shared());
        const int I = ex[R[0]].m[0].rows, H = ex[R[0]].m[0].cols, D = 3 * H;
        vector<int> ranks;
        for (int r : {8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048}) if (r < I) ranks.push_back(r);
        j.arr("spectrum");
        for (int w : who) {
            if (!time_left("spectrum")) break;
            auto N = neuron_matrix(ex[w]);
            vector<vector<double>> grams(3);
            for (int k = 0; k < 3; k++) {
                vector<float> G(size_t(I) * I);
                gemm_nt(&N[size_t(k) * H], D, I, &N[size_t(k) * H], D, I, H, G.data(), true);
                grams[k].resize(size_t(I) * I);
                for (int a = 0; a < I; a++) for (int b = a; b < I; b++) grams[k][size_t(a) * I + b] = grams[k][size_t(b) * I + a] = G[size_t(a) * I + b];
            }
            N.clear(); N.shrink_to_fit();
            vector<vector<double>> eig(3);
            {
                vector<std::thread> th;
                vector<std::exception_ptr> errs(3);
                for (int k = 0; k < 3; k++) th.emplace_back([&, k] { try { eig[k] = sym_eigenvalues(grams[k], I); } catch (...) { errs[k] = std::current_exception(); } });
                for (auto &t : th) t.join();
                for (auto &e : errs) if (e) std::rethrow_exception(e);
            }
            j.begin().kv("expert", ex[w].id);
            for (int k = 0; k < 3; k++) {
                auto &ev = eig[k];
                double tot = 0, sv = 0, ent = 0;
                for (double &x : ev) { x = std::max(0.0, x); tot += x; sv += std::sqrt(x); }
                for (double x : ev) if (x > 0) { double p = std::sqrt(x) / sv; ent -= p * std::log(p); }
                j.begin(kMat[k]).kv("stable_rank", tot / ev[0]).kv("effective_rank_roy", std::exp(ent));
                j.arr("energy_at_rank");
                for (int r : ranks) { double c = 0; for (int i = 0; i < r; i++) c += ev[i]; j.val(c / tot); }
                j.earr();
                // smallest rank capturing a given energy
                for (double target : {0.9, 0.95, 0.99, 0.999}) {
                    double c = 0; int r = 0;
                    while (r < I && c < target * tot) c += ev[r++];
                    char key[32]; std::snprintf(key, sizeof key, "rank_for_%g", target);
                    j.kv(key, r);
                }
                j.end();
            }
            j.end();
        }
        j.earr();
        j.arr("spectrum_ranks"); for (int r : ranks) j.val(r); j.earr();
    }

    // hidden-side basis shared across experts: train on half, evaluate held-out energy.
    // Nested ranks use Rayleigh-Ritz ordering (rank <= --subspace-rank); --subspace-big ranks
    // report the energy of a whole randomized rank-k training subspace (no ordering needed).
    vector<float> part_matrix(const Expert &e, int part) const {
        const int I = e.m[0].rows, H = e.m[0].cols;
        vector<float> A(size_t(I) * H);
        if (part < 2) parallel_for(size_t(I), [&](size_t n) { e.m[part].row(int(n), &A[n * H]); });
        else {
            const size_t chunk = 64;
            parallel_for((size_t(H) + chunk - 1) / chunk, [&](size_t blk) {
                vector<float> tmp(I);
                for (size_t h = blk * chunk; h < std::min<size_t>(H, (blk + 1) * chunk); h++) {
                    e.m[2].row(int(h), tmp.data());
                    for (int n = 0; n < I; n++) A[size_t(n) * H + h] = tmp[n];
                }
            });
        }
        return A;
    }
    void subspace() {
        auto R = routed();
        const int K = int(R.size()), I = ex[R[0]].m[0].rows, H = ex[R[0]].m[0].cols;
        const int T = std::max(1, K / 2);
        const int r = std::min({o.subspace_rank, H - 16, T * I - 16});
        if (r < 4) return;
        vector<int> ranks;
        for (int x : {16, 32, 64, 128, 256, 512}) if (x <= r) ranks.push_back(x);
        if (ranks.empty() || ranks.back() != r) ranks.push_back(r);
        vector<int> big;
        for (int x : o.subspace_big) if (x > r && x <= std::min(H, T * I)) big.push_back(x);
        j.begin("subspace").kv("rank", r).kv("train_experts", T).kv("test_experts", K - T).kv("power_iters", o.subspace_iters);
        j.arr("ranks"); for (int x : ranks) j.val(x); j.earr();
        j.arr("random_null"); for (int x : ranks) j.val(double(x) / H); j.earr();
        j.arr("big_ranks"); for (int x : big) j.val(x); j.earr();
        j.arr("big_random_null"); for (int x : big) j.val(double(x) / H); j.earr();
        auto transpose = [&](const vector<float> &X) { vector<float> Y(size_t(H) * I); for (int n = 0; n < I; n++) for (int h = 0; h < H; h++) Y[size_t(h) * I + n] = X[size_t(n) * H + h]; return Y; };
        for (int part = 0; part < 3; part++) {
            if (!time_left("subspace")) break;
            vector<vector<float>> A(K), At(T);
            for (int e = 0; e < K; e++) A[e] = part_matrix(ex[R[e]], part);
            for (int e = 0; e < T; e++) At[e] = transpose(A[e]);
            vector<double> norm2(K, 0);
            for (int e = 0; e < K; e++) for (float x : A[e]) norm2[e] += double(x) * x;
            // randomized range finder for the training operator sum_e A_e^T A_e, k rows of length H
            auto range = [&](int k, u64 salt) {
                Rng rng(o.seed ^ (u64(layer) << 8) ^ u64(part) ^ (salt << 32));
                vector<float> Q(size_t(k) * H);
                for (auto &x : Q) x = float(rng.gauss());
                orthonormalize(Q, k, H);
                vector<float> Y(size_t(k) * I), Z(size_t(k) * H), Zp(size_t(k) * H);
                for (int it = 0; it < o.subspace_iters; it++) {
                    std::fill(Z.begin(), Z.end(), 0.f);
                    for (int e = 0; e < T; e++) {
                        gemm_nt(Q.data(), H, k, A[e].data(), H, I, H, Y.data());   // k x I
                        gemm_nt(Y.data(), I, k, At[e].data(), I, H, I, Zp.data()); // k x H
                        for (size_t q = 0; q < Z.size(); q++) Z[q] += Zp[q];
                    }
                    Q.swap(Z);
                    orthonormalize(Q, k, H);
                }
                return Q;
            };
            // per-direction captured energy of X: rowe[a] = ||A_e v_a||^2
            auto rowenergy = [&](const vector<float> &V, int k, const vector<float> &X) {
                vector<float> Y(size_t(k) * I);
                gemm_nt(V.data(), H, k, X.data(), H, I, H, Y.data());
                vector<double> rowe(k, 0);
                for (int a = 0; a < k; a++) for (int n = 0; n < I; n++) rowe[a] += double(Y[size_t(a) * I + n]) * Y[size_t(a) * I + n];
                return rowe;
            };
            j.begin(kMat[part]);
            {
                const int k = r + 16;
                auto Q = range(k, 1);
                vector<double> M(size_t(k) * k, 0);
                vector<float> Y(size_t(k) * I), G(size_t(k) * k);
                for (int e = 0; e < T; e++) {
                    gemm_nt(Q.data(), H, k, A[e].data(), H, I, H, Y.data());
                    gemm_nt(Y.data(), I, k, Y.data(), I, k, I, G.data());
                    for (size_t q = 0; q < M.size(); q++) M[q] += G[q];
                }
                auto vals = sym_eig_vectors(M, k);  // M now holds eigenvectors in columns
                vector<int> order(k);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](int x, int y) { return vals[x] > vals[y]; });
                vector<float> Ut(size_t(k) * k), Qt(size_t(H) * k), V(size_t(k) * H);
                for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) Ut[size_t(a) * k + b] = float(M[size_t(b) * k + order[a]]);
                for (int b = 0; b < k; b++) for (int h = 0; h < H; h++) Qt[size_t(h) * k + b] = Q[size_t(b) * H + h];
                gemm_nt(Ut.data(), k, k, Qt.data(), k, H, k, V.data());
                vector<double> tr(ranks.size(), 0), te(ranks.size(), 0);
                for (int e = 0; e < K; e++) {
                    auto rowe = rowenergy(V, k, A[e]);
                    for (size_t q = 0; q < ranks.size(); q++) {
                        double c = 0; for (int a = 0; a < ranks[q]; a++) c += rowe[a];
                        (e < T ? tr : te)[q] += c / norm2[e] / (e < T ? T : (K - T));
                    }
                }
                j.arr("train_energy"); for (double x : tr) j.val(x); j.earr();
                j.arr("heldout_energy"); for (double x : te) j.val(x); j.earr();
            }
            vector<double> btr, bte;
            for (int k : big) {
                if (!time_left("subspace")) break;
                auto Q = range(k, u64(k));
                double tr = 0, te = 0;
                for (int e = 0; e < K; e++) {
                    auto rowe = rowenergy(Q, k, A[e]);
                    double c = std::accumulate(rowe.begin(), rowe.end(), 0.0) / norm2[e];
                    (e < T ? tr : te) += c / (e < T ? T : (K - T));
                }
                btr.push_back(tr); bte.push_back(te);
            }
            j.arr("big_train_energy"); for (double x : btr) j.val(x); j.earr();
            j.arr("big_heldout_energy"); for (double x : bte) j.val(x); j.earr();
            j.end();
        }
        j.end();
    }
};

int run(const Options &o) {
    Timer clock;
    Json j;
    j.begin().kv("tool", "basis_probe").kv("version", 1).kv("stages", o.stages).kv("threads", double(g_threads)).kv("seed", double(o.seed));
    std::map<int, std::map<int, Expert>> layers;
    Reader reader;
    reader.nocache = o.nocache;
    if (!o.synthetic.empty()) {
        j.kv("source", "synthetic:" + o.synthetic);
    } else {
        auto refs = parse_plan(o.plan);
        u64 total = 0;
        for (auto &r : refs) total += r.len;
        require(double(total) <= o.max_read_gib * double(1ull << 30), "plan exceeds --max-read-gib");
        // memory estimate: packed data of one layer + dense working set
        std::map<int, u64> per_layer;
        for (auto &r : refs) per_layer[r.layer] += r.len;
        u64 maxl = 0; for (auto &kv : per_layer) maxl = std::max(maxl, kv.second);
        int I0 = 0, H0 = 0;
        for (auto &r : refs) if (r.mat == 0 && !r.scale) { I0 = r.rows; H0 = r.cols; break; }
        double dense = 4.0 * I0 * 3.0 * H0;  // one neuron matrix
        int K0 = 0; for (auto &r : refs) if (r.mat == 0 && !r.scale && r.layer == refs[0].layer) K0++;
        // packed layer + two neuron matrices + subspace stage (K part matrices, K/2 transposes,
        // three k x H blocks at the largest rank) + neuron samples + three double Grams
        int kmax = std::max(o.subspace_rank + 16, o.subspace_big.empty() ? 0 : *std::max_element(o.subspace_big.begin(), o.subspace_big.end()));
        double est = double(maxl) + dense * 2 + 4.0 * I0 * H0 * (K0 + K0 / 2 + 1) + 3 * 4.0 * kmax * H0 +
                     double(K0) * o.samples * 3.0 * H0 * 8 + 3 * 8.0 * I0 * I0 * 1.5;
        j.kv("plan_bytes", double(total)).kv("estimated_peak_bytes", est);
        require(est <= o.max_mem_gib * double(1ull << 30), "estimated memory exceeds --max-mem-gib");
        for (auto &r : refs) {
            Expert &e = layers[r.layer][r.expert];
            e.layer = r.layer; e.id = r.expert;
            Mat &m = e.m[r.mat];
            if (m.rows == 0) { m.fmt = r.fmt; m.rows = r.rows; m.cols = r.cols; }
            require(m.fmt == r.fmt && m.rows == r.rows && m.cols == r.cols, "inconsistent tensor metadata");
        }
        // validate shapes before any read
        for (auto &L : layers)
            for (auto &kv : L.second) {
                auto &e = kv.second;
                for (int k = 0; k < 3; k++) require(e.m[k].present(), "missing matrix in plan");
                int I = e.m[0].rows, H = e.m[0].cols;
                require(e.m[1].rows == I && e.m[1].cols == H && e.m[2].rows == H && e.m[2].cols == I && H % 32 == 0 && I % 32 == 0, "unexpected expert shapes");
                for (int k = 0; k < 3; k++) require((e.id >= 0) == (e.m[k].fmt == MX), "routed must be mxfp4, shared fp8");
            }
        for (auto &r : refs) {
            Mat &m = layers[r.layer][r.expert].m[r.mat];
            require(r.len == (r.scale ? m.sbytes() : m.wbytes()), "tensor byte length does not match shape");
        }
        j.kv("source", "plan:" + o.plan);
        // read lazily per layer below
        for (auto &L : layers) {
            (void)L;
        }
        LosslessAcc global[3];
        vector<std::pair<string, double>> timings;
        j.arr("layers");
        bool truncated = false;
        for (auto &L : layers) {
            if (clock.s() >= o.deadline_s) { truncated = true; break; }
            Timer tio;
            for (auto &r : refs) if (r.layer == L.first) { Mat &m = L.second[r.expert].m[r.mat]; reader.read(r, r.scale ? m.s : m.w); }
            timings.push_back({"io", tio.s()});
            vector<Expert> ex;
            for (auto &kv : L.second) if (kv.first >= 0) ex.push_back(std::move(kv.second));
            if (L.second.count(-1)) ex.push_back(std::move(L.second[-1]));
            j.begin();
            LayerRun lr(o, L.first, std::move(ex), j, clock);
            lr.run(global, timings);
            truncated |= lr.truncated;
            j.end();
            std::cerr << "layer " << L.first << " done at " << clock.s() << " s\n";
        }
        j.earr();
        j.begin("global_lossless");
        LosslessAcc all;
        for (int k = 0; k < 3; k++) { if (!global[k].elems) continue; j.begin(kMat[k]); emit_lossless(j, global[k]); j.end(); all.add(global[k]); }
        if (all.elems) { j.begin("all"); emit_lossless(j, all); j.end(); }
        j.end();
        std::map<string, double> tsum;
        for (auto &t : timings) tsum[t.first] += t.second;
        j.begin("timing_s"); for (auto &t : tsum) j.kv(t.first, t.second); j.kv("total", clock.s()).end();
        j.kv("bytes_read", double(reader.bytes)).kv("read_seconds", reader.seconds).kvb("truncated_by_deadline", truncated);
        j.end();
        std::ofstream f(o.out);
        require(bool(f), "cannot write " + o.out);
        f << j.o.str() << "\n";
        return 0;
    }
    // synthetic
    LosslessAcc global[3];
    vector<std::pair<string, double>> timings;
    j.arr("layers");
    bool truncated = false;
    for (int l = 0; l < o.syn_layers; l++) {
        Timer tg;
        auto ex = synthetic_layer(o.synthetic, l, o.syn_experts, o.syn_inter, o.syn_hidden, o.syn_shared, o.seed);
        timings.push_back({"generate", tg.s()});
        j.begin();
        LayerRun lr(o, l, std::move(ex), j, clock);
        lr.run(global, timings);
        truncated |= lr.truncated;
        j.end();
        std::cerr << "synthetic layer " << l << " done at " << clock.s() << " s\n";
    }
    j.earr();
    j.begin("global_lossless");
    LosslessAcc all;
    for (int k = 0; k < 3; k++) { j.begin(kMat[k]); emit_lossless(j, global[k]); j.end(); all.add(global[k]); }
    j.begin("all"); emit_lossless(j, all); j.end();
    j.end();
    std::map<string, double> tsum;
    for (auto &t : timings) tsum[t.first] += t.second;
    j.begin("timing_s"); for (auto &t : tsum) j.kv(t.first, t.second); j.kv("total", clock.s()).end();
    j.kvb("truncated_by_deadline", truncated);
    j.end();
    if (o.out.empty() || o.out == "-") std::cout << j.o.str() << "\n";
    else { std::ofstream f(o.out); require(bool(f), "cannot write " + o.out); f << j.o.str() << "\n"; }
    return 0;
}
}  // namespace bp

int main(int argc, char **argv) {
    using namespace bp;
    Options o;
    try {
        for (int i = 1; i < argc; i++) {
            string a = argv[i];
            auto next = [&]() -> string { require(i + 1 < argc, "missing value for " + a); return argv[++i]; };
            if (a == "--plan") o.plan = next();
            else if (a == "--out") o.out = next();
            else if (a == "--synthetic") o.synthetic = next();
            else if (a == "--syn-layers") o.syn_layers = std::stoi(next());
            else if (a == "--syn-experts") o.syn_experts = std::stoi(next());
            else if (a == "--syn-inter") o.syn_inter = std::stoi(next());
            else if (a == "--syn-hidden") o.syn_hidden = std::stoi(next());
            else if (a == "--syn-no-shared") o.syn_shared = false;
            else if (a == "--stages") o.stages = next();
            else if (a == "--samples") o.samples = std::stoi(next());
            else if (a == "--spectrum-experts") o.spectrum_experts = std::stoi(next());
            else if (a == "--subspace-rank") o.subspace_rank = std::stoi(next());
            else if (a == "--subspace-iters") o.subspace_iters = std::stoi(next());
            else if (a == "--subspace-big") { o.subspace_big.clear(); std::istringstream ss(next()); string t; while (std::getline(ss, t, ',')) if (!t.empty()) o.subspace_big.push_back(std::stoi(t)); }
            else if (a == "--max-pairs") o.max_pairs = std::stoi(next());
            else if (a == "--max-read-gib") o.max_read_gib = std::stod(next());
            else if (a == "--max-mem-gib") o.max_mem_gib = std::stod(next());
            else if (a == "--deadline-s") o.deadline_s = std::stod(next());
            else if (a == "--threads") g_threads = unsigned(std::max(1, std::stoi(next())));
            else if (a == "--seed") o.seed = std::stoull(next());
            else if (a == "--nocache") o.nocache = true;
            else if (a == "--help" || a == "-h") {
                std::cout << "basis_probe (--plan PLAN.tsv --out OUT.json | --synthetic iid|shared|permuted|lowrank|sharedbasis [--out -])\n"
                             "  [--stages lossless,dedup,pairs,neurons,spectrum,subspace] [--samples 64] [--spectrum-experts 1]\n"
                             "  [--subspace-rank 256] [--subspace-big 1024,2048] [--subspace-iters 1] [--max-pairs 28] [--threads N] [--seed 1214]\n"
                             "  [--max-read-gib 8] [--max-mem-gib 4] [--deadline-s 3600] [--nocache]\n"
                             "  synthetic: [--syn-layers 2] [--syn-experts 4] [--syn-inter 2304] [--syn-hidden 5120] [--syn-no-shared]\n";
                return 0;
            } else fail("unknown option " + a);
        }
        require(!o.synthetic.empty() || (!o.plan.empty() && !o.out.empty()), "need --plan and --out, or --synthetic");
        require(o.samples > 0 && o.subspace_rank > 0 && o.subspace_iters >= 0, "bad numeric option");
        return run(o);
    } catch (const std::exception &e) {
        std::cerr << "basis_probe: " << e.what() << "\n";
        return 1;
    }
}
