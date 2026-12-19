// Independent offline C++20 audit harness for:
//   1. tiled_phase1.hpp / tiled_peer.hpp (commit 1b6ab816): partial tiles, causality,
//      zero cross-row leakage, qdq isolation, wo_a 8-group scatter, local_saved_bytes,
//      saved_weight_upload_bytes, and single_row_equiv_rdma_frames.
//   2. edit_draft.hpp (commit 2afc811c): counterexamples for deletion, insertion,
//      multi-token substitution, early-EOS inside user_span, instruction-span collision,
//      and multi-turn last-user-span blind spot.

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "src_1b6ab816/src/models/deepseek1214/linear.hpp"
#include "src_1b6ab816/src/models/deepseek1214/tiled_phase1.hpp"
#include "src_2afc811c/src/models/deepseek1214/edit_draft.hpp"

using namespace ds1214;

namespace {

// Minimal deterministic synthetic FP8/BF16 weight store for independent tiled vs untiled check.
struct SynthStore {
    std::map<std::string, TensorMeta> metas;
    std::map<std::string, Bytes> data;
    uint64_t get_bytes = 0;

    void add_fp8(const std::string &name, int rows, int cols, uint32_t seed) {
        TensorMeta mw;
        mw.dtype = "F8_E4M3";
        mw.shape = {rows, cols};
        mw.nbytes = size_t(rows) * size_t(cols);
        Bytes bw(mw.nbytes);
        uint32_t s = seed;
        for (size_t i = 0; i < bw.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            uint8_t v = uint8_t((s >> 24) & 0x7Fu);
            if (v == 127u) v = 60u; // avoid NaN
            if ((s >> 23) & 1u) v |= 0x80u;
            bw[i] = v;
        }
        metas[name + ".weight"] = mw;
        data[name + ".weight"] = std::move(bw);

        TensorMeta ms;
        ms.dtype = "F8_E8M0";
        ms.shape = {rows / 32, cols / 32};
        ms.nbytes = size_t(rows / 32) * size_t(cols / 32);
        Bytes bs(ms.nbytes, uint8_t(124)); // 2^-3 scale to keep activations moderate
        metas[name + ".scale"] = ms;
        data[name + ".scale"] = std::move(bs);
    }

    void add_bf16(const std::string &name, int rows, int cols, uint32_t seed) {
        TensorMeta mw;
        mw.dtype = "BF16";
        mw.shape = {rows, cols};
        mw.nbytes = size_t(rows) * size_t(cols) * 2u;
        Bytes bw(mw.nbytes);
        uint32_t s = seed;
        for (int i = 0; i < rows * cols; ++i) {
            s = s * 1664525u + 1013904223u;
            float f = bf((float(int(s >> 24) - 128)) / 512.0f);
            uint32_t bits = 0;
            std::memcpy(&bits, &f, 4);
            uint16_t b16 = uint16_t(bits >> 16);
            std::memcpy(bw.data() + size_t(i) * 2u, &b16, 2);
        }
        metas[name + ".weight"] = mw;
        data[name + ".weight"] = std::move(bw);
    }

    const TensorMeta &info(const std::string &k) const { return metas.at(k); }
    Bytes get(const std::string &k, size_t off, size_t n) {
        get_bytes += n;
        const auto &b = data.at(k);
        require(off + n <= b.size(), "oob get");
        return Bytes(b.begin() + ptrdiff_t(off), b.begin() + ptrdiff_t(off + n));
    }
};

// Verify linear_local_tiled_grouped vs row-by-row reference_gemv on partial tiles & multi-group scatter
void test_local_tiled_grouped_parity() {
    SynthStore st;
    // Test 8-group wo_a-like geometry (rows=256, cols=64, groups=8 -> in_width=512, rows_per_group=32)
    st.add_fp8("wo_a", 256, 64, 101);
    // Test BF16 fp32=true gate-like geometry (rows=64, cols=64, groups=1)
    st.add_bf16("gate", 64, 64, 202);

    for (int tile_m : {1, 2, 3, 7, 17, 63, 64}) {
        // 1. Grouped FP8
        Vec x(size_t(tile_m) * 512u);
        for (size_t i = 0; i < x.size(); ++i) x[i] = bf(std::sin(float(i) * 0.13f));
        Vec y_tiled;
        TiledPhase1Scratch scr;
        double comp_s = 0;
        TiledPhase1LocalStats stats{};
        linear_local_tiled_grouped(
            "wo_a", x.data(), tile_m, 8, false, false,
            y_tiled, scr, comp_s, stats,
            [&](const std::string &k) -> const TensorMeta & { return st.info(k); },
            [&](const std::string &k, size_t off, size_t n) { return st.get(k, off, n); });
        assert(stats.calls == 1 && stats.rows == uint64_t(tile_m));
        const size_t expected_saved = size_t(tile_m - 1) * (256u * 64u + (256u / 32u) * (64u / 32u));
        assert(stats.saved_bytes == expected_saved);

        // Compare bit-for-bit against independent single-row path
        const auto &w_all = st.data.at("wo_a.weight");
        const auto &sc_all = st.data.at("wo_a.scale");
        for (int r = 0; r < tile_m; ++r) {
            Vec xr(x.begin() + r * 512, x.begin() + (r + 1) * 512);
            qdq(xr);
            Vec yr(256, 0.0f);
            for (int g = 0; g < 8; ++g) {
                reference_gemv("F8_E4M3",
                               w_all.data() + size_t(g * 32) * 64u,
                               sc_all.data() + size_t(g) * 2u,
                               xr.data() + g * 64,
                               yr.data() + g * 32,
                               32, 64);
            }
            round_bf(yr);
            for (int j = 0; j < 256; ++j) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &y_tiled[size_t(r) * 256u + size_t(j)], 4);
                std::memcpy(&b, &yr[size_t(j)], 4);
                assert(a == b);
            }
        }

        // 2. BF16 fp32=true
        Vec xg(size_t(tile_m) * 64u);
        for (size_t i = 0; i < xg.size(); ++i) xg[i] = bf(std::cos(float(i) * 0.21f));
        Vec yg_tiled;
        linear_local_tiled_grouped(
            "gate", xg.data(), tile_m, 1, true, false,
            yg_tiled, scr, comp_s, stats,
            [&](const std::string &k) -> const TensorMeta & { return st.info(k); },
            [&](const std::string &k, size_t off, size_t n) { return st.get(k, off, n); });
        const auto &wg = st.data.at("gate.weight");
        for (int r = 0; r < tile_m; ++r) {
            Vec yr(64, 0.0f);
            reference_gemv("BF16", wg.data(), nullptr, xg.data() + r * 64, yr.data(), 64, 64);
            for (int j = 0; j < 64; ++j) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &yg_tiled[size_t(r) * 64u + size_t(j)], 4);
                std::memcpy(&b, &yr[size_t(j)], 4);
                assert(a == b);
            }
        }
    }
    std::cout << "PASS local_tiled_grouped_parity (tile_m=1,2,3,7,17,63,64; grouped-FP8 + BF16-FP32)\n";
}

// Verify causality of run_tiled_phase1_layer: mutating future row k must not affect any row < k!
struct CausalAuditHooks {
    int D_ = 64, HD_ = 64, QL_ = 32, QF_ = 128, WM_ = 64, WG_ = 2;
    SynthStore st;
    std::vector<Vec> h;
    std::vector<Vec> x_ffn;
    std::vector<Vec> kv_hist;
    std::vector<int> attend_order;
    std::vector<int> route_order;
    std::vector<std::vector<std::pair<int, float>>> routes;
    bool wq_uploaded = false, wo_uploaded = false;
    int prompt_width_val = 0;

    CausalAuditHooks(int len, uint32_t seed) : h(len, Vec(H * 64)), x_ffn(len), routes(len) {
        st.add_fp8("layers.2.attn.wq_a", QL_, D_, 1);
        st.add_fp8("layers.2.attn.wq_b", QF_, QL_, 2);
        st.add_fp8("layers.2.attn.wkv", HD_, D_, 3);
        st.add_fp8("layers.2.attn.wo_a", WM_, QF_ / WG_, 4);
        st.add_fp8("layers.2.attn.wo_b", D_, WM_, 5);
        st.add_bf16("layers.2.ffn.gate", 384, D_, 6);
        uint32_t s = seed;
        for (int i = 0; i < len; ++i) {
            for (int j = 0; j < H * D_; ++j) {
                s = s * 1664525u + 1013904223u;
                h[i][j] = bf(float(int(s >> 24) - 128) / 128.0f);
            }
        }
    }

    int dim() const { return D_; }
    int head_dim() const { return HD_; }
    int q_lora_dim() const { return QL_; }
    int q_full_dim() const { return QF_; }
    int kv_dim() const { return HD_; }
    int wo_mid_dim() const { return WM_; }
    int wo_groups() const { return WG_; }

    void load_h(int local, Vec &dst) { dst = h[local]; }
    void store_h(int local, const Vec &src) { h[local] = src; }
    void engram(const std::string &, int, Vec &, int) {}
    void observe_pre_attn(int, int, int, const Vec &) {}

    Mix mix_attn(const std::string &, int, int, const Vec &) {
        Mix m;
        m.pre = {0.25f, 0.25f, 0.25f, 0.25f};
        m.post = {0.5f, 0.5f, 0.5f, 0.5f};
        m.comb.assign(16, 0.25f);
        return m;
    }
    Vec collapse_and_norm_attn(const std::string &, int, const Vec &v) {
        Vec out(D_, 0.0f);
        for (int a = 0; a < H; ++a)
            for (int i = 0; i < D_; ++i) out[i] += 0.25f * v[a * D_ + i];
        round_bf(out);
        return norm(out, Vec(D_, 1.0f));
    }
    Vec project_wq_a_and_norm(const std::string &ap, const Vec &a) {
        Vec x = a; qdq(x);
        Vec y(QL_);
        reference_gemv("F8_E4M3", st.data.at(ap + "wq_a.weight").data(),
                       st.data.at(ap + "wq_a.scale").data(), x.data(), y.data(), QL_, D_);
        round_bf(y);
        return norm(y, Vec(QL_, 1.0f));
    }
    void project_wq_a_tiled_and_norm(const std::string &ap, const float *a_flat, int tile_m,
                                     std::vector<Vec> &qr_out, TiledPhase1Scratch &scr) {
        double cs = 0; TiledPhase1LocalStats ls{};
        linear_local_tiled_grouped(ap + "wq_a", a_flat, tile_m, 1, false, false,
            scr.local_y_flat, scr, cs, ls,
            [&](const std::string &k) -> const TensorMeta & { return st.info(k); },
            [&](const std::string &k, size_t o, size_t n) { return st.get(k, o, n); });
        for (int r = 0; r < tile_m; ++r) {
            const float *p = scr.local_y_flat.data() + size_t(r) * size_t(QL_);
            qr_out[r] = norm(Vec(p, p + QL_), Vec(QL_, 1.0f));
        }
    }
    Vec project_wkv_and_norm(const std::string &ap, const Vec &a) {
        Vec x = a; qdq(x);
        Vec y(HD_);
        reference_gemv("F8_E4M3", st.data.at(ap + "wkv.weight").data(),
                       st.data.at(ap + "wkv.scale").data(), x.data(), y.data(), HD_, D_);
        round_bf(y);
        return norm(y, Vec(HD_, 1.0f));
    }
    void project_wkv_tiled_and_norm(const std::string &ap, const float *a_flat, int tile_m,
                                    std::vector<Vec> &kv_out, TiledPhase1Scratch &scr) {
        double cs = 0; TiledPhase1LocalStats ls{};
        linear_local_tiled_grouped(ap + "wkv", a_flat, tile_m, 1, false, false,
            scr.local_y_flat, scr, cs, ls,
            [&](const std::string &k) -> const TensorMeta & { return st.info(k); },
            [&](const std::string &k, size_t o, size_t n) { return st.get(k, o, n); });
        for (int r = 0; r < tile_m; ++r) {
            const float *p = scr.local_y_flat.data() + size_t(r) * size_t(HD_);
            kv_out[r] = norm(Vec(p, p + HD_), Vec(HD_, 1.0f));
        }
    }
    bool prepare_peer_upload_main_thread(uint32_t slot, const std::string &name, int, int,
                                         Bytes &w_up, Bytes &s_up) {
        bool &flag = (slot % 2u) ? wo_uploaded : wq_uploaded;
        if (flag) return false;
        w_up = st.data.at(name + ".weight");
        s_up = st.data.at(name + ".scale");
        return true;
    }
    void peer_project_tiled_exec(uint32_t slot, const std::string &name, const float *x_qdq,
                                 float *y_out, int tile_m, int rows, int cols,
                                 bool do_upload, const Bytes &, const Bytes &) {
        if (do_upload) ((slot % 2u) ? wo_uploaded : wq_uploaded) = true;
        reference_batch("F8_E4M3", st.data.at(name + ".weight").data(),
                        st.data.at(name + ".scale").data(), x_qdq, y_out, tile_m, rows, cols);
        for (size_t i = 0; i < size_t(tile_m) * size_t(rows); ++i) y_out[i] = bf(y_out[i]);
    }
    void record_overlap_wkv(double) {}
    Vec attend_causal_row(const std::string &, int, int local, int gpos,
                          const Vec &, const Vec &, const Vec &q_row, Vec &&kv_row) {
        attend_order.push_back(gpos);
        assert(int(kv_hist.size()) == local);
        qdq(kv_row);
        kv_hist.push_back(std::move(kv_row));
        // Causal dot-weighted average strictly over kv_hist[0..local]
        Vec o(QF_, 0.0f);
        for (int h_i = 0; h_i < QF_ / HD_; ++h_i) {
            for (size_t k = 0; k < kv_hist.size(); ++k) {
                float d = dot(q_row.data() + h_i * HD_, kv_hist[k].data(), HD_) / 8.0f;
                float w = bf(sigmoid(d));
                for (int j = 0; j < HD_; ++j)
                    o[h_i * HD_ + j] = bf(o[h_i * HD_ + j] + w * kv_hist[k][j]);
            }
        }
        return o;
    }
    void clear_prompt_width() { prompt_width_val = 0; }
    Vec project_wo_a_single(const std::string &ap, Vec &&o_row, int groups) {
        qdq(o_row);
        Vec y(WM_);
        int rpg = WM_ / groups, cpg = QF_ / groups;
        for (int g = 0; g < groups; ++g) {
            reference_gemv("F8_E4M3",
                           st.data.at(ap + "wo_a.weight").data() + size_t(g * rpg) * size_t(cpg),
                           st.data.at(ap + "wo_a.scale").data() + size_t(g * (rpg / 32)) * size_t(cpg / 32),
                           o_row.data() + g * cpg, y.data() + g * rpg, rpg, cpg);
        }
        round_bf(y);
        return y;
    }
    void project_wo_a_tiled(const std::string &ap, const float *o_flat, int tile_m, int groups,
                            Vec &wo_out, TiledPhase1Scratch &scr) {
        double cs = 0; TiledPhase1LocalStats ls{};
        linear_local_tiled_grouped(ap + "wo_a", o_flat, tile_m, groups, false, false,
            wo_out, scr, cs, ls,
            [&](const std::string &k) -> const TensorMeta & { return st.info(k); },
            [&](const std::string &k, size_t o, size_t n) { return st.get(k, o, n); },
            true);
    }
    Vec expand_mix(const Mix &att, const Vec &v_cur, const float *attn_out_row, int dim_v) {
        Vec out(H * dim_v);
        for (int b = 0; b < H; ++b)
            for (int i = 0; i < dim_v; ++i) {
                float y = 0;
                for (int a = 0; a < H; ++a) y += att.comb[a * H + b] * v_cur[a * dim_v + i];
                out[b * dim_v + i] = bf(y + att.post[b] * attn_out_row[i]);
            }
        return out;
    }
    void update_carry_ffn(const std::string &, int, const Vec &) {}
    Vec collapse_and_norm_ffn(const std::string &, const Mix &att, const Vec &v_cur) {
        Vec x(D_, 0.0f);
        for (int a = 0; a < H; ++a)
            for (int i = 0; i < D_; ++i) x[i] += att.pre[a] * v_cur[a * D_ + i];
        round_bf(x);
        return norm(x, Vec(D_, 1.0f));
    }
    void store_x_ffn(int local, const Vec &x_cur) { x_ffn[local] = x_cur; }
    std::vector<std::pair<int, float>> route_ffn_single(const std::string &lp, const Vec &x_cur) {
        Vec sc(384);
        reference_gemv("BF16", st.data.at(lp + "ffn.gate.weight").data(), nullptr,
                       x_cur.data(), sc.data(), 384, D_);
        return route(sc, Vec(384, 0.0f));
    }
    void record_route(int, int local, int gpos, const Mix &, const Vec &, const Vec &,
                      const std::vector<std::pair<int, float>> &ids) {
        route_order.push_back(gpos);
        routes[local] = ids;
    }
    void route_ffn_tiled_and_record(const std::string &lp, int lay, int base_pos, int t0_pos, int tile_m,
                                    const float *x_flat, const std::vector<Vec> &x_rows,
                                    const std::vector<Mix> &att_rows, TiledPhase1Scratch &scr) {
        double cs = 0; TiledPhase1LocalStats ls{};
        linear_local_tiled_grouped(lp + "ffn.gate", x_flat, tile_m, 1, true, false,
            scr.local_y_flat, scr, cs, ls,
            [&](const std::string &k) -> const TensorMeta & { return st.info(k); },
            [&](const std::string &k, size_t o, size_t n) { return st.get(k, o, n); });
        Vec unused;
        for (int r = 0; r < tile_m; ++r) {
            const float *p = scr.local_y_flat.data() + size_t(r) * 384u;
            auto ids = route(Vec(p, p + 384u), Vec(384, 0.0f));
            record_route(lay, t0_pos + r, base_pos + t0_pos + r, att_rows[r], unused, x_rows[r], ids);
        }
    }
};

void test_causal_and_partial_tiles() {
    for (int N : {1, 2, 7, 15, 65}) {
        // Baseline: T = 1 serial
        CausalAuditHooks ref(N, 777);
        TiledPeerConfig ref_cfg{TiledPeerMode::PeerSerial, 1};
        TiledPhase1Scratch ref_scr;
        run_tiled_phase1_layer<CausalAuditHooks, Mix>(ref, ref_cfg, ref_scr, 2, 0, N);

        for (TiledPeerMode mode : {TiledPeerMode::PeerSerial, TiledPeerMode::PeerOverlap, TiledPeerMode::PeerAndLocalDense}) {
            for (int T : {1, 3, 8, 64}) {
                CausalAuditHooks dut(N, 777);
                TiledPeerConfig cfg{mode, T};
                TiledPhase1Scratch scr;
                run_tiled_phase1_layer<CausalAuditHooks, Mix>(dut, cfg, scr, 2, 0, N);

                // 1. Ascending attend_order and route_order
                assert(dut.attend_order == ref.attend_order);
                assert(dut.route_order == ref.route_order);
                // 2. Bitwise exact h, x_ffn, routes
                for (int i = 0; i < N; ++i) {
                    assert(dut.routes[i] == ref.routes[i]);
                    assert(std::memcmp(dut.h[i].data(), ref.h[i].data(), dut.h[i].size() * 4) == 0);
                    assert(std::memcmp(dut.x_ffn[i].data(), ref.x_ffn[i].data(), dut.x_ffn[i].size() * 4) == 0);
                }
            }
        }

        // 3. Strict future-mutation causality test inside a single tile (N=15, T=16, mutate row 7 -> rows 0..6 bitwise identical!)
        if (N == 15) {
            CausalAuditHooks mut(N, 777);
            for (auto &v : mut.h[7]) v = bf(-v * 3.0f + 1.5f);
            TiledPeerConfig cfg{TiledPeerMode::PeerAndLocalDense, 16};
            TiledPhase1Scratch scr;
            run_tiled_phase1_layer<CausalAuditHooks, Mix>(mut, cfg, scr, 2, 0, N);
            for (int i = 0; i < 7; ++i) {
                assert(mut.routes[i] == ref.routes[i]);
                assert(std::memcmp(mut.h[i].data(), ref.h[i].data(), mut.h[i].size() * 4) == 0);
                assert(std::memcmp(mut.x_ffn[i].data(), ref.x_ffn[i].data(), mut.x_ffn[i].size() * 4) == 0);
            }
            // And row 7 itself MUST differ
            assert(std::memcmp(mut.h[7].data(), ref.h[7].data(), mut.h[7].size() * 4) != 0);
        }
    }
    std::cout << "PASS causal_and_partial_tiles (N=1,2,7,15,65 x modes x T=1,3,8,64 + future-mutation invariance)\n";
}

void test_edit_draft_counterexamples() {
    using V = std::vector<int>;
    // Counterexample 1: 1-token deletion after copied run causes duplicate-token proposal [26, 26, 27, 28, 29] -> 0/4 accepted!
    {
        V p{0, 128803, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 128804, 128822};
        EditDraft d(p);
        auto g0 = d.propose(p, 21, 16);
        assert(g0 == V({22, 23, 24, 25, 26, 27, 28, 29, 30}));
        // Target deletes 25: accepts 22,23,24, rejects 25 with 26 -> used=4
        d.committed(4);
        V h = p; h.insert(h.end(), {21, 22, 23, 24});
        auto g1 = d.propose(h, 26, 16);
        // EditDraft proposes 26 right after anchor=26!
        assert(g1 == V({26, 27, 28, 29}));
        std::cout << "COUNTEREXAMPLE 1 (1-tok deletion): anchor=26 -> EditDraft proposes [26,27,28,29] (duplicate token, 0/4 accepted)\n";
    }
    // Counterexample 2: 1-token insertion after copied run skips prompt[cursor] -> 0/4 accepted, then 0 proposed on next call!
    {
        V p{0, 128803, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 128804, 128822};
        EditDraft d(p);
        d.propose(p, 21, 16);
        d.committed(4); // target inserted 501 before 25
        V h = p; h.insert(h.end(), {21, 22, 23, 24});
        auto g1 = d.propose(h, 501, 16);
        assert(g1 == V({26, 27, 28, 29})); // skips 25!
        d.committed(1); // 0/4 accepted, target emits 25
        h.push_back(501);
        auto g2 = d.propose(h, 25, 16);
        assert(g2.empty()); // refuses best==1 when history.size() != prompt.size(), stalls another full call!
        std::cout << "COUNTEREXAMPLE 2 (1-tok insertion): anchor=501 -> proposes [26,27,28,29] skipping 25 (0/4), then anchor=25 -> [] (stalls)\n";
    }
    // Counterexample 3: Early EOS inside user_span (sentence deletion) still causes full 16-token EOS overshoot!
    {
        V p{0, 128803, 21, 22, 23, 24, 16, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 16, 128804, 128822};
        EditDraft d(p);
        auto g0 = d.propose(p, 21, 16);
        // Suppose target outputs [21,22,23,24,16, EOS] -> accepts 22,23,24, rejects 40... wait:
        // If call 0 had limit=4 (or span was 17 toks before 16), cursor lands on 16:
        d.committed(4); // suppose 21..24 accepted and bonus=16 -> cursor lands at index 6 (token 16)
        V h = p; h.insert(h.end(), {21, 22, 23, 24});
        auto g1 = d.propose(h, 16, 16);
        assert(g1.size() == 16 && g1[0] == 40); // proposes 16 tokens of deleted sentence 2 right into EOS!
        std::cout << "COUNTEREXAMPLE 3 (early EOS inside user_span): anchor=16 -> proposes 16 tokens [40..55] into EOS (0/16 accepted)\n";
    }
    // Counterexample 4: First-token unique match inside the instruction part of user_span proposes 16 instruction tokens!
    {
        // "<User> Replace old with NEW in: a b c ... <Assistant>"
        V p{0, 128803, 900, 901, 902, 777, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 901, 128804, 128822};
        EditDraft d(p);
        // First output token is 777 ("NEW"), which only appears once inside the instruction!
        auto g0 = d.propose(p, 777, 16);
        assert(g0.size() == 16 && g0[0] == 903); // proposes 16 tokens of the instruction!
        std::cout << "COUNTEREXAMPLE 4 (instruction-span collision on first token): anchor=777 -> proposes 16 instruction tokens [903..918]\n";
    }
    // Counterexample 5: Multi-turn prompt where passage is in Turn 1 and edit instruction is in Turn 2 -> EditDraft never sees Turn 1!
    {
        V p{0, 128803, 21, 22, 23, 24, 25, 26, 27, 28, 128804, 128822, 99, 128803, 900, 901, 902, 128804, 128822};
        EditDraft d(p);
        assert(d.propose(p, 21, 16).empty());
        V h = p; h.insert(h.end(), {21, 22, 23});
        assert(d.propose(h, 24, 16).empty()); // completely blind to Turn 1 passage!
        std::cout << "COUNTEREXAMPLE 5 (multi-turn edit): Turn 1 passage ignored because EditDraft searches only last 128803..128804 span\n";
    }
}

} // namespace

int main() {
    test_local_tiled_grouped_parity();
    test_causal_and_partial_tiles();
    test_edit_draft_counterexamples();
    return 0;
}
