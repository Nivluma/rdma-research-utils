#include "checkpoint.hpp"
#include "cpu_reference.hpp"
#include "projection_metal.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>

namespace probe {
namespace {

using track_b::Activation;
using track_b::Format;
using track_b::Matrix;
using track_b::Role;
namespace ref = ink::deepseek1214::cpu_ref;

constexpr unsigned max_samples = 4;
constexpr unsigned max_repeats = 5;

struct Arm {
    std::string_view name;
    Format format;
    bool correction;
    bool native_down = false;

    Format for_role(Role role) const { return native_down && role == Role::W2 ? Format::Native : format; }
};

constexpr Arm arms[]{
    {"native", Format::Native, false},
    {"cb2", Format::Codebook2, false},
    {"cb2-corrected", Format::Codebook2, true},
    {"cb3", Format::Codebook3, false},
    {"cb3-corrected", Format::Codebook3, true},
    {"int2", Format::Int2, false},
    {"int3", Format::Int3, false},
    {"mixed", Format::Codebook3, true, true},
};

constexpr std::string_view usage =
    "Usage: ./build/probe --mock DIR --sample L:E [--sample L:E ...] [--format ARM ...] [--activations FILE]\n"
    "       ./build/probe --checkpoint DIR --coordinator-deadline UNIX_SECONDS --sample L:E [--sample L:E ...]\n"
    "                     [--format ARM ...] [--activations FILE] [--metal-repeats 1..5] [--sol-shader FILE]\n"
    "Arms: native cb2 cb2-corrected cb3 cb3-corrected int2 int3 mixed. Default: all.\n";

struct Options {
    bool mock{};
    fs::path root, activations;
    std::string sol_shader = "../sol/track_b.metal";
    Guard guard;
    unsigned repeats = 1;
    std::vector<Sample> samples;
    std::vector<const Arm *> formats;
};

std::uint64_t number(std::string_view token) {
    std::uint64_t value = 0;
    const auto result = std::from_chars(token.data(), token.data() + token.size(), value);
    require(result.ec == std::errc{} && result.ptr == token.data() + token.size(), "expected unsigned integer");
    return value;
}

Options parse(int argc, char **argv) {
    require(argc >= 3, "supply a mode, a directory and at least one --sample");
    Options opt;
    const std::string_view mode = argv[1];
    require(mode == "--mock" || mode == "--checkpoint", "expected --mock or --checkpoint as first argument");
    opt.mock = mode == "--mock";
    opt.root = argv[2];
    bool has_repeats = false, has_shader = false;
    for (int i = 3; i < argc; i += 2) {
        require(i + 1 < argc && argv[i + 1][0] != '\0', "missing option value");
        const std::string_view flag = argv[i], value = argv[i + 1];
        if (flag == "--sample") {
            const auto split = value.find(':');
            require(split != std::string_view::npos, "sample must be layer:expert");
            const auto layer = number(value.substr(0, split));
            const auto expert = number(value.substr(split + 1));
            require(layer < 40 && expert < 384 && opt.samples.size() < max_samples,
                    "sample bounds are 1..4 distinct layer:expert pairs with layer 0..39 and expert 0..383");
            require(std::none_of(opt.samples.begin(), opt.samples.end(), [&](const auto &s) {
                return s.layer == layer && s.expert == expert;
            }), "duplicate expert sample");
            opt.samples.push_back({static_cast<std::uint16_t>(layer), static_cast<std::uint16_t>(expert)});
        } else if (flag == "--format") {
            const auto arm = std::find_if(std::begin(arms), std::end(arms), [&](const auto &a) { return a.name == value; });
            require(arm != std::end(arms) && std::find(opt.formats.begin(), opt.formats.end(), arm) == opt.formats.end(),
                    "unknown or duplicate format arm");
            opt.formats.push_back(arm);
        } else if (flag == "--activations") {
            require(opt.activations.empty(), "duplicate --activations");
            opt.activations = value;
        } else if (flag == "--coordinator-deadline") {
            require(!opt.mock && !opt.guard.deadline, "deadline requires checkpoint mode and may be supplied once");
            opt.guard.deadline = number(value);
            require(opt.guard.deadline != 0, "coordinator deadline must be positive");
        } else if (flag == "--metal-repeats") {
            const auto repeats = number(value);
            require(!opt.mock && !has_repeats && repeats >= 1 && repeats <= max_repeats,
                    "Metal repeats require checkpoint mode and a count from 1 through 5");
            opt.repeats = static_cast<unsigned>(repeats);
            has_repeats = true;
        } else if (flag == "--sol-shader") {
            require(!opt.mock && !has_shader, "Sol shader override requires checkpoint mode and may be supplied once");
            opt.sol_shader = value;
            has_shader = true;
        } else {
            throw std::invalid_argument("unknown option: " + std::string(flag));
        }
    }
    require(!opt.samples.empty(), "at least one explicit --sample required");
    if (opt.formats.empty())
        for (const auto &arm : arms) opt.formats.push_back(&arm);

    require(opt.mock || opt.guard.deadline, "checkpoint mode requires a coordinator deadline");
    opt.guard.check();
#if !defined(PROBE_WITH_METAL) || !defined(__APPLE__)
    require(opt.mock, "checkpoint mode requires the Mac Metal build");
#endif
    return opt;
}

std::string quoted(std::string_view value) {
    std::string out = "\"";
    for (const unsigned char c : value) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += static_cast<char>(c);
        } else if (c < 32) {
            out += "\\u00";
            out += "0123456789abcdef"[c >> 4];
            out += "0123456789abcdef"[c & 15];
        } else {
            out += static_cast<char>(c);
        }
    }
    return out + '"';
}

void reads(std::ostream &out, const ReadCounts &counts) {
    out << "{\"requests\":" << counts.requests << ",\"pread_calls\":" << counts.pread_calls
        << ",\"bytes\":" << counts.bytes << '}';
}

template<class T> void nullable(std::ostream &out, std::optional<T> value) {
    if (value) out << *value;
    else out << "null";
}

void coordinates(std::ostream &out, const Checkpoint::MatrixPlan &plan) {
    out << "\"layer\":" << plan.id.layer << ",\"expert\":" << plan.id.expert
        << ",\"role\":\"w" << static_cast<unsigned>(plan.id.role) << "\",\"rows\":" << plan.rows
        << ",\"cols\":" << plan.cols;
}

json::Value load_activations(const Options &options) {
    if (options.activations.empty()) return {};
    options.guard.check();
    const Fd fd(::open(options.activations.c_str(), file_flags));
    const auto size = regular_size(fd, "activation file");
    require(size > 0 && size <= (256u << 10), "activation file size limit is 256 KiB");
    ReadCounts ignored;
    auto value = json::parse(read_text(fd, 0, size, ignored, options.guard, "activation file"));
    require(value.is_object() && value.obj.size() == 2 && value.contains("gate_up") && value.contains("down"),
            "activation file must contain gate_up and down vectors");
    return value;
}

Activation make_inputs(std::uint32_t cols, unsigned seed, const json::Value &supplied) {
    std::mt19937 rng(seed);
    std::vector<float> v(cols);
    for (auto &x : v) x = (static_cast<int>(rng() % 129) - 64) / 64.0f;
    if (!supplied.is_null()) {
        require(supplied.is_array() && supplied.arr.size() == cols, "wrong external activation vector length");
        for (const auto &value : supplied.arr) {
            const double n = value.as_double(std::numeric_limits<double>::quiet_NaN());
            require(std::isfinite(n) && std::abs(n) <= std::numeric_limits<float>::max(),
                    "external activation must be a finite FP32 number");
            v.push_back(static_cast<float>(n));
        }
    }
    return Activation::quantize(supplied.is_null() ? 1 : 2, cols, v);
}

std::vector<double> raw_native(const Checkpoint::MatrixPlan &plan, const RawMatrix &raw,
                               const Activation &x) {
    std::vector<float> dequantized(x.codes().size());
    for (std::size_t k = 0; k < dequantized.size(); ++k)
        dequantized[k] = ref::decode_e4m3fn(x.codes()[k]) * ref::decode_e8m0(x.scales()[k / 32]);
    std::vector<double> oracle(std::size_t(plan.rows) * x.rows());
    std::vector<float> scratch(oracle.size());
    ref::matmul_mxfp4_ref(dequantized.data(), raw.nibbles.data(), raw.scales.data(), scratch.data(),
                          x.rows(), plan.rows, plan.cols, 1, 0, oracle.data());
    return oracle;
}

template<class T, class Dot>
std::vector<T> project(const Matrix &matrix, const Activation &x, Dot dot) {
    std::vector<T> values(std::size_t(matrix.rows()) * x.rows());
    for (std::uint32_t m = 0; m < x.rows(); ++m)
        for (std::uint32_t n = 0; n < matrix.rows(); ++n)
            values[std::size_t(m) * matrix.rows() + n] = dot(matrix, n, x, m);
    return values;
}

struct Error {
    double max_abs{}, rmse{}, ref_l2{}, ref_max_abs{};
    std::optional<double> relative_l2;

    bool agrees() const {
        // FP32 reductions and denormal behavior can differ across execution paths.
        return (rmse <= 1e-7 || (relative_l2 && *relative_l2 <= 2e-5)) &&
               max_abs <= 1e-7 + 5e-5 * ref_max_abs;
    }
};

template<class A, class B>
Error error(const std::vector<A> &actual, const std::vector<B> &reference, std::size_t offset, std::size_t count) {
    require(actual.size() == reference.size(), "projection result size mismatch");
    Error result;
    double squared_error = 0, squared_signal = 0;
    for (std::size_t i = offset; i < offset + count; ++i) {
        const double a = actual[i], b = reference[i];
        require(std::isfinite(a) && std::isfinite(b), "nonfinite projection result");
        const auto delta = a - b;
        result.max_abs = std::max(result.max_abs, std::abs(delta));
        result.ref_max_abs = std::max(result.ref_max_abs, std::abs(b));
        squared_error += delta * delta;
        squared_signal += b * b;
    }
    result.rmse = std::sqrt(squared_error / count);
    result.ref_l2 = std::sqrt(squared_signal);
    if (squared_signal > 0) result.relative_l2 = std::sqrt(squared_error / squared_signal);
    return result;
}

void metric(std::ostream &out, const Error &e) {
    out << "{\"max_abs\":" << e.max_abs << ",\"rmse\":" << e.rmse << ",\"reference_l2\":" << e.ref_l2
        << ",\"relative_l2\":";
    nullable(out, e.relative_l2);
    out << '}';
}

struct Timing {
    double pack, scalar, packed_cpu;
};

bool report_format(const Checkpoint::MatrixPlan &plan, const Arm &arm, const Matrix &matrix, const Activation &x,
                   const Timing &time, const std::vector<double> &native, const std::vector<double> &scalar,
                   const std::vector<float> &cpu, const std::optional<MetalResult> &metal, unsigned repeats,
                   std::uint64_t shared_native_bytes) {
    std::ostringstream out;
    out << std::setprecision(12);
    bool pass = true;
    const auto format = arm.for_role(plan.id.role);
    const auto desc = matrix.descriptor();
    const auto code_end = desc.corrections ? desc.corrections : desc.scales;
    out << "{\"event\":\"format\",";
    coordinates(out, plan);
    out << ",\"arm\":" << quoted(arm.name) << ",\"format_id\":" << desc.format
        << ",\"correction_enabled\":" << (matrix.file()[14] ? "true" : "false")
        << ",\"bytes\":{\"codes\":" << code_end << ",\"codebook_metadata\":" << desc.scales - code_end
        << ",\"scales\":" << matrix.payload().size() - desc.scales
        << ",\"header\":" << matrix.file().size() - matrix.payload().size()
        << ",\"packed_payload\":" << matrix.payload().size() << ",\"packed_file\":" << matrix.file().size()
        << ",\"native_source_shared\":" << shared_native_bytes
        << ",\"checkpoint_read_bytes_during_arm\":0,\"packed_file_read_bytes\":0"
        << ",\"metal_weight_upload\":" << (metal ? matrix.payload().size() : 0)
        << "},\"seconds\":{\"pack_and_validate\":" << time.pack << ",\"packed_fp64_scalar\":" << time.scalar
        << ",\"packed_fp32_cpu\":" << time.packed_cpu << ",\"metal\":";
    if (metal) {
        out << "{\"prepare\":" << metal->prepare_seconds << ",\"warmup_wall\":" << metal->warmup_wall_seconds
            << ",\"median_wall\":" << metal->median_wall_seconds << ",\"repeats\":" << repeats << ",\"median_gpu\":";
        nullable(out, metal->median_gpu_seconds > 0 ? std::optional(metal->median_gpu_seconds) : std::nullopt);
        out << '}';
    } else {
        out << "null";
    }
    out << "},\"activations\":[";
    for (std::uint32_t i = 0; i < x.rows(); ++i) {
        const auto offset = std::size_t(i) * plan.rows;
        const auto quantization = error(scalar, native, offset, plan.rows);
        const auto cpu_parity = error(cpu, scalar, offset, plan.rows);
        pass &= cpu_parity.agrees() && (format != Format::Native || quantization.agrees());
        if (i) out << ',';
        out << "{\"source\":" << quoted(i == 0 ? "synthetic_mt19937" : "externally_supplied")
            << ",\"route_weight\":1,\"packed_fp64_vs_native_raw_fp64\":";
        metric(out, quantization);
        out << ",\"packed_cpu_vs_packed_fp64\":";
        metric(out, cpu_parity);
        out << ",\"metal_vs_packed_fp64\":";
        if (metal) {
            const auto gpu_parity = error(metal->values, scalar, offset, plan.rows);
            pass &= gpu_parity.agrees();
            metric(out, gpu_parity);
        } else {
            out << "null";
        }
        out << ",\"metal_vs_packed_cpu\":";
        if (metal) metric(out, error(metal->values, cpu, offset, plan.rows));
        else out << "null";
        out << '}';
    }
    out << "],\"parity_pass\":" << (pass ? "true" : "false") << '}';
    std::cout << out.str() << std::endl;
    return pass;
}

int run(const Options &options) {
    const auto [hidden, middle] = Checkpoint::dimensions(options.mock);
    const auto supplied = load_activations(options);
    if (!supplied.is_null())
        require(!supplied["gate_up"].is_null() && !supplied["down"].is_null(), "activation vectors are required");
    const auto gate_up = make_inputs(hidden, 1214, supplied["gate_up"]);
    const auto down = make_inputs(middle, 1215, supplied["down"]);
    const auto start = Clock::now();
    const auto disk_before_headers = options.mock ? std::nullopt : process_disk_read_bytes();
    const Checkpoint checkpoint(options.root, options.mock, options.samples, options.guard);
    const auto disk_headers = options.mock ? std::nullopt : disk_delta(disk_before_headers, process_disk_read_bytes());
    const auto meta_seconds = seconds(start);

#ifdef PROBE_WITH_METAL
    std::unique_ptr<MetalProjection> projector;
#endif
    std::string device;
    std::optional<double> metal_setup;
#ifdef PROBE_WITH_METAL
    if (!options.mock) {
        options.guard.check();
        const auto metal_start = Clock::now();
        projector = std::make_unique<MetalProjection>(options.sol_shader, "projection.metal");
        metal_setup = seconds(metal_start);
        device = projector->device_name();
    }
#endif
    options.guard.check();
    auto &out = std::cout;
    out << "{\"event\":\"setup\",\"schema\":1,\"weights\":"
        << quoted(options.mock ? "synthetic_mock_safetensors" : "native_deepseek_1214") << ",\"revision\":";
    if (options.mock) out << "null";
    else out << quoted(revision);
    out << ",\"projection\":\"independent_unweighted_fp32\",\"sample_count\":" << options.samples.size()
        << ",\"shards_opened\":" << checkpoint.shard_count() << ",\"f_nocache_shards\":" << checkpoint.nocache_shard_count()
        << ",\"metadata_reads\":";
    reads(out, checkpoint.metadata_reads);
    out << ",\"metadata_seconds\":" << meta_seconds << ",\"metadata_process_disk_read_bytes_delta\":";
    nullable(out, disk_headers);
    out << ",\"metal_device\":";
    if (device.empty()) out << "null";
    else out << quoted(device);
    out << ",\"metal_pipeline_seconds\":";
    nullable(out, metal_setup);
    out << '}' << std::endl;

    ReadCounts total;
    bool pass = true;
    for (const auto &plan : checkpoint.plans) {
        options.guard.check();
        const auto &x = plan.id.role == Role::W2 ? down : gate_up;
        const auto disk_before = options.mock ? std::nullopt : process_disk_read_bytes();
        const auto read_start = Clock::now();
        ReadCounts counts;
        const auto raw = checkpoint.load(plan, counts);
        const auto read_seconds = seconds(read_start);
        const auto disk_payload = options.mock ? std::nullopt : disk_delta(disk_before, process_disk_read_bytes());
        total.bytes += counts.bytes;
        total.requests += counts.requests;
        total.pread_calls += counts.pread_calls;

        options.guard.check();
        const auto raw_start = Clock::now();
        const auto native = raw_native(plan, raw, x);
        options.guard.check();
        out << "{\"event\":\"source_read\",";
        coordinates(out, plan);
        out << ",\"weight_bytes\":" << raw.nibbles.size() << ",\"scale_bytes\":" << raw.scales.size()
            << ",\"payload_reads\":";
        reads(out, counts);
        out << ",\"process_disk_read_bytes_delta\":";
        nullable(out, disk_payload);
        out << ",\"read_seconds\":" << read_seconds << ",\"native_raw_fp64_seconds\":" << seconds(raw_start)
            << '}' << std::endl;

        for (const auto *arm : options.formats) {
            options.guard.check();
            const auto format = arm->for_role(plan.id.role);
            const auto pack_start = Clock::now();
            const auto matrix = Matrix::pack(plan.id, plan.rows, plan.cols, format,
                                             arm->correction && format != Format::Native, raw.nibbles, raw.scales);
            Timing time{seconds(pack_start), 0, 0};
            options.guard.check();
            const auto scalar_start = Clock::now();
            const auto scalar = project<double>(matrix, x, track_b::oracle_dot);
            time.scalar = seconds(scalar_start);
            options.guard.check();
            const auto cpu_start = Clock::now();
            const auto cpu = project<float>(matrix, x, track_b::packed_dot);
            time.packed_cpu = seconds(cpu_start);
            options.guard.check();
            std::optional<MetalResult> metal;
#ifdef PROBE_WITH_METAL
            if (projector) metal = projector->run(matrix, x, options.repeats);
#endif
            options.guard.check();
            pass &= report_format(plan, *arm, matrix, x, time, native, scalar, cpu, metal, options.repeats, counts.bytes);
        }
    }
    options.guard.check();
    out << "{\"event\":\"summary\",\"matrix_count\":" << checkpoint.plans.size()
        << ",\"format_record_count\":" << checkpoint.plans.size() * options.formats.size()
        << ",\"checkpoint_payload_reads\":";
    reads(out, total);
    out << ",\"parity_pass\":" << (pass ? "true" : "false") << '}' << std::endl;
    require(bool(out), "could not write JSONL output");
    return pass ? 0 : 2;
}

} // namespace
} // namespace probe

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << probe::usage;
        return 0;
    }
    try {
        std::cout << std::setprecision(12);
        return probe::run(probe::parse(argc, argv));
    } catch (const std::exception &e) {
        std::cerr << "{\"event\":\"error\",\"message\":" << probe::quoted(e.what()) << "}\n";
        return 1;
    }
}
