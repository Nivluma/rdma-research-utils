#pragma once

#include "json.hpp"
#include "track_b.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#include <libproc.h>
#include <sys/resource.h>
#endif

namespace probe {

using Clock = std::chrono::steady_clock;
using Bytes = std::vector<track_b::Byte>;
namespace fs = std::filesystem;

inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

inline void require(bool ok, std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

struct Guard {
    std::uint64_t deadline{}; // Unix seconds. Zero is used exclusively for mock mode.

    void check() const {
        if (!deadline) return;
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        const auto epoch = std::chrono::duration_cast<std::chrono::seconds>(now).count();
        require(epoch >= 0 && static_cast<std::uint64_t>(epoch) < deadline,
                "coordinator deadline expired");
    }
};

inline std::optional<std::uint64_t> process_disk_read_bytes() {
#ifdef __APPLE__
    struct rusage_info_v2 stats{};
    if (::proc_pid_rusage(::getpid(), RUSAGE_INFO_V2, reinterpret_cast<rusage_info_t *>(&stats)) == 0)
        return stats.ri_diskio_bytesread;
#endif
    return std::nullopt;
}

inline std::optional<std::uint64_t> disk_delta(std::optional<std::uint64_t> before,
                                               std::optional<std::uint64_t> after) {
    if (!before || !after || *after < *before) return std::nullopt;
    return *after - *before;
}

struct ReadCounts {
    std::uint64_t requests{}, pread_calls{}, bytes{};
};

class Fd {
public:
    explicit Fd(int fd) : fd_(fd) {}
    ~Fd() { if (fd_ >= 0) ::close(fd_); }
    Fd(Fd &&other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    Fd &operator=(Fd &&) = delete;
    int get() const { return fd_; }

private:
    int fd_;
};

inline std::uint64_t regular_size(const Fd &fd, std::string_view what) {
    struct stat st{};
    require(fd.get() >= 0 && ::fstat(fd.get(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0,
            "could not open regular file: " + std::string(what));
    return static_cast<std::uint64_t>(st.st_size);
}

inline void read_at(const Fd &fd, std::uint64_t offset, std::span<track_b::Byte> out,
                    ReadCounts &counts, const Guard &guard, std::string_view what) {
    ++counts.requests;
    while (!out.empty()) {
        guard.check();
        ++counts.pread_calls;
        const auto n = ::pread(fd.get(), out.data(), out.size(), static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, "short or failed pread: " + std::string(what));
        counts.bytes += n;
        offset += n;
        out = out.subspan(static_cast<std::size_t>(n));
    }
}

inline std::string read_text(const Fd &fd, std::uint64_t offset, std::size_t size,
                             ReadCounts &counts, const Guard &guard, std::string_view what) {
    std::string text(size, '\0');
    read_at(fd, offset, {reinterpret_cast<track_b::Byte *>(text.data()), text.size()}, counts, guard, what);
    return text;
}

inline constexpr int file_flags = O_RDONLY | O_CLOEXEC | O_NONBLOCK;
inline constexpr std::uint64_t max_metadata_bytes = 8u << 20;
inline constexpr std::uint64_t max_mock_shard_bytes = 256u << 10;
inline constexpr std::string_view revision = "1589ebaad349c28fa53ee02584ff0b48c1728522";

inline void verify_digest(const std::string &text, std::string_view expected, std::string_view what) {
#ifdef __APPLE__
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    require(CC_SHA256(text.data(), static_cast<CC_LONG>(text.size()), hash) != nullptr, "SHA-256 failed");
    std::string hex;
    for (const auto b : hash) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    require(hex == expected, "wrong pinned SHA-256: " + std::string(what));
#else
    (void)text;
    (void)expected;
    (void)what;
    throw std::logic_error("native checkpoint digest verification requires the Apple build");
#endif
}

struct ShardSpec { std::string_view name; std::uint64_t size; std::string_view digest; };
inline constexpr ShardSpec expected_shards[] = {
#include "layout.inc"
};

struct Dimensions {
    std::uint32_t hidden, intermediate;
};

struct Sample { std::uint16_t layer, expert; };
struct RawMatrix { Bytes nibbles, scales; };

class Checkpoint {
    struct Shard {
        Fd fd;
        std::uint64_t size, data_base;
        json::Value header;
        bool nocache;
    };

    struct Tensor {
        const Shard *shard;
        std::uint64_t offset;
        std::size_t bytes;
    };

public:
    struct MatrixPlan {
        track_b::Identity id;
        std::uint32_t rows, cols;
        Tensor weights, scales;
    };

    Checkpoint(const fs::path &root, bool mock, std::span<const Sample> samples, Guard guard)
        : guard_(guard), mock_(mock), dir_(open_directory(root, guard)) {
        const std::string name = "model.safetensors.index.json";
        const Fd file = open_file(name);
        const auto size = regular_size(file, name);
        require(size > 0 && size <= (mock_ ? max_mock_shard_bytes : max_metadata_bytes), "index size limit");
        const auto text = read_text(file, 0, size, metadata_reads, guard_, name);
        if (!mock_)
            verify_digest(text, "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e", name);
        const auto index = json::parse(text);
        require(!mock_ || index["probe_fixture"].as_str() == "sol-packed-probe-v1", "missing mock fixture marker");
        const auto &map = index["weight_map"];
        require(map.is_object() && !map.obj.empty(), "missing checkpoint weight_map");
        const auto [hidden, middle] = dimensions(mock_);
        for (const auto [layer, expert] : samples) {
            const auto prefix = "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert);
            for (unsigned role = 1; role <= 3; ++role) {
                const auto base = prefix + ".w" + std::to_string(role);
                const auto [rows, cols] = role == 2 ? std::pair{hidden, middle} : std::pair{middle, hidden};
                const auto weight = tensor(map, base + ".weight", rows, cols / 2, false);
                const auto scale = tensor(map, base + ".scale", rows, cols / 32, true);
                if (weight.shard == scale.shard)
                    require(weight.offset + weight.bytes <= scale.offset || scale.offset + scale.bytes <= weight.offset,
                            "overlapping native weight and scale ranges");
                plans.push_back({{layer, expert, static_cast<track_b::Role>(role)}, rows, cols, weight, scale});
            }
        }
    }

    static Dimensions dimensions(bool mock) {
        return mock ? Dimensions{96, 320} : Dimensions{5120, 2304};
    }

    RawMatrix load(const MatrixPlan &plan, ReadCounts &counts) const {
        const auto load_tensor = [&](const Tensor &tensor) {
            Bytes bytes(tensor.bytes);
            read_at(tensor.shard->fd, tensor.offset, bytes, counts, guard_, "native expert tensor");
            return bytes;
        };
        return {load_tensor(plan.weights), load_tensor(plan.scales)};
    }

    std::size_t shard_count() const { return shards_.size(); }
    std::size_t nocache_shard_count() const {
        return std::count_if(shards_.begin(), shards_.end(), [](const auto &s) { return s.second.nocache; });
    }

    ReadCounts metadata_reads;
    std::vector<MatrixPlan> plans;

private:
    static Fd open_directory(const fs::path &root, const Guard &guard) {
        guard.check();
        Fd dir(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
        require(dir.get() >= 0, "could not open checkpoint directory");
        return dir;
    }

    Fd open_file(const std::string &name) const {
        guard_.check();
        return Fd(::openat(dir_.get(), name.c_str(), file_flags | (mock_ ? O_NOFOLLOW : 0)));
    }

    const Shard &open_shard(const std::string &name) {
        const auto known = std::find_if(std::begin(expected_shards), std::end(expected_shards),
                                        [&](const auto &s) { return s.name == name; });
        require(known != std::end(expected_shards), "unknown 1214 shard name in weight_map");
        const auto existing = shards_.find(name);
        if (existing != shards_.end()) return existing->second;

        Fd file = open_file(name);
        const auto size = regular_size(file, name);
        require(size > 8 && (mock_ ? size <= max_mock_shard_bytes : size == known->size),
                "wrong shard file size: " + name);
        std::array<track_b::Byte, 8> prefix{};
        read_at(file, 0, prefix, metadata_reads, guard_, name);
        std::uint64_t length = 0;
        for (unsigned i = 0; i < prefix.size(); ++i) length |= std::uint64_t(prefix[i]) << (8 * i);
        require(length > 0 && length <= max_metadata_bytes && length <= size - 8, "invalid shard header length");
        const auto text = read_text(file, 8, length, metadata_reads, guard_, name);
        if (!mock_) verify_digest(text, known->digest, name);
        auto header = json::parse(text);
        require(header.is_object(), "safetensors header must be an object");
        bool nocache = false;
#ifdef __APPLE__
        if (!mock_) nocache = ::fcntl(file.get(), F_NOCACHE, 1) == 0;
#endif
        return shards_.emplace(name, Shard{std::move(file), size, length + 8, std::move(header), nocache})
            .first->second;
    }

    Tensor tensor(const json::Value &map, const std::string &key, std::uint32_t rows,
                  std::uint32_t stored_cols, bool is_scale) {
        const auto &shard = open_shard(map[key].as_str());
        const auto &entry = shard.header[key];
        const auto &shape = entry["shape"];
        const auto &offsets = entry["data_offsets"];
        const auto &dtype = entry["dtype"].as_str();
        const bool valid_dtype = is_scale ? dtype == "F8_E8M0" || dtype == "U8" : dtype == "I8";
        require(valid_dtype && shape.is_array() && shape.arr.size() == 2 &&
                    shape.arr[0].as_double(-1) == rows && shape.arr[1].as_double(-1) == stored_cols &&
                    offsets.is_array() && offsets.arr.size() == 2,
                "unexpected native tensor dtype or shape: " + key);
        const double begin = offsets.arr[0].as_double(-1);
        const double end = offsets.arr[1].as_double(-1);
        const auto bytes = std::size_t(rows) * stored_cols;
        require(begin >= 0 && end <= static_cast<double>(shard.size - shard.data_base) &&
                    std::floor(begin) == begin && end == begin + bytes,
                "unexpected native tensor range: " + key);
        return {&shard, shard.data_base + static_cast<std::uint64_t>(begin), bytes};
    }

    Guard guard_;
    bool mock_;
    Fd dir_;
    std::map<std::string, Shard> shards_;
};

}  // namespace probe
