#pragma once

#include "track_b.hpp"

#include <memory>
#include <string>

namespace track_b {

struct CommandTimes {
    double wall_seconds;
    double gpu_seconds;  // Zero when the device supplies no usable timestamps.
};

// A prepared, synchronous submission. Buffers and pipeline states are reused
// across submissions. A prepared object is used by one host thread at a time.
class MetalFfn {
public:
    MetalFfn(const std::string &metal_source_path, std::span<const Expert> experts, const Activation &x,
             std::span<const Route> routes);
    ~MetalFfn();
    CommandTimes run();
    std::span<const float> output() const;
    std::string device_name() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace track_b
