#pragma once

#include "track_b.hpp"

#include <memory>
#include <string>

namespace probe {

struct MetalResult {
    std::vector<float> values;
    double prepare_seconds, warmup_wall_seconds, median_wall_seconds, median_gpu_seconds;
};

class MetalProjection {
public:
    MetalProjection(const std::string &sol_source_path, const std::string &probe_source_path);
    ~MetalProjection();
    std::string device_name() const;
    MetalResult run(const track_b::Matrix &matrix, const track_b::Activation &input, unsigned repeats) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace probe
