#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "projection_metal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace probe {
namespace {

using Clock = std::chrono::steady_clock;
constexpr NSUInteger simd_width = 32;
constexpr NSUInteger simds = 4;

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::runtime_error error(const char *context, NSError *detail = nil) {
    const char *message = detail ? detail.localizedDescription.UTF8String : nullptr;
    return std::runtime_error(message ? std::string(context) + ": " + message : std::string(context));
}

NSString *read_source(NSString *path) {
    if (!path) throw error("Metal source path has invalid UTF-8");
    NSError *detail = nil;
    NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&detail];
    if (!source) throw error("could not read Metal source", detail);
    return source;
}

id<MTLBuffer> buffer(id<MTLDevice> device, std::size_t size, const void *data = nullptr) {
    if (!size || size > device.maxBufferLength) throw error("Metal buffer size exceeds device bounds");
    id<MTLBuffer> result = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    if (!result) throw error("Metal shared buffer allocation failed");
    if (data) std::memcpy(result.contents, data, size);
    return result;
}

double median(std::vector<double> &times) {
    if (times.empty()) return 0;
    std::sort(times.begin(), times.end());
    return (times[(times.size() - 1) / 2] + times[times.size() / 2]) * 0.5;
}

} // namespace

struct MetalProjection::Impl {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
};

MetalProjection::MetalProjection(const std::string &sol_path, const std::string &probe_path)
    : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        auto &p = *impl_;
        p.device = MTLCreateSystemDefaultDevice();
        if (!p.device) throw error("Metal device unavailable");
        p.queue = [p.device newCommandQueue];
        if (!p.queue) throw error("Metal queue creation failed");

        NSString *path = [NSString stringWithUTF8String:sol_path.c_str()];
        NSString *source = read_source(path);
        NSString *abi_path = [[path stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"track_b_abi.h"];
        NSString *abi = read_source(abi_path);
        NSString *include = @"#include \"track_b_abi.h\"";
        if ([source rangeOfString:include].location == NSNotFound) throw error("Metal source ABI include missing");
        source = [source stringByReplacingOccurrencesOfString:include withString:abi];
        NSString *extension = read_source([NSString stringWithUTF8String:probe_path.c_str()]);
        source = [[source stringByAppendingString:@"\n"] stringByAppendingString:extension];

        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion2_3;
        options.fastMathEnabled = NO;
        NSError *detail = nil;
        id<MTLLibrary> library = [p.device newLibraryWithSource:source options:options error:&detail];
        if (!library) throw error("Metal projection compilation failed", detail);
        id<MTLFunction> function = [library newFunctionWithName:@"probe_projection"];
        if (!function) throw error("Metal projection function missing");
        p.pipeline = [p.device newComputePipelineStateWithFunction:function error:&detail];
        if (!p.pipeline) throw error("Metal projection pipeline creation failed", detail);
        if (p.pipeline.threadExecutionWidth != simd_width ||
            p.pipeline.maxTotalThreadsPerThreadgroup < simd_width * simds)
            throw error("Sol projection requires SIMD32 and at least 128 threads per threadgroup");
    }
}

MetalProjection::~MetalProjection() = default;

std::string MetalProjection::device_name() const {
    @autoreleasepool {
        const char *name = impl_->device.name.UTF8String;
        return name ? name : "";
    }
}

MetalResult MetalProjection::run(const track_b::Matrix &matrix, const track_b::Activation &input,
                                 unsigned repeats) const {
    if (matrix.cols() != input.cols() || repeats < 1 || repeats > 5)
        throw std::invalid_argument("invalid Metal projection dimensions or repeat count");
    @autoreleasepool {
        const auto &p = *impl_;
        const auto start = Clock::now();
        const auto payload = matrix.payload();
        const auto desc = matrix.descriptor();
        const std::array<std::uint32_t, 2> shape{matrix.rows(), matrix.cols()};
        const auto output_count = std::size_t(matrix.rows()) * input.rows();
        id<MTLBuffer> weights = buffer(p.device, payload.size(), payload.data());
        id<MTLBuffer> codes = buffer(p.device, input.codes().size(), input.codes().data());
        id<MTLBuffer> scales = buffer(p.device, input.scales().size(), input.scales().data());
        id<MTLBuffer> output = buffer(p.device, output_count * sizeof(float));
        MetalResult result{};
        result.prepare_seconds = seconds(start);
        const auto dispatch = [&]() -> std::pair<double, double> {
            const auto submit = Clock::now();
            id<MTLCommandBuffer> command = [p.queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!encoder) throw error("Metal projection encoder creation failed");
            [encoder setComputePipelineState:p.pipeline];
            [encoder setBuffer:weights offset:0 atIndex:0];
            [encoder setBytes:&desc length:sizeof(desc) atIndex:1];
            [encoder setBytes:shape.data() length:sizeof(shape) atIndex:2];
            [encoder setBuffer:codes offset:0 atIndex:3];
            [encoder setBuffer:scales offset:0 atIndex:4];
            [encoder setBuffer:output offset:0 atIndex:5];
            [encoder dispatchThreadgroups:MTLSizeMake((matrix.rows() + simds - 1) / simds, input.rows(), 1)
                    threadsPerThreadgroup:MTLSizeMake(simd_width * simds, 1, 1)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            const double wall = seconds(submit);
            if (command.status != MTLCommandBufferStatusCompleted)
                throw error("Metal projection command failed", command.error);
            const double gpu = command.GPUEndTime - command.GPUStartTime;
            return {wall, command.GPUStartTime > 0 && gpu > 0 && std::isfinite(gpu) ? gpu : 0};
        };
        result.warmup_wall_seconds = dispatch().first;
        std::vector<double> wall, gpu;
        for (unsigned i = 0; i < repeats; ++i) {
            const auto [wall_time, gpu_time] = dispatch();
            wall.push_back(wall_time);
            if (gpu_time > 0) gpu.push_back(gpu_time);
        }
        result.median_wall_seconds = median(wall);
        result.median_gpu_seconds = median(gpu);
        const auto *values = static_cast<const float *>(output.contents);
        result.values.assign(values, values + output_count);
        return result;
    }
}

} // namespace probe
