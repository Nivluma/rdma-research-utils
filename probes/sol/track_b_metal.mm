#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "track_b_metal.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace track_b {
namespace {

static_assert(sizeof(MatrixDesc) == 16 && sizeof(ExpertDesc) == 48 &&
              sizeof(Route) == 12 && sizeof(Tile) == 8 && sizeof(Dimensions) == 8);

constexpr NSUInteger simd_width = 32;
constexpr NSUInteger simds = 4;

std::runtime_error error(const char *context, NSError *detail = nil) {
    const char *message = detail ? detail.localizedDescription.UTF8String : nullptr;
    return std::runtime_error(message ? std::string(context) + ": " + message : std::string(context));
}

id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *name) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) throw error("Metal kernel missing");
    NSError *detail = nil;
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function error:&detail];
    if (!state) throw error("Metal pipeline creation failed", detail);
    if (state.threadExecutionWidth != simd_width || state.maxTotalThreadsPerThreadgroup < simds * simd_width)
        throw error("Track B requires SIMD32 and at least 128 threads per threadgroup");
    return state;
}

id<MTLBuffer> buffer(id<MTLDevice> device, std::size_t size, const void *data = nullptr) {
    if (!size || size > device.maxBufferLength) throw error("Metal buffer size exceeds device bounds");
    id<MTLBuffer> result = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    if (!result) throw error("Metal shared buffer allocation failed");
    if (data) std::memcpy(result.contents, data, size);
    return result;
}

NSUInteger div_ceil(NSUInteger n, NSUInteger d) { return (n + d - 1) / d; }

}  // namespace

struct MetalFfn::Impl {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> gate_up, quantize, down;
    id<MTLBuffer> arena, expert_buffer, route_buffer, tile_buffer;
    id<MTLBuffer> input_codes, input_scales, mid, mid_codes, mid_scales, result;
    Dimensions dims{};
    std::size_t ntiles{}, nroutes{};
    bool completed = false;
};

MetalFfn::MetalFfn(const std::string &metal_source_path, std::span<const Expert> experts,
                   const Activation &x, std::span<const Route> routes) : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        Impl &p = *impl_;
        p.dims = validate_experts(experts);
        if (x.cols() != p.dims.hidden) throw std::invalid_argument("invalid Metal activation width");
        const auto tiles = make_tiles(routes, static_cast<std::uint32_t>(experts.size()), x.rows());
        p.ntiles = tiles.size();
        p.nroutes = routes.size();

        p.device = MTLCreateSystemDefaultDevice();
        if (!p.device) throw error("Metal device unavailable");
        p.queue = [p.device newCommandQueue];
        if (!p.queue) throw error("Metal command queue creation failed");

        NSString *path = [NSString stringWithUTF8String:metal_source_path.c_str()];
        if (!path) throw error("Metal source path has invalid UTF-8");
        NSString *abiPath = [[path stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"track_b_abi.h"];
        NSError *detail = nil;
        NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&detail];
        if (!source) throw error("could not read Track B Metal source", detail);
        NSString *abi = [NSString stringWithContentsOfFile:abiPath encoding:NSUTF8StringEncoding error:&detail];
        if (!abi) throw error("could not read Track B Metal ABI", detail);
        NSString *include = @"#include \"track_b_abi.h\"";
        if ([source rangeOfString:include].location == NSNotFound) throw error("Metal source ABI include missing");
        source = [source stringByReplacingOccurrencesOfString:include withString:abi];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion2_3;
        options.fastMathEnabled = NO;
        id<MTLLibrary> library = [p.device newLibraryWithSource:source options:options error:&detail];
        if (!library) throw error("Track B Metal compilation failed", detail);
        p.gate_up = pipeline(p.device, library, @"track_b_gate_up");
        p.quantize = pipeline(p.device, library, @"track_b_quantize_mid");
        p.down = pipeline(p.device, library, @"track_b_down");

        std::vector<ExpertDesc> records;
        std::vector<const Matrix *> matrices;
        std::size_t size = 0;
        const auto append = [&](const Matrix &matrix) {
            size = (size + 3) & ~std::size_t(3);
            const auto desc = matrix.descriptor(static_cast<std::uint32_t>(size));
            matrices.push_back(&matrix);
            size += matrix.payload().size();
            return desc;
        };
        for (const auto &expert : experts)
            records.push_back({append(expert.w1), append(expert.w3), append(expert.w2)});
        p.arena = buffer(p.device, size);
        auto *dest = static_cast<Byte *>(p.arena.contents);
        for (std::size_t i = 0; i < records.size(); ++i) {
            const MatrixDesc matrix_descs[] = {records[i].gate, records[i].up, records[i].down};
            for (unsigned j = 0; j < 3; ++j) {
                const auto data = matrices[i * 3 + j]->payload();
                std::memcpy(dest + matrix_descs[j].codes, data.data(), data.size());
            }
        }
        p.expert_buffer = buffer(p.device, records.size() * sizeof(ExpertDesc), records.data());
        p.route_buffer = buffer(p.device, routes.size_bytes(), routes.data());
        p.tile_buffer = buffer(p.device, tiles.size() * sizeof(Tile), tiles.data());
        p.input_codes = buffer(p.device, x.codes().size(), x.codes().data());
        p.input_scales = buffer(p.device, x.scales().size(), x.scales().data());
        const auto middle_elements = p.nroutes * p.dims.intermediate;
        p.mid = buffer(p.device, middle_elements * sizeof(float));
        p.mid_codes = buffer(p.device, middle_elements);
        p.mid_scales = buffer(p.device, middle_elements / group_width);
        p.result = buffer(p.device, p.nroutes * p.dims.hidden * sizeof(float));
    }
}

MetalFfn::~MetalFfn() = default;

CommandTimes MetalFfn::run() {
    @autoreleasepool {
        Impl &p = *impl_;
        p.completed = false;
        const auto start = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> command = [p.queue commandBuffer];
        if (!command) throw error("Metal command buffer creation failed");
        const MTLSize threads = MTLSizeMake(simds * simd_width, 1, 1);
        const auto project = [&](id<MTLComputePipelineState> state, id<MTLBuffer> codes,
                                 id<MTLBuffer> scales, id<MTLBuffer> out, std::uint32_t rows) {
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!encoder) throw error("Metal projection encoder creation failed");
            [encoder setComputePipelineState:state];
            [encoder setBuffer:p.arena offset:0 atIndex:0];
            [encoder setBuffer:p.expert_buffer offset:0 atIndex:1];
            [encoder setBuffer:p.route_buffer offset:0 atIndex:2];
            [encoder setBuffer:p.tile_buffer offset:0 atIndex:3];
            [encoder setBytes:&p.dims length:sizeof(p.dims) atIndex:4];
            [encoder setBuffer:codes offset:0 atIndex:5];
            [encoder setBuffer:scales offset:0 atIndex:6];
            [encoder setBuffer:out offset:0 atIndex:7];
            [encoder dispatchThreadgroups:MTLSizeMake(div_ceil(rows, simds), p.ntiles, 1)
                    threadsPerThreadgroup:threads];
            [encoder endEncoding];
        };
        project(p.gate_up, p.input_codes, p.input_scales, p.mid, p.dims.intermediate);

        id<MTLComputeCommandEncoder> quantize = [command computeCommandEncoder];
        if (!quantize) throw error("Metal quantization encoder creation failed");
        const auto groups = static_cast<std::uint32_t>(p.nroutes * (p.dims.intermediate / group_width));
        [quantize setComputePipelineState:p.quantize];
        [quantize setBuffer:p.mid offset:0 atIndex:0];
        [quantize setBuffer:p.mid_codes offset:0 atIndex:1];
        [quantize setBuffer:p.mid_scales offset:0 atIndex:2];
        [quantize setBytes:&groups length:sizeof(groups) atIndex:3];
        [quantize dispatchThreadgroups:MTLSizeMake(div_ceil(groups, simds), 1, 1)
                  threadsPerThreadgroup:threads];
        [quantize endEncoding];

        project(p.down, p.mid_codes, p.mid_scales, p.result, p.dims.hidden);
        [command commit];
        [command waitUntilCompleted];
        const auto end = std::chrono::steady_clock::now();
        if (command.status != MTLCommandBufferStatusCompleted)
            throw error("Track B Metal command failed", command.error);
        p.completed = true;
        const double gpu = command.GPUEndTime - command.GPUStartTime;
        return {std::chrono::duration<double>(end - start).count(), command.GPUStartTime > 0 && gpu > 0 ? gpu : 0};
    }
}

std::span<const float> MetalFfn::output() const {
    if (!impl_->completed) throw std::logic_error("Metal output requested before completed submission");
    const auto *values = static_cast<const float *>(impl_->result.contents);
    const std::span<const float> output(values, impl_->nroutes * impl_->dims.hidden);
    for (const float value : output)
        if (!std::isfinite(value)) throw std::overflow_error("nonfinite Metal projection");
    return output;
}

std::string MetalFfn::device_name() const {
    @autoreleasepool {
        return impl_->device.name.UTF8String;
    }
}

}  // namespace track_b
