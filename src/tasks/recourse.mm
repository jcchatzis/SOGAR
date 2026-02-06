#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tasks/recourse.h"

namespace {

struct alignas(8) MetalCacheEntry {
    float cost;
    uint32_t flip;
};

struct MetalCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pipeline = nil;

    id<MTLBuffer> cacheBuf = nil;
    id<MTLBuffer> idsBuf = nil;
    id<MTLBuffer> outBuf = nil;

    uint32_t num_actions = 0;
    uint32_t total_instances = 0;
    uint32_t max_instances = 0;
};

static NSString* KernelSource() {
    return @R"metal(
#include <metal_stdlib>
using namespace metal;

struct MetalCacheEntry {
    float cost;
    uint flip;
};

struct MetalCostFlip {
    float cost;
    uint flip;
};

kernel void compute_action_costs(
    device const MetalCacheEntry* cache          [[buffer(0)]],
    device const uint* instance_ids              [[buffer(1)]],
    device MetalCostFlip* out                    [[buffer(2)]],
    constant uint& num_instances                 [[buffer(3)]],
    constant uint& num_actions                   [[buffer(4)]],
    uint gid                                     [[thread_position_in_grid]])
{
    if (gid >= num_actions) return;

    float total_cost = 0.0f;
    uint total_flip = 0u;

    // cache is indexed as cache[id * num_actions + action]
    for (uint i = 0; i < num_instances; ++i) {
        const uint id = instance_ids[i];
        const MetalCacheEntry e = cache[id * num_actions + gid];
        total_cost += e.cost;
        total_flip += e.flip;
    }

    out[gid].cost = total_cost;
    out[gid].flip = total_flip;
}
)metal";
}

static id<MTLComputePipelineState> BuildPipeline(id<MTLDevice> device) {
    NSError* error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:KernelSource() options:nil error:&error];
    if (!lib || error) {
        if (error) {
            fprintf(stderr, "Metal library compile error: %s\n", [[error description] UTF8String]);
        }
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"compute_action_costs"]; 
    if (!fn) {
        fprintf(stderr, "Metal function compute_action_costs not found\n");
        return nil;
    }
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
    if (!pso || error) {
        if (error) {
            fprintf(stderr, "Metal pipeline build error: %s\n", [[error description] UTF8String]);
        }
        return nil;
    }
    return pso;
}

}

extern "C" void* streed_metal_create(uint32_t num_actions, uint32_t total_instances) {
    MetalCtx* ctx = new (std::nothrow) MetalCtx();
    if (!ctx) return nullptr;

    ctx->device = MTLCreateSystemDefaultDevice();
    if (!ctx->device) {
        delete ctx;
        return nullptr;
    }

    ctx->queue = [ctx->device newCommandQueue];
    if (!ctx->queue) {
        delete ctx;
        return nullptr;
    }

    ctx->pipeline = BuildPipeline(ctx->device);
    if (!ctx->pipeline) {
        delete ctx;
        return nullptr;
    }

    ctx->num_actions = num_actions;
    ctx->total_instances = total_instances;
    ctx->max_instances = total_instances;

    const size_t outBytes = static_cast<size_t>(num_actions) * sizeof(MetalCostFlip);
    ctx->outBuf = [ctx->device newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
    if (!ctx->outBuf) {
        delete ctx;
        return nullptr;
    }

    const size_t idsBytes = static_cast<size_t>(ctx->max_instances) * sizeof(uint32_t);
    ctx->idsBuf = [ctx->device newBufferWithLength:idsBytes options:MTLResourceStorageModeShared];
    if (!ctx->idsBuf) {
        delete ctx;
        return nullptr;
    }

    return ctx;
}

extern "C" void streed_metal_destroy(void* p) {
    MetalCtx* ctx = reinterpret_cast<MetalCtx*>(p);
    delete ctx;
}

extern "C" bool streed_metal_upload_cache(void* p, const CacheEntry* host_cache, size_t total_entries) {
    MetalCtx* ctx = reinterpret_cast<MetalCtx*>(p);
    if (!ctx || !host_cache) return false;

    std::vector<MetalCacheEntry> tmp;
    tmp.resize(total_entries);
    for (size_t i = 0; i < total_entries; ++i) {
        tmp[i].cost = host_cache[i].cost;
        tmp[i].flip = static_cast<uint32_t>(host_cache[i].flip);
    }

    const size_t bytes = total_entries * sizeof(MetalCacheEntry);
    ctx->cacheBuf = [ctx->device newBufferWithBytes:tmp.data() length:bytes options:MTLResourceStorageModeShared];
    return ctx->cacheBuf != nil;
}

extern "C" bool streed_metal_compute(void* p, const uint32_t* instance_ids, uint32_t num_instances) {
    MetalCtx* ctx = reinterpret_cast<MetalCtx*>(p);
    if (!ctx || !ctx->cacheBuf || !instance_ids) return false;
    if (num_instances == 0) return true;
    if (num_instances > ctx->max_instances) return false;

    std::memcpy([ctx->idsBuf contents], instance_ids, static_cast<size_t>(num_instances) * sizeof(uint32_t));

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (!cb) return false;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;

    [enc setComputePipelineState:ctx->pipeline];
    [enc setBuffer:ctx->cacheBuf offset:0 atIndex:0];
    [enc setBuffer:ctx->idsBuf offset:0 atIndex:1];
    [enc setBuffer:ctx->outBuf offset:0 atIndex:2];

    uint32_t ni = num_instances;
    uint32_t na = ctx->num_actions;
    [enc setBytes:&ni length:sizeof(uint32_t) atIndex:3];
    [enc setBytes:&na length:sizeof(uint32_t) atIndex:4];

    const NSUInteger w = ctx->pipeline.threadExecutionWidth;
    MTLSize threadsPerThreadgroup = MTLSizeMake(w, 1, 1);
    MTLSize threadsPerGrid = MTLSizeMake(ctx->num_actions, 1, 1);
    [enc dispatchThreads:threadsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    return true;
}

extern "C" const MetalCostFlip* streed_metal_output_ptr(void* p) {
    MetalCtx* ctx = reinterpret_cast<MetalCtx*>(p);
    if (!ctx || !ctx->outBuf) return nullptr;
    return reinterpret_cast<const MetalCostFlip*>([ctx->outBuf contents]);
}

#endif
