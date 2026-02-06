#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <algorithm>
#include <utility>

__device__ __constant__ uint32_t c_num_actions;
__device__ __constant__ uint32_t c_total_instances;
__device__ __constant__ uint32_t c_tile_size;

struct __attribute__((packed)) CacheEntry {
    float cost;
    uint8_t flip;
};

namespace STreeD {

	__global__ void compute_action_costs_kernel_thread_reduction_opt_dbl(
		const float2* __restrict__ d_cost_flip,
		const uint32_t* __restrict__ instance_ids,
		const uint32_t num_instances,
		double2* __restrict__ d_action_cost_flip
) {
		const uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
		const uint32_t na = c_num_actions;
		const uint32_t ts = c_tile_size;
		if (a >= na) return;

		// Shared memory tile for instance IDs - all threads in block share this
		__shared__ uint32_t s_ids[8192];  // Tile size (tune based on shared mem availability)

		double cost = 0.0;
		double flip = 0.0;

		// Each thread iterates over all instances for its assigned action 'a'
		for (uint32_t tile_start = 0; tile_start < num_instances; tile_start += ts) {
			// Cooperative load: each thread loads one ID into shared memory
			const uint32_t load_idx = tile_start + threadIdx.x;
			if (load_idx < num_instances) {
				s_ids[threadIdx.x] = instance_ids[load_idx];
			}
			__syncthreads();  // Ensure all IDs are loaded before use

			// Process this tile
			const uint32_t tile_end = min(ts, num_instances - tile_start);

			for (uint32_t i = 0; i < tile_end; ++i) {
				const uint32_t id = s_ids[i];  // Fast shared memory read
				const uint32_t idx = id * na + a;
				const float2 cf = __ldg(&d_cost_flip[idx]);
				cost += cf.x;
				flip += cf.y;
			}
			__syncthreads();  // Ensure all threads done before next tile load
		}

		// Each thread writes its own result.
		d_action_cost_flip[a] = make_double2(cost, flip);
	}

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

__global__ void compute_action_costs_kernel_small_leaves3(
		const CacheEntry* __restrict__ d_cost_flip,
		const uint32_t* __restrict__ instance_ids,
		const uint32_t num_instances,
		double2* __restrict__ d_action_cost_flip
) {
	const uint32_t na = c_num_actions;
	extern __shared__ uint32_t s_ids[];
	// Load all instance IDs once (cooperative load by warp 0)
	if (threadIdx.x < WARP_SIZE) {
		for (uint32_t i = threadIdx.x; i < num_instances; i += WARP_SIZE) {
			s_ids[i] = instance_ids[i];
		}
	}
	__syncthreads();
	for (uint32_t a = blockIdx.x * blockDim.x + threadIdx.x; a < na; a += gridDim.x * blockDim.x) {
		double cost = 0.0;
		uint32_t flip = 0;

		const CacheEntry* __restrict__ base_ptr = d_cost_flip + a;

		for (uint32_t i = 0; i < num_instances; ++i) {
			const uint32_t id = s_ids[i];
			const CacheEntry& cf = base_ptr[id * na];
			cost += cf.cost;
			flip += cf.flip;
		}

		d_action_cost_flip[a] = make_double2(cost, flip);
		}
}

template<int TILE_INST>
__global__ void compute_action_costs_kernel_fused_tiled3(
		const CacheEntry* __restrict__ d_cost_flip,   // [instance * num_actions]
		const uint32_t* __restrict__ instance_ids,
		const uint32_t num_instances,
		double2* __restrict__ d_action_cost_flip
) {
	const uint32_t na = c_num_actions;

	__shared__ uint32_t s_ids[TILE_INST];

	for (uint32_t a = blockIdx.x * blockDim.x + threadIdx.x; a < na; a += gridDim.x * blockDim.x) {
		double cost = 0.0;
		uint32_t flip = 0;

		const CacheEntry* __restrict__ base_ptr = d_cost_flip + a;

		for (uint32_t base = 0; base < num_instances; base += TILE_INST) {

			const uint32_t tile_n = min(TILE_INST, num_instances - base);

			for (uint32_t i = threadIdx.x; i < tile_n; i += blockDim.x) {
				s_ids[i] = instance_ids[base + i];
			}
			__syncthreads();

			#pragma unroll 4
			for (uint32_t i = 0; i < tile_n; ++i) {
				const uint32_t id = s_ids[i];
				const CacheEntry& cf = base_ptr[id * na];
				cost += cf.cost;
				flip += cf.flip;
			}
			__syncthreads();
		}

		d_action_cost_flip[a] = make_double2(cost, flip);
	}
}

}

extern "C" void launch_compute_action_costs_opt_dbl3(
		const CacheEntry* d_cost_flip_flat,
		const uint32_t* d_instance_ids,
		const uint32_t num_instances,
		double2* d_action_cost_flip,
		uint32_t blocks,
		uint32_t threads_per_block,
		cudaStream_t stream
) {
	if (num_instances <= 256) {
		STreeD::compute_action_costs_kernel_small_leaves3<<<blocks, threads_per_block, 1024, stream>>>(
				d_cost_flip_flat, d_instance_ids,
				num_instances, d_action_cost_flip
		);
	} else if (num_instances <= 512) {
		STreeD::compute_action_costs_kernel_small_leaves3<<<blocks, threads_per_block, 2048, stream>>>(
			d_cost_flip_flat, d_instance_ids,
			num_instances, d_action_cost_flip
		);
	} else if (num_instances <= 1024) {
		STreeD::compute_action_costs_kernel_small_leaves3<<<blocks, threads_per_block, 4096, stream>>>(
			d_cost_flip_flat, d_instance_ids,
			num_instances, d_action_cost_flip
		);
	}
	else {
		STreeD::compute_action_costs_kernel_fused_tiled3<64>
				<<<blocks, threads_per_block, 0, stream>>>(
						d_cost_flip_flat,
						d_instance_ids,
						num_instances,
						d_action_cost_flip
				);
	}

}

extern "C" void launch_compute_action_costs_opt_dbl(
    const float2* d_cost_flip_flat,
    const uint32_t* d_instance_ids,
    const uint32_t num_instances,
    double2* d_action_cost_flip,
    uint32_t blocks,
    uint32_t threads_per_block,
    cudaStream_t stream
) {
    STreeD::compute_action_costs_kernel_thread_reduction_opt_dbl<<<blocks, threads_per_block, 0, stream>>>(
        d_cost_flip_flat, d_instance_ids,
        num_instances, d_action_cost_flip
    );
}

extern "C" void set_num_actions(uint32_t num_actions, uint32_t total_instances, uint32_t tile_size) {
    cudaMemcpyToSymbol(c_num_actions, &num_actions, sizeof(num_actions));
		cudaMemcpyToSymbol(c_total_instances, &total_instances, sizeof(total_instances));
		cudaMemcpyToSymbol(c_tile_size, &tile_size, sizeof(tile_size));
}

extern "C" uint32_t compute_optimized_block_count_for_cost_kernel(
 uint32_t threads_per_block,
 uint32_t num_actions
) {
 		int device_id = 0;
 		cudaGetDevice(&device_id);
 		cudaDeviceProp props{};
 		cudaGetDeviceProperties(&props, device_id);
 		int max_blocks_per_sm = 0;
 			cudaOccupancyMaxActiveBlocksPerMultiprocessor(
 			&max_blocks_per_sm,
 			STreeD::compute_action_costs_kernel_thread_reduction_opt_dbl,
 			threads_per_block,
 			0
 		);
 		uint32_t blocks_needed = (num_actions + threads_per_block - 1) / threads_per_block;
 		if (blocks_needed == 0) blocks_needed = 1;
 		const uint32_t total_blocks = static_cast<uint32_t>(max_blocks_per_sm) * props.multiProcessorCount;
 		return std::min(blocks_needed, total_blocks);
}
//#endif // USE_CUDA
