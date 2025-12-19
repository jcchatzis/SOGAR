//#ifdef USE_CUDA

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <algorithm>

__device__ __constant__ uint32_t c_num_actions;
__device__ __constant__ uint32_t c_total_instances;
__device__ __constant__ uint32_t c_tile_size;
namespace STreeD {

/**
 * OPTIMIZED CUDA kernel to compute action costs and flip counts in parallel on GPU.
 * 
 * Key Optimizations:
 * Find all solutions for this leaf and all actions
 * 
 * @param d_cost_flat: Created cache flat array of costs, loss (float + float, float2 in cuda) [num_instances × num_actions]
 * @param instance_ids: Array of instance IDs to process from d_cost_flat (leaf instances)
 * @param num_instances: Number of instances in this leaf
 * @param num_actions: Total number of actions
 * @param d_action_cost_flip: Output array for total costs, loss (double + double, double2 in cuda) for this leaf
 *
 * __restrict__ : C/C++ compiler hint that the pointer is not aliased
 * __shared__ : cuda intrinsic that the memory is in shared memory (100x faster than global memory)
 *							used for IDs only (limited size
 * __ldg : a CUDA intrinsic that reads through the read-only texture cache (L1 cache), providing faster reads for data that won't be modified
 * float2 = float, float (one read from memory)
 * double2 = double, double	(one write to memory)
 */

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

} // streed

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
 		uint32_t blocks_per_action = (num_actions + threads_per_block - 1) / threads_per_block;
 		if (blocks_per_action == 0) blocks_per_action = 1;
 		const uint32_t total_blocks = static_cast<uint32_t>(max_blocks_per_sm) * props.multiProcessorCount;
 		return std::min(blocks_per_action, total_blocks);
}
//#endif // USE_CUDA
