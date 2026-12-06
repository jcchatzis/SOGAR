//
// recourse_gpu.cu
// Implementation of the Recourse GPU Task for Actionable-Recourse optimization in STreeD
// IKC (Ioannis Chatzis), 2026
//
#include <cuda_runtime.h>
#include <mma.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/scan.h>
#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <vector>

namespace streed_gpu {
  constexpr uint32_t kSumThreads = 128;
  // as recourse.cpp (threads_per_block): ~7 balanced blocks per SM for ~113k actions
  // Small tiles keep a block's warps in step (__syncthreads per tile), so they read the same cache rows together;
  // with 1024-id tiles the warps drift apart and the kernel was ~1.5x slower than recourse's fused_tiled3<16>.
  constexpr uint32_t kIdTile = 8;
  // Packed cache: uint16 per entry, bit 15 = flip, bits 0..14 = index into a table of the distinct cost values
  // (held in shared memory). 2 instead of 5 bytes per entry; the sums are bit-identical to the float path (same
  // values, same order). The table is held as doubles (no float->double conversion per add) up to
  // kMaxDoubleCostTable values and as floats (converted per add, exact) up to kMaxCostTable. Used when flip <= 1
  // and the cache has at most kMaxCostTable distinct costs; otherwise the float path is kept.
  constexpr uint32_t kPackedTile = 16;
  constexpr uint32_t kMaxDoubleCostTable = 6000; // 6000 doubles + the id tile stay under the 48 KB shared-memory default
  constexpr uint32_t kMaxCostTable = 12000;      // 12000 floats + the id tile stay under the 48 KB shared-memory default
  constexpr uint32_t kHashBits = 15;
  constexpr uint32_t kHashSlots = 1u << kHashBits;
  constexpr uint32_t kEmptySlot = 0xFFFFFFFFu;
  constexpr uint32_t kFlipBit = 0x8000u;
  constexpr uint32_t kCostIndexMask = 0x7FFFu;
  // Exact sums (on top of the packed cache): every table value is an exact integer multiple of 2^Q, stored as
  // hi = V >> L, lo = V mod 2^L, and summed in two uint64 accumulators; the exact total is rounded once to double.
  // Order-independent, so a depth-1 node computes all its children in one pass over its rows (k_split_sums_exact),
  // and only integer adds per element, where the double adds were the limit on this GPU (1/64 FP64 rate).
  constexpr uint32_t kSplitFeatures = 16; // children of 16 features per block: 2 x 16 accumulators + node totals
  // Tensor-core depth-1 sums (k_split_sums_tc): the present-side sums are a product of the 0/1 (feature x instance)
  // matrix and the (instance x action) fixed-point values, split into 8-bit limbs (plus the flip bit as one more
  // limb) so u8 x u8 -> s32 WMMA is exact: each limb sum < n * 255 < 2^31. An all-ones row gives the node totals.
  constexpr uint32_t kTcActions = 32;   // actions per block: 2 column tiles of 16
  constexpr uint32_t kTcChunk = 96;     // features per block (3 bit words), plus the all-ones row
  constexpr uint32_t kTcMaxRowTiles = (kTcChunk + 1 + 15) / 16;
  constexpr uint32_t kTcMaxLimbs = 8;   // cost limbs + flip (costs spanning <= 56 bits); one warp per (limb, column tile)
  constexpr uint32_t kTcThreads = 64 * kTcMaxLimbs;
  constexpr unsigned long long kInfBits = 0x7FF0000000000000ULL;
  constexpr uint32_t kNoAction = 0xFFFFFFFFu;

  struct GpuParetoCtx {
    uint32_t num_actions = 0;
    uint32_t max_instances = 0;
    uint32_t max_entry_flip = 1;
    size_t bucket_cap = 0;
    float* d_cost = nullptr;
    uint8_t* d_flip = nullptr;
    uint16_t* d_packed = nullptr;
    bool cost_external = false;   // d_cost / d_flip belong to the caller (cache.py): recourse_gpu_free leaves them
    bool packed_external = false; // d_packed belongs to the caller (cache.py)
    void* d_cost_table = nullptr;  // double[cost_table_size], or float[] when cost_table_float
    uint32_t cost_table_size = 0;
    bool cost_table_float = false; // more than kMaxDoubleCostTable values
    bool exact = false;
    int fixed_L = 0;
    int fixed_Q = 0;
    ulonglong2* d_fixed_table = nullptr; // per table index: x = hi, y = lo
    ulonglong2* d_limb_table = nullptr;  // per table index: V as little-endian 128 bits (x = low 64, y = high 64)
    uint32_t cost_limbs = 0;             // 8-bit limbs needed for V
    std::vector<float> h_table_values; // host copy of the cost table (setup_exact)
    std::vector<ulonglong2> h_fixed_table;
    uint32_t* d_bits = nullptr; // depth-1 batch: per instance, one bit per selected feature
    size_t bits_cap = 0;
    double* d_child_cost = nullptr; // depth-1 batch: sums per child (2 per feature) x action
    uint32_t* d_child_flip = nullptr; // holds uint16 flips when child_flip16 (capacity counted in uint32)
    bool child_flip16 = false;        // flip type of the last recourse_gpu_split_sums batch
    size_t child_cap = 0;
    // Sibling subtraction (recourse_gpu_parent_sums / recourse_gpu_pair_sums): exact present sums (V as 128 bits,
    // x = low 64) and flip counts, a row per feature plus a totals row, of the depth-2 node and of a split's smaller
    // child; d_src the combine's slot sources
    ulonglong2* d_par_x = nullptr;
    uint32_t* d_par_f = nullptr;
    size_t par_cap = 0, par_f_cap = 0;
    uint32_t par_rows = 0;            // features of the last parent pass (its totals row)
    ulonglong2* d_small_x = nullptr;
    uint32_t* d_small_f = nullptr;
    size_t small_cap = 0, small_f_cap = 0;
    uint32_t* d_src = nullptr;
    size_t src_cap = 0;
    // depth-1 batch fronts: the buckets of all children in one array, child c at [seg_off[c], seg_off[c + 1])
    uint32_t* d_seg_off = nullptr;
    size_t seg_cap = 0;
    uint32_t* d_seg_key = nullptr; // per bucket: child
    unsigned long long* d_seg_cost = nullptr;
    uint32_t* d_seg_act = nullptr;
    double* d_seg_prefix = nullptr;
    uint32_t* d_seg_surv = nullptr;
    unsigned long long* d_seg_out_key = nullptr; // (child << 32) | action
    double* d_seg_out_cost = nullptr;
    uint32_t* d_seg_out_flip = nullptr;
    unsigned long long* h_seg_out_key = nullptr;
    double* h_seg_out_cost = nullptr;
    uint32_t* h_seg_out_flip = nullptr;
    size_t bucket_total_cap = 0;
    uint32_t* h_seg_count = nullptr; // per-child front counts, pinned and mapped (written by k_seg_fronts)
    uint32_t count_cap = 0;
    cudaStream_t stream = nullptr;
    uint32_t* h_ids = nullptr;
    uint32_t* d_ids = nullptr;
    double* d_sum_cost = nullptr;
    uint32_t* d_sum_flip = nullptr;
    unsigned long long* d_bucket_cost = nullptr;
    uint32_t* d_bucket_act = nullptr;
    double* d_prefix = nullptr;
    uint32_t* d_keys = nullptr;
    uint32_t* d_out_act = nullptr;
    double* d_out_cost = nullptr;
    uint32_t* d_out_flip = nullptr;
    uint32_t* h_out_act = nullptr;
    double* h_out_cost = nullptr;
    uint32_t* h_out_flip = nullptr;
    bool ready = false;
  };

  GpuParetoCtx g;

  // Depth-1 batch profiling: device time (cudaEvents on g.stream) of the sums phase (uploads + split sums kernel)
  // and the fronts phase (segmented Pareto + downloads), accumulated over the batches of one solve (reset by
  // recourse_gpu_free, which ~RecourseGPU calls after printing them)
  struct BatchProfile {
    cudaEvent_t start = nullptr, sums_done = nullptr, end = nullptr;
    cudaEvent_t parent_start = nullptr, parent_end = nullptr;  // sibling subtraction's parent passes, in sums_ms
    double sums_ms = 0.0, fronts_ms = 0.0;
    unsigned long long batches = 0, front_points = 0, buckets = 0;
  };
  BatchProfile prof;

  // Caching allocator for Thrust's temporary storage: blocks are kept and reused instead of cudaMalloc/cudaFree
  // on every scan/copy_if/sort (cudaFree synchronizes the device). All calls run on g.stream, one at a time, so a
  // block returned by one call can be handed to the next. Released by recourse_gpu_free.
  struct ThrustCache {
    using value_type = char;
    std::multimap<size_t, char*> free_blocks;  // size -> block
    std::map<char*, size_t> used_blocks;      // block -> size

    char* allocate(std::ptrdiff_t bytes) {
      const auto size = static_cast<size_t>(bytes);
      if (const auto it = free_blocks.lower_bound(size); it != free_blocks.end()) {
        char* p = it->second;
        used_blocks.emplace(p, it->first);
        free_blocks.erase(it);
        return p;
      }
      char* p = nullptr;
      if (cudaMalloc(&p, size) != cudaSuccess) {
        cudaGetLastError();
        release();  // retry once without the cached blocks
        if (cudaMalloc(&p, size) != cudaSuccess) {
          cudaGetLastError();
          throw std::bad_alloc();
        }
      }
      used_blocks.emplace(p, size);
      return p;
    }

    void deallocate(char* p, size_t) {
      const auto it = used_blocks.find(p);
      free_blocks.emplace(it->second, p);
      used_blocks.erase(it);
    }

    void release() {
      for (const auto& [size, p] : free_blocks) cudaFree(p);
      free_blocks.clear();
    }
  };

  ThrustCache thrust_cache;

  bool check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
      std::fprintf(stderr, "recourse_gpu: %s failed: %s\n", what, cudaGetErrorString(err));
      return false;
    }
    return true;
  }

  // Same summation order as compute_action_costs_kernel_small_leaves3:
  // double accumulator, instances added sequentially in the given order.
  // The row offsets id * na are computed once per tile (OffT = uint32_t while the cache has < 2^32 entries),
  // so the inner loop is a load + add per instance, as in compute_action_costs_kernel_fused_tiled3.
  template <typename OffT>
  __global__ void k_leaf_sums(
    const float* __restrict__ cost, const uint8_t* __restrict__ flip,
    const uint32_t* __restrict__ ids, uint32_t n, uint32_t na,
    double* __restrict__ out_cost, uint32_t* __restrict__ out_flip
  ) {
    __shared__ OffT s_off[kIdTile];
    for (uint32_t a0 = blockIdx.x * blockDim.x; a0 < na; a0 += gridDim.x * blockDim.x) {
      const uint32_t a = a0 + threadIdx.x;
      const bool active = a < na;
      const float* __restrict__ cost_a = cost + a;
      const uint8_t* __restrict__ flip_a = flip + a;
      double c = 0.0;
      uint32_t f = 0;
      for (uint32_t base = 0; base < n; base += kIdTile) {
        const uint32_t tile = min(kIdTile, n - base);
        for (uint32_t i = threadIdx.x; i < tile; i += blockDim.x) s_off[i] = static_cast<OffT>(ids[base + i]) * na;
        __syncthreads();
        if (active) {
          if (tile == kIdTile) {
#pragma unroll
            for (uint32_t i = 0; i < kIdTile; ++i) { // NOLINT(modernize-loop-convert)
              const OffT off = s_off[i];
              c += cost_a[off];
              f += flip_a[off];
            }
          }
          else {
            for (uint32_t i = 0; i < tile; ++i) {
              const OffT off = s_off[i];
              c += cost_a[off];
              f += flip_a[off];
            }
          }
        }
        __syncthreads();
      }
      if (active) {
        out_cost[a] = c;
        out_flip[a] = f;
      }
    }
  }

  // Same as k_leaf_sums on the packed cache; the table lookup returns double(cost) exactly (TableT = double or float).
  template <typename OffT, typename TableT>
  __global__ void k_leaf_sums_packed(
    const uint16_t* __restrict__ packed, const TableT* __restrict__ table,
    uint32_t table_size, const uint32_t* __restrict__ ids, uint32_t n, uint32_t na,
    double* __restrict__ out_cost, uint32_t* __restrict__ out_flip
  ) {
    extern __shared__ __align__(8) unsigned char s_table_raw[];
    auto* s_table = reinterpret_cast<TableT*>(s_table_raw);
    __shared__ OffT s_off[kPackedTile];
    for (uint32_t i = threadIdx.x; i < table_size; i += blockDim.x) {
      s_table[i] = table[i];
    }
    __syncthreads();
    for (uint32_t a0 = blockIdx.x * blockDim.x; a0 < na; a0 += gridDim.x * blockDim.x) {
      const uint32_t a = a0 + threadIdx.x;
      const bool active = a < na;
      const uint16_t* __restrict__ packed_a = packed + a;
      double c = 0.0;
      uint32_t f = 0;
      for (uint32_t base = 0; base < n; base += kPackedTile) {
        const uint32_t tile = min(kPackedTile, n - base);
        for (uint32_t i = threadIdx.x; i < tile; i += blockDim.x) s_off[i] = static_cast<OffT>(ids[base + i]) * na;
        __syncthreads();
        if (active) {
          if (tile == kPackedTile) {
#pragma unroll
            for (uint32_t i = 0; i < kPackedTile; ++i) { // NOLINT(modernize-loop-convert)
              const uint32_t v = packed_a[s_off[i]];
              c += s_table[v & kCostIndexMask];
              f += v >> 15;
            }
          }
          else {
            for (uint32_t i = 0; i < tile; ++i) {
              const uint32_t v = packed_a[s_off[i]];
              c += s_table[v & kCostIndexMask];
              f += v >> 15;
            }
          }
        }
        __syncthreads();
      }
      if (active) {
        out_cost[a] = c;
        out_flip[a] = f;
      }
    }
  }

  // t * 2^Q rounded to nearest double (ties to even): the exact sum rounded once.
  __host__ __device__ inline double fixed_to_double(const unsigned __int128 t, int Q) {
    if (t == 0) {
      return 0.0;
    }
    const auto th = static_cast<unsigned long long>(t >> 64), tl = static_cast<unsigned long long>(t);
#ifdef __CUDA_ARCH__
    const int msb = th ? 127 - __clzll(th) : 63 - __clzll(tl);
#else
    const int msb = th ? 127 - __builtin_clzll(th) : 63 - __builtin_clzll(tl);
#endif
    if (msb < 53) {
      return ldexp(static_cast<double>(tl), Q);
    }
    const int shift = msb - 52;
    unsigned __int128 m = t >> shift;
    const unsigned __int128 rem = t - (m << shift);
    const unsigned __int128 half = static_cast<unsigned __int128>(1) << (shift - 1);
    if (rem > half || (rem == half && (m & 1))) {
      ++m;
    }
    return ldexp(static_cast<double>(static_cast<unsigned long long>(m)), shift + Q);
  }

  // (hs * 2^L + ls) * 2^Q rounded to nearest double (ties to even): the exact sum rounded once.
  __host__ __device__ inline double fixed_sum_to_double(unsigned long long hs, unsigned long long ls, int L, int Q) {
    return fixed_to_double((static_cast<unsigned __int128>(hs) << L) + ls, Q);
  }

  // Per-leaf exact sums on the packed cache (same layout and tiling as k_leaf_sums_packed).
  template <typename OffT>
  __global__ void k_leaf_sums_exact(
    const uint16_t* __restrict__ packed, const ulonglong2* __restrict__ fixed,
    const uint32_t* __restrict__ ids, uint32_t n, uint32_t na, int L, int Q,
    double* __restrict__ out_cost, uint32_t* __restrict__ out_flip
  ) {
    __shared__ OffT s_off[kPackedTile];
    for (uint32_t a0 = blockIdx.x * blockDim.x; a0 < na; a0 += gridDim.x * blockDim.x) {
      const uint32_t a = a0 + threadIdx.x;
      const bool active = a < na;
      const uint16_t* __restrict__ packed_a = packed + a;
      unsigned long long hs = 0, ls = 0;
      uint32_t f = 0;
      for (uint32_t base = 0; base < n; base += kPackedTile) {
        const uint32_t tile = min(kPackedTile, n - base);
        for (uint32_t i = threadIdx.x; i < tile; i += blockDim.x) s_off[i] = static_cast<OffT>(ids[base + i]) * na;
        __syncthreads();
        if (active) {
          for (uint32_t i = 0; i < tile; ++i) {
            const uint32_t v = packed_a[s_off[i]];
            const ulonglong2 x = __ldg(&fixed[v & kCostIndexMask]);
            hs += x.x;
            ls += x.y;
            f += v >> 15;
          }
        }
        __syncthreads();
      }
      if (active) {
        out_cost[a] = fixed_sum_to_double(hs, ls, L, Q);
        out_flip[a] = f;
      }
    }
  }

  // Depth-1 node: exact sums of both children of every selected feature in one pass over the node's rows.
  // bits[i * words + w] bit k = selected feature 32w + k present on instance i. Block x handles features
  // [16x, 16x + 16) (never straddles a word), block y the actions; x varies fastest, so the feature groups of the
  // same actions run together and read the same rows mostly from L2.
  // Child 2k + 1 = feature present, 2k = absent; out[child * na + a].
  // The branch on the feature bit is warp-uniform (all threads of a warp read the same instance).
  // Only the present side is accumulated per feature; absent = node total - present, exact as the sums are integers.
  template <typename OffT, typename FlipT>
  __global__ void k_split_sums_exact(
    const uint16_t* __restrict__ packed, const ulonglong2* __restrict__ fixed,
    const uint32_t* __restrict__ ids, const uint32_t* __restrict__ bits,
    uint32_t words, uint32_t n, uint32_t na, uint32_t nsel, int L, int Q,
    double* __restrict__ out_cost, FlipT* __restrict__ out_flip
  ) {
    constexpr int FC = kSplitFeatures;
    __shared__ OffT s_off[kPackedTile];
    __shared__ uint32_t s_bits[kPackedTile];
    const uint32_t f0 = blockIdx.x * FC, word = f0 / 32, shift = f0 % 32;
    const uint32_t a = blockIdx.y * blockDim.x + threadIdx.x;
    const bool active = a < na;
    const uint16_t* __restrict__ packed_a = packed + a;
    unsigned long long hs = 0, ls = 0;
    uint32_t gs = 0;
    unsigned long long h1[FC], l1[FC];
    uint32_t g1[FC];
#pragma unroll
    for (int k = 0; k < FC; ++k) {
      h1[k] = l1[k] = 0;
      g1[k] = 0;
    }
    for (uint32_t base = 0; base < n; base += kPackedTile) {
      const uint32_t tile = min(kPackedTile, n - base);
      for (uint32_t i = threadIdx.x; i < tile; i += blockDim.x) {
        s_off[i] = static_cast<OffT>(ids[base + i]) * na;
        s_bits[i] = bits[static_cast<size_t>(base + i) * words + word] >> shift;
      }
      __syncthreads();
      if (active) {
        for (uint32_t i = 0; i < tile; ++i) {
          const uint32_t v = packed_a[s_off[i]];
          const ulonglong2 x = __ldg(&fixed[v & kCostIndexMask]);
          const uint32_t fl = v >> 15;
          const uint32_t b = s_bits[i];
          hs += x.x;
          ls += x.y;
          gs += fl;
#pragma unroll
          for (int k = 0; k < FC; ++k) {
            if ((b >> k) & 1u) {
              h1[k] += x.x;
              l1[k] += x.y;
              g1[k] += fl;
            }
          }
        }
      }
      __syncthreads();
    }
    if (active) {
#pragma unroll
      for (int k = 0; k < FC; ++k) {
        const uint32_t feat = f0 + k;
        if (feat < nsel) {
          const size_t c1 = static_cast<size_t>(2 * feat + 1) * na + a, c0 = static_cast<size_t>(2 * feat) * na + a;
          out_cost[c1] = fixed_sum_to_double(h1[k], l1[k], L, Q);
          out_flip[c1] = static_cast<FlipT>(g1[k]);
          out_cost[c0] = fixed_sum_to_double(hs - h1[k], ls - l1[k], L, Q);
          out_flip[c0] = static_cast<FlipT>(gs - g1[k]);
        }
      }
    }
  }

  // Same outputs as k_split_sums_exact, bit for bit, on tensor cores. Block (x, y): actions [32x, 32x + 32), features
  // [96y, 96y + cnt). Per round of 64 instances (4 k tiles of 16) it loads the packed entries (all loads of the round
  // in flight together), then builds A = [rows: features, then an all-ones row][instances] (0/1) and
  // B = [limb][column tile][instances][16 actions] (bytes of V; the last limb is the flip bit), and warp
  // (limb, column tile) accumulates A x B over all row tiles. The present sum is sum_j C_j * 2^(8j) (exact mod 2^128,
  // and the true sum fits), absent = total - present. blockDim = kTcThreads; warps with limb > ncl only load.
  constexpr uint32_t kTcSteps = 4;                 // k tiles per round
  constexpr uint32_t kTcRound = kTcSteps * 16;     // instances per round
  constexpr uint32_t kTcBTile = 256 + 32;         // B tile stride: the 2 column tiles of a store land in other banks
  constexpr uint32_t kTcCTile = 256 + 16;         // C tile stride (ints), same reason for the combine reads
  constexpr uint32_t kTcLimbStride = kTcSteps * 2 * kTcBTile;
  constexpr uint32_t kTcBBytes = kTcMaxLimbs * kTcLimbStride;
  constexpr uint32_t kTcVBytes = kTcRound * kTcActions * sizeof(uint16_t);
  constexpr uint16_t kTcNoEntry = 0xFFFF;          // index 0x7FFF is never a table index (kMaxCostTable)

  // RT = row tiles of the feature x instance matrix this variant supports ((features + 1 + 15) / 16 of a block):
  // fewer accumulators and a smaller A tile, so the 2- and 4-tile variants fit 2 blocks per SM
  // kExact (sibling subtraction): instead of the doubles, the exact present sum of feature row k at
  // out_x[k * na + a] (and its flips at out_xf) and the totals at row nsel (from the first feature chunk)
  __host__ __device__ inline ulonglong2 u128_to_u2(const unsigned __int128 v) {
    return make_ulonglong2(static_cast<unsigned long long>(v), static_cast<unsigned long long>(v >> 64));
  }
  __host__ __device__ inline unsigned __int128 u2_to_u128(const ulonglong2 v) {
    return (static_cast<unsigned __int128>(v.y) << 64) | v.x;
  }

  template <typename OffT, uint32_t RT, typename FlipT, bool kExact>
  __global__ void __launch_bounds__(kTcThreads, RT <= 4 ? 2 : 1) k_split_sums_tc(
    const uint16_t* __restrict__ packed, const ulonglong2* __restrict__ limbs,
    const uint32_t* __restrict__ ids, const uint32_t* __restrict__ bits,
    uint32_t words, uint32_t n, uint32_t na, uint32_t nsel, uint32_t ncl, int Q,
    double* __restrict__ out_cost, FlipT* __restrict__ out_flip,
    ulonglong2* __restrict__ out_x, uint32_t* __restrict__ out_xf
  ) {
    using namespace nvcuda;
    constexpr uint32_t kABytes = RT * kTcSteps * 256;
    static_assert(kTcMaxLimbs * 2 * kTcCTile * sizeof(int) <= kABytes + kTcBBytes + kTcVBytes, "s_c must fit in s_buf");
    __shared__ __align__(32) unsigned char s_buf[kABytes + kTcBBytes + kTcVBytes];
    __shared__ OffT s_off[2][kTcRound];        // double-buffered: the next round's offsets are staged early
    __shared__ uint32_t s_w[2][kTcRound][3];
    __shared__ unsigned __int128 s_tot[kTcActions];
    __shared__ uint32_t s_tot_flip[kTcActions];
    unsigned char* s_a = s_buf;              // [row tile][k tile][16 rows][16 instances]
    unsigned char* s_b = s_buf + kABytes;  // [limb][k tile][column tile][16 instances][16 actions], kTcBTile apart
    auto* s_v = reinterpret_cast<uint16_t*>(s_b + kTcBBytes); // [instance][action] packed entries of the round
    int* s_c = reinterpret_cast<int*>(s_buf); // after the sums, one row tile: [limb][column tile][16][16], kTcCTile apart

    const uint32_t tid = threadIdx.x, limb = tid / 64, ct = (tid / 32) & 1;
    const uint32_t a0 = blockIdx.x * kTcActions, f0 = blockIdx.y * kTcChunk, w0 = f0 / 32;
    const uint32_t cnt = min(kTcChunk, nsel - f0); // row cnt = all ones
    const uint32_t mt = (cnt + 16) / 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[RT];
#pragma unroll
    for (uint32_t m = 0; m < RT; ++m) wmma::fill_fragment(acc[m], 0);

    // Round r's packed entries are loaded into registers during round r - 1's MMAs.
    constexpr uint32_t kPerThread = kTcRound * kTcActions / kTcThreads;
    const bool mma_warp = limb <= ncl;
    uint32_t vreg[kPerThread];
    const auto stage = [&](uint32_t base, uint32_t buf) {
      const uint32_t tile = min(kTcRound, n - base);
      if (tid < kTcRound) s_off[buf][tid] = tid < tile ? static_cast<OffT>(ids[base + tid]) * na : 0;
      for (uint32_t e = tid; e < kTcRound * 3; e += kTcThreads) {
        const uint32_t i = e / 3, q = e % 3;
        s_w[buf][i][q] = i < tile && w0 + q < words ? bits[static_cast<size_t>(base + i) * words + w0 + q] : 0;
      }
    };
    const auto load_entries = [&](uint32_t base, uint32_t buf) {
      const uint32_t tile = min(kTcRound, n - base);
#pragma unroll
      for (uint32_t k = 0; k < kPerThread; ++k) {
        const uint32_t e = k * kTcThreads + tid, i = e / kTcActions, a = a0 + e % kTcActions;
        if (e < kTcRound * kTcActions) vreg[k] = i < tile && a < na ? packed[s_off[buf][i] + a] : kTcNoEntry;
      }
    };
    stage(0, 0);
    __syncthreads();
    load_entries(0, 0);

    for (uint32_t base = 0, buf = 0; base < n; base += kTcRound, buf ^= 1) {
      const uint32_t tile = min(kTcRound, n - base);
      const bool more = base + kTcRound < n;
#pragma unroll
      for (uint32_t k = 0; k < kPerThread; ++k) {
        const uint32_t e = k * kTcThreads + tid;
        if (e < kTcRound * kTcActions) s_v[e] = static_cast<uint16_t>(vreg[k]);
      }
      for (uint32_t e = tid; e < mt * kTcSteps * 256; e += kTcThreads) {
        const uint32_t m = e / (kTcSteps * 256), ks = e / 256 % kTcSteps;
        const uint32_t r = m * 16 + e / 16 % 16, i = ks * 16 + e % 16;
        uint32_t v = 0;
        if (i < tile) v = r < cnt ? (s_w[buf][i][r / 32] >> (r % 32)) & 1u : r == cnt;
        s_a[e] = static_cast<unsigned char>(v);
      }
      if (more) stage(base + kTcRound, buf ^ 1);
      __syncthreads();
#pragma unroll
      for (uint32_t e = tid; e < kTcRound * kTcActions; e += kTcThreads) {
        const uint32_t i = e / kTcActions, c = e % kTcActions, v = s_v[e];
        ulonglong2 x = {0, 0};
        uint32_t fl = 0;
        if (v != kTcNoEntry) {
          x = __ldg(&limbs[v & kCostIndexMask]);
          fl = v >> 15;
        }
        unsigned char* dst = s_b + ((i / 16) * 2 + c / 16) * kTcBTile + (i % 16) * 16 + c % 16;
#pragma unroll
        for (uint32_t j = 0; j < kTcMaxLimbs; ++j) {
          if (j < ncl) dst[j * kTcLimbStride] = static_cast<unsigned char>(j < 8 ? x.x >> (8 * j) : x.y >> (8 * (j - 8)));
        }
        dst[ncl * kTcLimbStride] = static_cast<unsigned char>(fl);
      }
      __syncthreads();
      if (more) load_entries(base + kTcRound, buf ^ 1); // in flight during the MMAs
      if (mma_warp) {
#pragma unroll
        for (uint32_t ks = 0; ks < kTcSteps; ++ks) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, unsigned char, wmma::row_major> fb;
          wmma::load_matrix_sync(fb, s_b + limb * kTcLimbStride + (ks * 2 + ct) * kTcBTile, 16);
#pragma unroll
          for (uint32_t m = 0; m < RT; ++m) {
            if (m < mt) {
              wmma::fragment<wmma::matrix_a, 16, 16, 16, unsigned char, wmma::row_major> fa;
              wmma::load_matrix_sync(fa, s_a + (m * kTcSteps + ks) * 256, 16);
              wmma::mma_sync(acc[m], fa, fb, acc[m]);
            }
          }
        }
      }
      __syncthreads();
    }

    // C(row r, limb j, action c) of the row tile last stored
    const auto c_at = [&](uint32_t r, uint32_t j, uint32_t c) {
      return static_cast<uint32_t>(s_c[(j * 2 + c / 16) * kTcCTile + r * 16 + c % 16]);
    };
    const auto limb_sum = [&](uint32_t r, uint32_t c) {
      unsigned __int128 t = 0;
      for (uint32_t j = 0; j < ncl; ++j) t += static_cast<unsigned __int128>(c_at(r, j, c)) << (8 * j);
      return t;
    };
    const auto store_tile = [&](uint32_t mm) {
#pragma unroll
      for (uint32_t m = 0; m < RT; ++m) {
        if (m == mm && mma_warp) wmma::store_matrix_sync(s_c + (limb * 2 + ct) * kTcCTile, acc[m], 16, wmma::mem_row_major);
      }
    };
    store_tile(cnt / 16);
    __syncthreads();
    if (tid < kTcActions) {
      s_tot[tid] = limb_sum(cnt % 16, tid);
      s_tot_flip[tid] = c_at(cnt % 16, ncl, tid);
      if constexpr (kExact) {
        if (blockIdx.y == 0 && a0 + tid < na) {
          const size_t t = static_cast<size_t>(nsel) * na + a0 + tid;
          out_x[t] = u128_to_u2(s_tot[tid]);
          out_xf[t] = s_tot_flip[tid];
        }
      }
    }
    __syncthreads();
    for (uint32_t mm = 0; mm < mt; ++mm) {
      store_tile(mm);
      __syncthreads();
      for (uint32_t e = tid; e < 16 * kTcActions; e += kTcThreads) {
        const uint32_t r = e / kTcActions, c = e % kTcActions, k = mm * 16 + r, a = a0 + c;
        if (k < cnt && a < na) {
          const unsigned __int128 p = limb_sum(r, c);
          const uint32_t pf = c_at(r, ncl, c);
          if constexpr (kExact) {
            const size_t t = static_cast<size_t>(f0 + k) * na + a;
            out_x[t] = u128_to_u2(p);
            out_xf[t] = pf;
          } else {
            const size_t c1 = static_cast<size_t>(2 * (f0 + k) + 1) * na + a, c0 = c1 - na;
            out_cost[c1] = fixed_to_double(p, Q);
            out_flip[c1] = static_cast<FlipT>(pf);
            out_cost[c0] = fixed_to_double(s_tot[c] - p, Q);
            out_flip[c0] = static_cast<FlipT>(s_tot_flip[c] - pf);
          }
        }
      }
      __syncthreads();
    }
  }

  // Sibling subtraction: the doubles of a split's children, as k_split_sums_tc writes them, from exact sums. Slot k
  // (children 2k absent, 2k + 1 present) is the small child's feature row src_s[k] (src_p[k] == kNoRow), or the large
  // child's: parent row src_p[k] minus small row src_s[k], totals parent minus small. The same integers as summing the
  // large child directly, rounded once the same way, so the outputs are bit for bit the direct ones.
  constexpr uint32_t kNoRow = 0xFFFFFFFFu;
  template <typename FlipT>
  __global__ void k_split_combine(
    const ulonglong2* __restrict__ par, const uint32_t* __restrict__ par_f, const uint32_t par_rows,
    const ulonglong2* __restrict__ sml, const uint32_t* __restrict__ sml_f, const uint32_t sml_rows,
    const uint32_t* __restrict__ src, const uint32_t nslots, const uint32_t na, const int Q,
    double* __restrict__ out_cost, FlipT* __restrict__ out_flip
  ) {
    const uint32_t a = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;
    if (a >= na || k >= nslots) return;
    const uint32_t sp = src[k], ss = src[nslots + k];
    const size_t si = static_cast<size_t>(ss) * na + a, st = static_cast<size_t>(sml_rows) * na + a;
    unsigned __int128 present = u2_to_u128(sml[si]), total = u2_to_u128(sml[st]);
    uint32_t pf = sml_f[si], tf = sml_f[st];
    if (sp != kNoRow) {
      const size_t pi = static_cast<size_t>(sp) * na + a, pt = static_cast<size_t>(par_rows) * na + a;
      present = u2_to_u128(par[pi]) - present;
      total = u2_to_u128(par[pt]) - total;
      pf = par_f[pi] - pf;
      tf = par_f[pt] - tf;
    }
    const size_t c1 = static_cast<size_t>(2 * k + 1) * na + a, c0 = c1 - na;
    out_cost[c1] = fixed_to_double(present, Q);
    out_flip[c1] = static_cast<FlipT>(pf);
    out_cost[c0] = fixed_to_double(total - present, Q);
    out_flip[c0] = static_cast<FlipT>(tf - pf);
  }

  __device__ __forceinline__ uint32_t cost_hash(uint32_t key) {
    return (key * 2654435761u) >> (32 - kHashBits);
  }

  // Collects the distinct cost bit patterns into an open-addressing hash set; *count = number inserted,
  // *overflow set when there are more than kMaxCostTable of them (or a cost has the empty-slot pattern).
  __global__ void k_collect_costs(const float* __restrict__ cost, const size_t total, uint32_t* slots, uint32_t* count, uint32_t* overflow) {
    for (size_t e = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; e < total; e += static_cast<size_t>(gridDim.x) * blockDim.x) {
      if (*reinterpret_cast<volatile uint32_t*>(overflow)) {
        return;
      }
      const uint32_t key = __float_as_uint(cost[e]);
      if (key == kEmptySlot) {
        *overflow = 1;
        return;
      }
      for (uint32_t h = cost_hash(key), probe = 0; probe < kHashSlots; h = (h + 1) & (kHashSlots - 1), ++probe) {
        const uint32_t cur = *reinterpret_cast<volatile uint32_t*>(&slots[h]);
        if (cur == key) {
          break;
        }
        if (cur == kEmptySlot) {
          const uint32_t prev = atomicCAS(&slots[h], kEmptySlot, key);
          if (prev == kEmptySlot) {
            if (atomicAdd(count, 1u) >= kMaxCostTable) {
              *overflow = 1;
            }
            break;
          }
          if (prev == key) {
            break;
          }
        }
      }
    }
  }

  __global__ void k_pack_cache
  (
    const float* __restrict__ cost, const uint8_t* __restrict__ flip, size_t total,
    const uint32_t* __restrict__ slots, const uint16_t* __restrict__ slot_index,
    uint16_t* __restrict__ packed
  ) {
    for (size_t e = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; e < total; e += static_cast<size_t>(gridDim.x) * blockDim.x) {
      const uint32_t key = __float_as_uint(cost[e]);
      uint32_t h = cost_hash(key);
      while (slots[h] != key) {
        h = (h + 1) & (kHashSlots - 1);
      }
      packed[e] = static_cast<uint16_t>(slot_index[h] | (flip[e] ? kFlipBit : 0u));
    }
  }

  // Packed cache from cache.py back to cost + flip, when its table is too large for the packed kernels.
  __global__ void k_unpack_cache
  (
    const uint16_t* __restrict__ packed, const float* __restrict__ table, size_t total,
    float* __restrict__ cost, uint8_t* __restrict__ flip
  ) {
    for (size_t e = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; e < total; e += static_cast<size_t>(gridDim.x) * blockDim.x) {
      const uint16_t v = packed[e];
      cost[e] = table[v & kCostIndexMask];
      flip[e] = static_cast<uint8_t>(v >> 15);
    }
  }

  __global__ void k_bucket_init(unsigned long long* bc, uint32_t* ba, uint32_t K) {
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < K) {
      bc[k] = kInfBits;
      ba[k] = kNoAction;
    }
  }

  // Positive doubles order like their bit patterns, so atomicMin on the bits is a min on the value.
  __global__ void k_bucket_min(const double* __restrict__ c, const uint32_t* __restrict__ f, const uint32_t na, unsigned long long* bc) {
    const uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a < na && c[a] > 0.0) {
      atomicMin(&bc[f[a]], static_cast<unsigned long long>(__double_as_longlong(c[a])));
    }
  }

  // Among actions reaching the bucket minimum keep the smallest index (Container::Add keeps the first equal point).
  __global__ void k_bucket_arg(
    const double* __restrict__ c, const uint32_t* __restrict__ f, const uint32_t na,
    const unsigned long long* __restrict__ bc, uint32_t* ba
  ) {
    const uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a < na && c[a] > 0.0 && static_cast<unsigned long long>(__double_as_longlong(c[a])) == bc[f[a]]) {
      atomicMin(&ba[f[a]], a);
    }
  }

  struct IsSurvivor {
    const double* bucket;
    const uint32_t* arg;
    const double* prefix;
    __host__ __device__ bool operator()(uint32_t k) const {
      return arg[k] != kNoAction && bucket[k] < prefix[k];
    }
  };

  __global__ void k_gather(
    const uint32_t* __restrict__ keys, const uint32_t m, const double* __restrict__ bucket,
    const uint32_t* __restrict__ arg, uint32_t* oa, double* oc, uint32_t* of
  ) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m) {
      const uint32_t k = keys[j];
      oa[j] = arg[k];
      oc[j] = bucket[k];
      of[j] = k;
    }
  }

  // Batched fronts (same steps as front_from_sums, per child segment of the bucket array).
  __global__ void k_seg_init(
    const uint32_t* __restrict__ seg_off, unsigned long long* bc, uint32_t* ba, uint32_t* key) {
    const uint32_t c = blockIdx.x;
    for (uint32_t k = seg_off[c] + threadIdx.x; k < seg_off[c + 1]; k += blockDim.x) {
      bc[k] = kInfBits;
      ba[k] = kNoAction;
      key[k] = c;
    }
  }

  template <typename FlipT>
  __global__ void k_seg_min(
    const double* __restrict__ sums, const FlipT* __restrict__ flips, uint32_t na,
    const uint32_t* __restrict__ seg_off, unsigned long long* bc
  ) {
    const uint32_t c = blockIdx.y, a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= na || seg_off[c] == seg_off[c + 1]) {
      return;
    }
    const size_t i = static_cast<size_t>(c) * na + a;
    if (sums[i] > 0.0) {
      atomicMin(&bc[seg_off[c] + flips[i]], static_cast<unsigned long long>(__double_as_longlong(sums[i])));
    }
  }

  template <typename FlipT>
  __global__ void k_seg_arg(
    const double* __restrict__ sums, const FlipT* __restrict__ flips, const uint32_t na,
    const uint32_t* __restrict__ seg_off, const unsigned long long* __restrict__ bc, uint32_t* ba
  ) {
    const uint32_t c = blockIdx.y, a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= na || seg_off[c] == seg_off[c + 1]) {
      return;
    }
    const size_t i = static_cast<size_t>(c) * na + a;
    const uint32_t k = seg_off[c] + flips[i];
    if (sums[i] > 0.0 && static_cast<unsigned long long>(__double_as_longlong(sums[i])) == bc[k]) {
      atomicMin(&ba[k], a);
    }
  }

  __global__ void k_seg_gather(
    const uint32_t* __restrict__ surv, uint32_t m, const uint32_t* __restrict__ key,
    const uint32_t* __restrict__ seg_off, const double* __restrict__ bucket,
    const uint32_t* __restrict__ arg, unsigned long long* ok, double* oc, uint32_t* of
  ) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m) {
      const uint32_t k = surv[j], c = key[k];
      ok[j] = (static_cast<unsigned long long>(c) << 32) | arg[k];
      oc[j] = bucket[k];
      of[j] = k - seg_off[c];
    }
  }

  // Fused batched fronts: one block per child does what k_seg_init, k_seg_min, k_seg_arg, the scan, copy_if, k_seg_gather
  // and sort_by_key do, with the same result. Buckets live in the child's segment of bc/ba (global, owned by this block).
  // The output (sorted by action) is written to the child's region [seg_off[c], seg_off[c] + count[c]) of the mapped
  // host buffers; the action order comes from a bitmap of the survivors' actions in shared memory.
  constexpr uint32_t kFrontThreads = 1024;
  template <typename FlipT>
  __global__ void __launch_bounds__(kFrontThreads) k_seg_fronts(
    const double* __restrict__ sums, const FlipT* __restrict__ flips, const uint32_t na,
    const uint32_t* __restrict__ seg_off, unsigned long long* bc, uint32_t* ba,
    unsigned long long* ok, double* oc, uint32_t* of, uint32_t* count
  ) {
    extern __shared__ uint32_t s_bits[];                                   // ceil(na / 32) words
    __shared__ double s_min[kFrontThreads];
    __shared__ uint32_t s_cnt[kFrontThreads];
    const uint32_t c = blockIdx.x, t = threadIdx.x, T = blockDim.x;
    const uint32_t begin = seg_off[c], nb = seg_off[c + 1] - begin;
    if (nb == 0) {
      if (t == 0) count[c] = 0;
      return;
    }
    unsigned long long* cb = bc + begin;
    uint32_t* cab = ba + begin;
    const uint32_t words = (na + 31) / 32;
    for (uint32_t k = t; k < nb; k += T) {
      cb[k] = kInfBits;
      cab[k] = kNoAction;
    }
    for (uint32_t w = t; w < words; w += T) s_bits[w] = 0;
    __syncthreads();

    // Bucket minimum, then the smallest action reaching it (as k_seg_min / k_seg_arg)
    const double* cs = sums + static_cast<size_t>(c) * na;
    const FlipT* cf = flips + static_cast<size_t>(c) * na;
    for (uint32_t a = t; a < na; a += T) {
      const double s = cs[a];
      if (s > 0.0) atomicMin(&cb[cf[a]], static_cast<unsigned long long>(__double_as_longlong(s)));
    }
    __syncthreads();
    for (uint32_t a = t; a < na; a += T) {
      const double s = cs[a];
      if (s > 0.0 && static_cast<unsigned long long>(__double_as_longlong(s)) == __ldcg(&cb[cf[a]])) atomicMin(&cab[cf[a]], a);
    }
    __syncthreads();

    // Exclusive prefix minimum over the buckets: each thread a contiguous chunk, a block scan of the chunk minima
    // Read through L2 (__ldcg): the buckets were updated by atomics, which bypass L1
    const auto bucket = [&](uint32_t k) { return __longlong_as_double(static_cast<long long>(__ldcg(&cb[k]))); };
    const uint32_t chunk = (nb + T - 1) / T, k0 = min(nb, t * chunk), k1 = min(nb, k0 + chunk);
    double local = __longlong_as_double(static_cast<long long>(kInfBits));
    for (uint32_t k = k0; k < k1; ++k) local = fmin(local, bucket(k));
    s_min[t] = local;
    __syncthreads();
    for (uint32_t d = 1; d < T; d <<= 1) {
      const double v = t >= d ? s_min[t - d] : s_min[t];
      __syncthreads();
      s_min[t] = fmin(s_min[t], v);
      __syncthreads();
    }
    const double excl = t == 0 ? __longlong_as_double(static_cast<long long>(kInfBits)) : s_min[t - 1];

    // Survivors (as IsSurvivor): mark their actions
    double run = excl;
    for (uint32_t k = k0; k < k1; ++k) {
      const double v = bucket(k);
      const uint32_t a = __ldcg(&cab[k]);
      if (a != kNoAction && v < run) atomicOr(&s_bits[a >> 5], 1u << (a & 31));
      run = fmin(run, v);
    }
    __syncthreads();

    // Rank of an action among the survivors = set bits before it: per-thread word chunk counts, exclusive block scan
    const uint32_t wchunk = (words + T - 1) / T, w0 = min(words, t * wchunk), w1 = min(words, w0 + wchunk);
    uint32_t bits = 0;
    for (uint32_t w = w0; w < w1; ++w) bits += __popc(s_bits[w]);
    s_cnt[t] = bits;
    __syncthreads();
    for (uint32_t d = 1; d < T; d <<= 1) {
      const uint32_t v = t >= d ? s_cnt[t - d] : 0;
      __syncthreads();
      s_cnt[t] += v;
      __syncthreads();
    }
    if (t == T - 1) count[c] = s_cnt[t];

    // Write each survivor at its rank in the child's output region
    run = excl;
    for (uint32_t k = k0; k < k1; ++k) {
      const double v = bucket(k);
      const uint32_t a = __ldcg(&cab[k]);
      if (a != kNoAction && v < run) {
        const uint32_t w = a >> 5, owner = w / wchunk;
        uint32_t rank = owner == 0 ? 0 : s_cnt[owner - 1];
        for (uint32_t x = owner * wchunk; x < w; ++x) rank += __popc(s_bits[x]);
        rank += __popc(s_bits[w] & ((1u << (a & 31)) - 1u));
        const uint32_t j = begin + rank;
        ok[j] = (static_cast<unsigned long long>(c) << 32) | a;
        oc[j] = v;
        of[j] = k;
      }
      run = fmin(run, v);
    }
  }

  bool ensure_buckets(size_t K) {
    if (K <= g.bucket_cap) {
      return true;
    }
    cudaFree(g.d_bucket_cost);
    cudaFree(g.d_bucket_act);
    cudaFree(g.d_prefix);
    cudaFree(g.d_keys);
    g.d_bucket_cost = nullptr;
    g.d_bucket_act = nullptr;
    g.d_prefix = nullptr;
    g.d_keys = nullptr;
    g.bucket_cap = 0;
    if (!check(cudaMalloc(&g.d_bucket_cost, K * sizeof(unsigned long long)), "cudaMalloc buckets")) {
      return false;
    }
    if (!check(cudaMalloc(&g.d_bucket_act, K * sizeof(uint32_t)), "cudaMalloc bucket args")) {
      return false;
    }
    if (!check(cudaMalloc(&g.d_prefix, K * sizeof(double)), "cudaMalloc prefix")) {
      return false;
    }
    if (!check(cudaMalloc(&g.d_keys, K * sizeof(uint32_t)), "cudaMalloc keys")) {
      return false;
    }
    g.bucket_cap = K;
    return true;
  }
}
// named (not anonymous) so Nsight Systems shows the kernels as streed_gpu::k_...; the rest of the file uses it unqualified
using namespace streed_gpu;

// Builds g.d_packed / g.d_cost_table from g.d_cost / g.d_flip and frees those; false keeps the float path.
static bool pack_cache(size_t total_entries) {
  if (const char* env = std::getenv("STREED_GPU_PACKED"); env != nullptr && std::strcmp(env, "0") == 0) {
    std::printf("   Packed GPU cache: off (STREED_GPU_PACKED=0)\n");
    return false;
  }
  if (g.max_entry_flip > 1) {
    std::printf("   Packed GPU cache: off (flip values up to %u, packing needs 0/1)\n", g.max_entry_flip);
    return false;
  }
  uint32_t *d_slots = nullptr, *d_counters = nullptr;
  uint16_t* d_slot_index = nullptr;
  bool ok = check(cudaMalloc(&d_slots, kHashSlots * sizeof(uint32_t)), "cudaMalloc cost hash")
    && check(cudaMalloc(&d_counters, 2 * sizeof(uint32_t)), "cudaMalloc cost counters")
    && check(cudaMemset(d_slots, 0xFF, kHashSlots * sizeof(uint32_t)), "clear cost hash")
    && check(cudaMemset(d_counters, 0, 2 * sizeof(uint32_t)), "clear cost counters");
  uint32_t counters[2] = {0, 1};
  if (ok) {
    k_collect_costs<<<4096, 256>>>(g.d_cost, total_entries, d_slots, d_counters, d_counters + 1);
    ok = check(cudaMemcpy(counters, d_counters, sizeof(counters), cudaMemcpyDeviceToHost), "collect costs");
  }
  if (ok && counters[1]) {
    std::printf("   Packed GPU cache: off (more than %u distinct cost values)\n", kMaxCostTable);
    ok = false;
  }
  std::vector<double> table;
  if (ok) {
    std::vector<uint32_t> slots(kHashSlots);
    ok = check(cudaMemcpy(slots.data(), d_slots, kHashSlots * sizeof(uint32_t), cudaMemcpyDeviceToHost),
               "download cost hash");
    std::vector<float> values;
    for (uint32_t key : slots) {
      if (key == kEmptySlot) continue;
      float v;
      std::memcpy(&v, &key, sizeof(v));
      values.push_back(v);
    }
    std::ranges::sort(values, [](float x, float y) {
      uint32_t a, b;
      std::memcpy(&a, &x, sizeof(a));
      std::memcpy(&b, &y, sizeof(b));
      return x < y || (x == y && a < b);
    });
    std::vector<uint16_t> slot_index(kHashSlots, 0);
    for (uint32_t h = 0; h < kHashSlots; ++h) {
      if (slots[h] == kEmptySlot) continue;
      const auto it = std::ranges::find_if(values, [&](float x) {
        return std::bit_cast<uint32_t>(x) == slots[h];
      });
      slot_index[h] = static_cast<uint16_t>(it - values.begin());
    }
    table.assign(values.begin(), values.end());
    g.cost_table_float = values.size() > kMaxDoubleCostTable;
    const void* table_src = g.cost_table_float ? static_cast<const void*>(values.data()) : table.data();
    const size_t table_bytes = values.size() * (g.cost_table_float ? sizeof(float) : sizeof(double));
    ok = ok && check(cudaMalloc(&d_slot_index, kHashSlots * sizeof(uint16_t)), "cudaMalloc slot index")
      && check(cudaMemcpy(d_slot_index, slot_index.data(), kHashSlots * sizeof(uint16_t), cudaMemcpyHostToDevice),
               "upload slot index")
      && check(cudaMalloc(&g.d_cost_table, table_bytes), "cudaMalloc cost table")
      && check(cudaMemcpy(g.d_cost_table, table_src, table_bytes, cudaMemcpyHostToDevice), "upload cost table");
  }
  if (ok && cudaMalloc(&g.d_packed, total_entries * sizeof(uint16_t)) != cudaSuccess) {
    cudaGetLastError();
    g.d_packed = nullptr;
    std::printf("   Packed GPU cache: off (not enough GPU memory to pack: %.1f MB more)\n",
                static_cast<double>(total_entries * sizeof(uint16_t)) / 1048576.0);
    ok = false;
  }
  if (ok) {
    k_pack_cache<<<4096, 256>>>(g.d_cost, g.d_flip, total_entries, d_slots, d_slot_index, g.d_packed);
    ok = check(cudaDeviceSynchronize(), "pack cache");
  }
  cudaFree(d_slots);
  cudaFree(d_counters);
  cudaFree(d_slot_index);
  if (!ok) {
    cudaFree(g.d_packed);
    cudaFree(g.d_cost_table);
    g.d_packed = nullptr;
    g.d_cost_table = nullptr;
    return false;
  }
  g.cost_table_size = static_cast<uint32_t>(table.size());
  g.h_table_values.assign(table.begin(), table.end());
  cudaFree(g.d_cost);
  cudaFree(g.d_flip);
  g.d_cost = nullptr;
  g.d_flip = nullptr;
  std::printf("   Packed GPU cache: %u distinct cost values (%s table), %.1f MB (float cache %.1f MB freed)\n",
              g.cost_table_size, g.cost_table_float ? "float" : "double",
              static_cast<double>(total_entries * sizeof(uint16_t)) / 1048576.0,
              static_cast<double>(total_entries * (sizeof(float) + sizeof(uint8_t))) / 1048576.0);
  return true;
}

// Fixed-point form of the cost table (needs the packed cache): Q = lowest set bit over all values, V = value / 2^Q.
// lo sums < n * 2^L <= 2^64 and hi sums < n * 2^(E - Q - L) <= 2^64 for up to max_instances instances.
static bool setup_exact() {
  if (const char* env = std::getenv("STREED_GPU_EXACT"); env != nullptr && std::strcmp(env, "0") == 0) {
    std::printf("   Exact sums: off (STREED_GPU_EXACT=0)\n");
    return false;
  }
  if (g.d_packed == nullptr) {
    std::printf("   Exact sums: off (needs the packed cache)\n");
    return false;
  }
  int Q = std::numeric_limits<int>::max(), E = std::numeric_limits<int>::min();
  for (float v : g.h_table_values) {
    if (!(v >= 0.0f) || !std::isfinite(v)) {
      std::printf("   Exact sums: off (negative or non-finite cost)\n");
      return false;
    }
    if (v == 0.0f) continue;
    int e;
    const double m = std::frexp(static_cast<double>(v), &e); // v = m * 2^e, m in [0.5, 1)
    const auto mant = static_cast<uint32_t>(std::ldexp(m, 24)); // v = mant * 2^(e - 24), exact
    Q = std::min(Q, e - 24 + __builtin_ctz(mant));
    E = std::max(E, e);
  }
  if (E == std::numeric_limits<int>::min()) {
    Q = 0;
    E = 0;
  } // all costs zero
  int nbits = 0;
  while ((1ull << nbits) <= g.max_instances) ++nbits; // n <= max_instances < 2^nbits
  const int L = 64 - nbits;
  if (E - Q > 128 - 2 * nbits) {
    std::printf("   Exact sums: off (costs span %d bits, at most %d fit for %u instances)\n", E - Q, 128 - 2 * nbits,
                g.max_instances);
    return false;
  }
  g.h_fixed_table.resize(g.h_table_values.size());
  std::vector<ulonglong2> limb_table(g.h_table_values.size());
  for (size_t k = 0; k < g.h_table_values.size(); ++k) {
    const float v = g.h_table_values[k];
    unsigned __int128 V = 0;
    if (v != 0.0f) {
      int e;
      const double m = std::frexp(static_cast<double>(v), &e);
      const auto mant = static_cast<uint32_t>(std::ldexp(m, 24));
      const int tz = __builtin_ctz(mant); // e - 24 + tz >= Q; e - 24 alone can be below Q
      V = static_cast<unsigned __int128>(mant >> tz) << (e - 24 + tz - Q);
    }
    g.h_fixed_table[k].x = static_cast<unsigned long long>(V >> L);
    g.h_fixed_table[k].y = static_cast<unsigned long long>(V & ((static_cast<unsigned __int128>(1) << L) - 1));
    limb_table[k].x = static_cast<unsigned long long>(V);
    limb_table[k].y = static_cast<unsigned long long>(V >> 64);
    if (fixed_sum_to_double(g.h_fixed_table[k].x, g.h_fixed_table[k].y, L, Q) != static_cast<double>(v)) {
      std::printf("   Exact sums: off (fixed-point round trip failed for %.9g)\n", v);
      return false;
    }
  }
  if (!check(cudaMalloc(&g.d_fixed_table, g.h_fixed_table.size() * sizeof(ulonglong2)), "cudaMalloc fixed table")
    || !check(cudaMemcpy(g.d_fixed_table, g.h_fixed_table.data(), g.h_fixed_table.size() * sizeof(ulonglong2),
                         cudaMemcpyHostToDevice), "upload fixed table")) {
    cudaFree(g.d_fixed_table);
    g.d_fixed_table = nullptr;
    return false;
  }
  g.fixed_L = L;
  g.fixed_Q = Q;
  std::printf("   Exact sums: on (fixed point 2^%d, %d-bit costs split at bit %d), depth-1 nodes batched\n", Q, E - Q,
              L);
  // Limbs for the tensor-core depth-1 sums: V < 2^(E - Q)
  const uint32_t ncl = std::max(1, (E - Q + 7) / 8);
  if (const char* env = std::getenv("STREED_GPU_SPLIT_TC"); env != nullptr && std::strcmp(env, "0") == 0) {
    std::printf("   Depth-1 tensor cores: off (STREED_GPU_SPLIT_TC=0)\n");
  }
  else if (ncl + 1 > kTcMaxLimbs) {
    std::printf("   Depth-1 tensor cores: off (%u cost limbs, at most %u)\n", ncl, kTcMaxLimbs - 1);
  }
  else if (check(cudaMalloc(&g.d_limb_table, limb_table.size() * sizeof(ulonglong2)), "cudaMalloc limb table")
    && check(cudaMemcpy(g.d_limb_table, limb_table.data(), limb_table.size() * sizeof(ulonglong2),
                        cudaMemcpyHostToDevice), "upload limb table")) {
    g.cost_limbs = ncl;
    std::printf("   Depth-1 tensor cores: on (%u cost limbs + flip)\n", ncl);
  }
  else {
    cudaFree(g.d_limb_table);
    g.d_limb_table = nullptr;
  }
  return true;
}

extern "C" void recourse_gpu_free() {
  if (prof.start) {
    cudaEventDestroy(prof.start);
    cudaEventDestroy(prof.sums_done);
    cudaEventDestroy(prof.end);
  }
  if (prof.parent_start) {
    cudaEventDestroy(prof.parent_start);
    cudaEventDestroy(prof.parent_end);
  }
  cudaFree(g.d_par_x);
  cudaFree(g.d_par_f);
  cudaFree(g.d_small_x);
  cudaFree(g.d_small_f);
  cudaFree(g.d_src);
  prof = BatchProfile{};  // no events, and the next solve's totals start at 0 (they added up over all solves)
  if (!g.cost_external) {
    cudaFree(g.d_cost);
    cudaFree(g.d_flip);
  }
  if (!g.packed_external) cudaFree(g.d_packed);
  cudaFree(g.d_cost_table);
  cudaFree(g.d_fixed_table);
  cudaFree(g.d_limb_table);
  cudaFree(g.d_bits);
  cudaFree(g.d_child_cost);
  cudaFree(g.d_child_flip);
  cudaFree(g.d_seg_off);
  cudaFree(g.d_seg_key);
  cudaFree(g.d_seg_cost);
  cudaFree(g.d_seg_act);
  cudaFree(g.d_seg_prefix);
  cudaFree(g.d_seg_surv);
  cudaFree(g.d_seg_out_key);
  cudaFree(g.d_seg_out_cost);
  cudaFree(g.d_seg_out_flip);
  cudaFreeHost(g.h_seg_out_key);
  cudaFreeHost(g.h_seg_out_cost);
  cudaFreeHost(g.h_seg_out_flip);
  cudaFreeHost(g.h_seg_count);
  g.h_seg_count = nullptr;
  g.count_cap = 0;
  cudaFree(g.d_ids);
  cudaFreeHost(g.h_ids);
  if (g.stream) cudaStreamDestroy(g.stream);
  cudaFree(g.d_sum_cost);
  cudaFree(g.d_sum_flip);
  cudaFree(g.d_bucket_cost);
  cudaFree(g.d_bucket_act);
  cudaFree(g.d_prefix);
  cudaFree(g.d_keys);
  cudaFree(g.d_out_act);
  cudaFree(g.d_out_cost);
  cudaFree(g.d_out_flip);
  cudaFreeHost(g.h_out_act);
  cudaFreeHost(g.h_out_cost);
  cudaFreeHost(g.h_out_flip);
  thrust_cache.release();
  g = GpuParetoCtx{};
}

extern "C" uint32_t* recourse_gpu_ids_buffer() {
  return g.h_ids;
}

static bool init_solver_buffers();

// Uploads the prediction cache (row-major instance x action) and allocates all work buffers.
extern "C" bool recourse_gpu_init(uint32_t num_actions, uint32_t max_instances, const float* h_cost,
                                  const uint8_t* h_flip) {
  recourse_gpu_free();
  g.num_actions = num_actions;
  g.max_instances = max_instances;
  const size_t total_entries = static_cast<size_t>(max_instances) * num_actions;
  std::printf("   Uploading cache to GPU: %.1f MB\n", static_cast<double>(total_entries * (sizeof(float) + sizeof(uint8_t))) / 1048576.0);
  if (!check(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking), "cudaStreamCreate")
    || !check(cudaMalloc(&g.d_cost, total_entries * sizeof(float)), "cudaMalloc cost")
    || !check(cudaMalloc(&g.d_flip, total_entries * sizeof(uint8_t)), "cudaMalloc flip")
    || !check(cudaMemcpy(g.d_cost, h_cost, total_entries * sizeof(float), cudaMemcpyHostToDevice), "upload cost")
    || !check(cudaMemcpy(g.d_flip, h_flip, total_entries * sizeof(uint8_t), cudaMemcpyHostToDevice), "upload flip")) {
    recourse_gpu_free();
    return false;
  }
  g.max_entry_flip = thrust::reduce(thrust::device, g.d_flip, g.d_flip + total_entries, 0u,
                                    thrust::maximum<uint32_t>());
  if (g.max_entry_flip == 0) g.max_entry_flip = 1;
  pack_cache(total_entries);
  return init_solver_buffers();
}

// Everything after the cache is on the GPU (g.d_packed or g.d_cost / g.d_flip): exact sums and the solver's buffers.
static bool init_solver_buffers() {
  const uint32_t num_actions = g.num_actions, max_instances = g.max_instances;
  g.exact = setup_exact();
  bool ok = check(cudaMalloc(&g.d_ids, max_instances * sizeof(uint32_t)), "cudaMalloc ids")
    && check(cudaHostAlloc(&g.h_ids, max_instances * sizeof(uint32_t), cudaHostAllocDefault), "cudaHostAlloc ids")
    && check(cudaMalloc(&g.d_sum_cost, num_actions * sizeof(double)), "cudaMalloc sum cost")
    && check(cudaMalloc(&g.d_sum_flip, num_actions * sizeof(uint32_t)), "cudaMalloc sum flip")
    && check(cudaMalloc(&g.d_out_act, num_actions * sizeof(uint32_t)), "cudaMalloc out act")
    && check(cudaMalloc(&g.d_out_cost, num_actions * sizeof(double)), "cudaMalloc out cost")
    && check(cudaMalloc(&g.d_out_flip, num_actions * sizeof(uint32_t)), "cudaMalloc out flip")
    && check(cudaHostAlloc(&g.h_out_act, num_actions * sizeof(uint32_t), cudaHostAllocDefault), "cudaHostAlloc out act")
    && check(cudaHostAlloc(&g.h_out_cost, num_actions * sizeof(double), cudaHostAllocDefault), "cudaHostAlloc out cost")
    && check(cudaHostAlloc(&g.h_out_flip, num_actions * sizeof(uint32_t), cudaHostAllocDefault),
             "cudaHostAlloc out flip")
    && ensure_buckets(static_cast<size_t>(max_instances) * g.max_entry_flip + 1);
  g.ready = ok;
  if (!ok) {
    recourse_gpu_free();
    return false;
  }
  std::printf("   GPU Pareto ready (max flip per entry %u, bucket capacity %zu)\n", g.max_entry_flip, g.bucket_cap);
  return ok;
}

// Cache built on the GPU by cache.py instead of prediction_cache.bin: d_packed holds per entry the rank of its cost in
// the sorted table h_table (ordered as pack_cache orders it) | the flip bit. The caller owns d_packed and keeps it alive
// until recourse_gpu_free. Above kMaxCostTable values the packed kernels can't hold the table, so it is unpacked into
// an owned float cache.
extern "C" bool recourse_gpu_init_packed(uint32_t num_actions, uint32_t max_instances, const uint16_t* d_packed,
                                         const float* h_table, uint32_t table_size) {
  recourse_gpu_free();
  g.num_actions = num_actions;
  g.max_instances = max_instances;
  const size_t total_entries = static_cast<size_t>(max_instances) * num_actions;
  if (!check(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking), "cudaStreamCreate")) {
    recourse_gpu_free();
    return false;
  }
  g.max_entry_flip = 1; // one flip bit per entry
  const char* env = std::getenv("STREED_GPU_PACKED");
  const bool packed_off = env != nullptr && std::strcmp(env, "0") == 0;
  if (!packed_off && table_size <= kMaxCostTable) {
    const std::vector<float> values(h_table, h_table + table_size);
    const std::vector<double> table(values.begin(), values.end());
    g.cost_table_float = values.size() > kMaxDoubleCostTable;
    const void* table_src = g.cost_table_float ? static_cast<const void*>(values.data()) : table.data();
    const size_t table_bytes = values.size() * (g.cost_table_float ? sizeof(float) : sizeof(double));
    if (!check(cudaMalloc(&g.d_cost_table, table_bytes), "cudaMalloc cost table")
      || !check(cudaMemcpy(g.d_cost_table, table_src, table_bytes, cudaMemcpyHostToDevice), "upload cost table")) {
      recourse_gpu_free();
      return false;
    }
    g.d_packed = const_cast<uint16_t*>(d_packed);
    g.packed_external = true;
    g.cost_table_size = table_size;
    g.h_table_values = values;
    std::printf("   Packed GPU cache from cache.py: %u distinct cost values (%s table), %.1f MB\n", g.cost_table_size,
                g.cost_table_float ? "float" : "double",
                static_cast<double>(total_entries * sizeof(uint16_t)) / 1048576.0);
  } else {
    float* d_table = nullptr;
    bool ok = check(cudaMalloc(&g.d_cost, total_entries * sizeof(float)), "cudaMalloc cost")
      && check(cudaMalloc(&g.d_flip, total_entries * sizeof(uint8_t)), "cudaMalloc flip")
      && check(cudaMalloc(&d_table, table_size * sizeof(float)), "cudaMalloc unpack table")
      && check(cudaMemcpy(d_table, h_table, table_size * sizeof(float), cudaMemcpyHostToDevice), "upload unpack table");
    if (ok) {
      k_unpack_cache<<<4096, 256>>>(d_packed, d_table, total_entries, g.d_cost, g.d_flip);
      ok = check(cudaDeviceSynchronize(), "unpack cache");
    }
    cudaFree(d_table);
    if (!ok) {
      recourse_gpu_free();
      return false;
    }
    if (packed_off) {
      std::printf("   Packed GPU cache: off (STREED_GPU_PACKED=0), unpacked the cache.py cache: %.1f MB\n",
                  static_cast<double>(total_entries * (sizeof(float) + sizeof(uint8_t))) / 1048576.0);
    } else {
      std::printf("   Packed GPU cache: off (more than %u distinct cost values), unpacked the cache.py cache: %.1f MB\n",
                  kMaxCostTable, static_cast<double>(total_entries * (sizeof(float) + sizeof(uint8_t))) / 1048576.0);
    }
  }
  return init_solver_buffers();
}

// Float cache built on the GPU by cache.py (flip values above 1, or too many distinct costs to pack). The caller owns
// d_cost / d_flip and keeps them alive until recourse_gpu_free.
extern "C" bool recourse_gpu_init_float(uint32_t num_actions, uint32_t max_instances, const float* d_cost,
                                        const uint8_t* d_flip) {
  recourse_gpu_free();
  g.num_actions = num_actions;
  g.max_instances = max_instances;
  const size_t total_entries = static_cast<size_t>(max_instances) * num_actions;
  if (!check(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking), "cudaStreamCreate")) {
    recourse_gpu_free();
    return false;
  }
  g.d_cost = const_cast<float*>(d_cost);
  g.d_flip = const_cast<uint8_t*>(d_flip);
  g.cost_external = true;
  g.max_entry_flip = thrust::reduce(thrust::device, g.d_flip, g.d_flip + total_entries, 0u,
                                    thrust::maximum<uint32_t>());
  if (g.max_entry_flip == 0) g.max_entry_flip = 1;
  std::printf("   Float GPU cache from cache.py (not packed): %.1f MB\n",
              static_cast<double>(total_entries * (sizeof(float) + sizeof(uint8_t))) / 1048576.0);
  return init_solver_buffers();
}

// Device to host copy, for RecourseGPU's host copy of the cache.py cache.
extern "C" bool recourse_gpu_download(const void* d_src, void* h_dst, size_t bytes) {
  return check(cudaMemcpy(h_dst, d_src, bytes, cudaMemcpyDeviceToHost), "download cache");
}

// Leaf Pareto front of per-action sums (d_sc, d_sf) of a leaf with n instances (flip sums <= n), into g.h_out_*.
// Result equals the serial Container<Recourse>::Add loop over actions 0..A-1 with the cost > 0 filter:
// non-dominated (cost, flip) points, ties resolved to the smallest action, sorted by action id.
static uint32_t front_from_sums(const double* d_sc, const uint32_t* d_sf, uint32_t n) {
  cudaStream_t stream = g.stream;
  const uint32_t na = g.num_actions;
  const size_t K = static_cast<size_t>(n) * g.max_entry_flip + 1;
  if (!ensure_buckets(K)) return 0;
  auto policy = thrust::cuda::par(thrust_cache).on(stream);

  const auto kb = static_cast<uint32_t>((K + 255) / 256);
  const uint32_t ab = (na + 255) / 256;
  k_bucket_init<<<kb, 256, 0, stream>>>(g.d_bucket_cost, g.d_bucket_act, static_cast<uint32_t>(K));
  k_bucket_min<<<ab, 256, 0, stream>>>(d_sc, d_sf, na, g.d_bucket_cost);
  k_bucket_arg<<<ab, 256, 0, stream>>>(d_sc, d_sf, na, g.d_bucket_cost, g.d_bucket_act);

  const auto* bucket = reinterpret_cast<const double*>(g.d_bucket_cost);
  thrust::exclusive_scan(
    policy,
    thrust::device_pointer_cast(bucket),
    thrust::device_pointer_cast(bucket) + static_cast<std::ptrdiff_t>(K),
    thrust::device_pointer_cast(g.d_prefix),
    std::numeric_limits<double>::infinity(),
    thrust::minimum<double>()
  );
  IsSurvivor pred{bucket, g.d_bucket_act, g.d_prefix};
  auto keys_end = thrust::copy_if(policy, thrust::counting_iterator<uint32_t>(0),
                                  thrust::counting_iterator<uint32_t>(static_cast<uint32_t>(K)),
                                  thrust::device_pointer_cast(g.d_keys), pred);
  const auto m = static_cast<uint32_t>(keys_end - thrust::device_pointer_cast(g.d_keys));
  if (m == 0) return 0;

  k_gather<<<(m + 255) / 256, 256, 0, stream>>>(g.d_keys, m, bucket, g.d_bucket_act, g.d_out_act, g.d_out_cost,
                                                g.d_out_flip);
  auto act = thrust::device_pointer_cast(g.d_out_act);
  auto vals = thrust::make_zip_iterator(thrust::make_tuple(thrust::device_pointer_cast(g.d_out_cost),
                                                           thrust::device_pointer_cast(g.d_out_flip)));
  thrust::sort_by_key(policy, act, act + m, vals);

  cudaMemcpyAsync(g.h_out_act, g.d_out_act, m * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(g.h_out_cost, g.d_out_cost, m * sizeof(double), cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(g.h_out_flip, g.d_out_flip, m * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
  if (!check(cudaStreamSynchronize(stream), "leaf front")) return 0;
  return m;
}

static bool offsets_fit_32bit() {
  return static_cast<size_t>(g.max_instances) * g.num_actions <= std::numeric_limits<uint32_t>::max();
}

template <typename TableT>
static void launch_leaf_sums_packed(const bool offsets_32bit, const uint32_t sum_blocks, const uint32_t n,
                                    const uint32_t na, cudaStream_t stream) {
  const size_t table_bytes = g.cost_table_size * sizeof(TableT);
  const auto* table = static_cast<const TableT*>(g.d_cost_table);
  if (offsets_32bit) {
    k_leaf_sums_packed<uint32_t, TableT><<<sum_blocks, kSumThreads, table_bytes, stream>>>(
      g.d_packed, table, g.cost_table_size, g.d_ids, n, na, g.d_sum_cost, g.d_sum_flip);
  }
  else {
    k_leaf_sums_packed<size_t, TableT><<<sum_blocks, kSumThreads, table_bytes, stream>>>(
      g.d_packed, table, g.cost_table_size, g.d_ids, n, na, g.d_sum_cost, g.d_sum_flip);
  }
}

extern "C" bool recourse_gpu_exact() {
  return g.ready && g.exact;
}

// Computes the leaf Pareto front for the first n instance ids in recourse_gpu_ids_buffer() (sorted ascending).
// Returns the front size; pointers stay valid until the next call.
extern "C" uint32_t recourse_gpu_leaf_front(uint32_t n, const uint32_t** out_act, const double** out_cost,
                                            const uint32_t** out_flip) {
  cudaStream_t stream = g.stream;
  *out_act = g.h_out_act;
  *out_cost = g.h_out_cost;
  *out_flip = g.h_out_flip;
  if (!g.ready || n == 0) return 0;
  const uint32_t na = g.num_actions;

  cudaMemcpyAsync(g.d_ids, g.h_ids, n * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
  const uint32_t sum_blocks = (na + kSumThreads - 1) / kSumThreads;
  const bool offsets_32bit = offsets_fit_32bit();
  if (g.exact) {
    if (offsets_32bit) {
      k_leaf_sums_exact<uint32_t><<<sum_blocks, kSumThreads, 0, stream>>>(g.d_packed, g.d_fixed_table, g.d_ids, n, na,
                                                                          g.fixed_L, g.fixed_Q, g.d_sum_cost,
                                                                          g.d_sum_flip);
    }
    else {
      k_leaf_sums_exact<size_t><<<sum_blocks, kSumThreads, 0, stream>>>(g.d_packed, g.d_fixed_table, g.d_ids, n, na,
                                                                        g.fixed_L, g.fixed_Q, g.d_sum_cost,
                                                                        g.d_sum_flip);
    }
  }
  else if (g.d_packed != nullptr) {
    if (g.cost_table_float) {
      launch_leaf_sums_packed<float>(offsets_32bit, sum_blocks, n, na, stream);
    }
    else {
      launch_leaf_sums_packed<double>(offsets_32bit, sum_blocks, n, na, stream);
    }
  }
  else if (offsets_32bit) {
    k_leaf_sums<uint32_t><<<sum_blocks, kSumThreads, 0, stream>>>(g.d_cost, g.d_flip, g.d_ids, n, na, g.d_sum_cost,
                                                                  g.d_sum_flip);
  }
  else {
    k_leaf_sums<size_t><<<sum_blocks, kSumThreads, 0, stream>>>(g.d_cost, g.d_flip, g.d_ids, n, na, g.d_sum_cost,
                                                                g.d_sum_flip);
  }
  return front_from_sums(g.d_sum_cost, g.d_sum_flip, n);
}

// Tensor-core split sums with the smallest row-tile variant that holds a block's features (+ the all-ones row).
// The variants request the largest shared-memory carveout once, so their blocks are limited by registers, not smem.
template <typename OffT, uint32_t RT, typename FlipT, bool kExact = false>
static void launch_split_sums_tc(const dim3 grid, const uint32_t words, const uint32_t n, const uint32_t na,
                                 const uint32_t nsel, ulonglong2* out_x = nullptr, uint32_t* out_xf = nullptr) {
  static const bool carveout_set = [] {
    cudaFuncSetAttribute(k_split_sums_tc<OffT, RT, FlipT, kExact>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    return true;
  }();
  (void)carveout_set;
  k_split_sums_tc<OffT, RT, FlipT, kExact><<<grid, kTcThreads, 0, g.stream>>>(
    g.d_packed, g.d_limb_table, g.d_ids, g.d_bits, words, n, na, nsel, g.cost_limbs, g.fixed_Q, g.d_child_cost,
    reinterpret_cast<FlipT*>(g.d_child_flip), out_x, out_xf);
}

// Exact sums (sibling subtraction) into out_x / out_xf: rows = nsel features + totals
template <typename OffT>
static void launch_split_sums_tc_exact(const dim3 grid, const uint32_t words, const uint32_t n, const uint32_t na,
                                       const uint32_t nsel, ulonglong2* out_x, uint32_t* out_xf) {
  const uint32_t rows = std::min(nsel, kTcChunk) + 1;
  if (rows <= 32) launch_split_sums_tc<OffT, 2, uint32_t, true>(grid, words, n, na, nsel, out_x, out_xf);
  else if (rows <= 64) launch_split_sums_tc<OffT, 4, uint32_t, true>(grid, words, n, na, nsel, out_x, out_xf);
  else launch_split_sums_tc<OffT, kTcMaxRowTiles, uint32_t, true>(grid, words, n, na, nsel, out_x, out_xf);
}

template <typename OffT, typename FlipT>
static void launch_split_sums_tc(const dim3 grid, const uint32_t words, const uint32_t n, const uint32_t na,
                                 const uint32_t nsel) {
  const uint32_t rows = std::min(nsel, kTcChunk) + 1;
  if (rows <= 32) launch_split_sums_tc<OffT, 2, FlipT>(grid, words, n, na, nsel);
  else if (rows <= 64) launch_split_sums_tc<OffT, 4, FlipT>(grid, words, n, na, nsel);
  else launch_split_sums_tc<OffT, kTcMaxRowTiles, FlipT>(grid, words, n, na, nsel);
}

template <typename OffT>
static void launch_split_sums_tc(const dim3 grid, const uint32_t words, const uint32_t n, const uint32_t na,
                                 const uint32_t nsel) {
  if (g.child_flip16) launch_split_sums_tc<OffT, uint16_t>(grid, words, n, na, nsel);
  else launch_split_sums_tc<OffT, uint32_t>(grid, words, n, na, nsel);
}

// Depth-1 batch (exact mode only): sums of the 2 * nsel children of the node whose n instance ids (sorted ascending)
// are in recourse_gpu_ids_buffer(); h_bits[i * words + w] bit k = selected feature 32w + k present on instance i.
extern "C" bool recourse_gpu_split_sums(const uint32_t n, const uint32_t* h_bits, const uint32_t words, const uint32_t nsel) {
  if (!g.ready || !g.exact || n == 0 || nsel == 0) return false;
  cudaStream_t stream = g.stream;
  const uint32_t na = g.num_actions;
  const size_t bits_needed = static_cast<size_t>(n) * words;
  if (bits_needed > g.bits_cap) {
    cudaFree(g.d_bits);
    g.d_bits = nullptr;
    g.bits_cap = 0;
    if (!check(cudaMalloc(&g.d_bits, bits_needed * sizeof(uint32_t)), "cudaMalloc split bits")) return false;
    g.bits_cap = bits_needed;
  }
  const size_t child_needed = static_cast<size_t>(2) * nsel * na;
  if (child_needed > g.child_cap) {
    cudaFree(g.d_child_cost);
    cudaFree(g.d_child_flip);
    g.d_child_cost = nullptr;
    g.d_child_flip = nullptr;
    g.child_cap = 0;
    if (!check(cudaMalloc(&g.d_child_cost, child_needed * sizeof(double)), "cudaMalloc child sums")
      || !check(cudaMalloc(&g.d_child_flip, child_needed * sizeof(uint32_t)), "cudaMalloc child flips")) {
      return false;
    }
    g.child_cap = child_needed;
  }
  if (!prof.start) {
    cudaEventCreate(&prof.start);
    cudaEventCreate(&prof.sums_done);
    cudaEventCreate(&prof.end);
  }
  cudaEventRecord(prof.start, stream);
  cudaMemcpyAsync(g.d_ids, g.h_ids, n * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(g.d_bits, h_bits, bits_needed * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
  // A child's flip sum is at most n * max_entry_flip: 16-bit flips when that fits (less traffic in sums and fronts)
  g.child_flip16 = static_cast<uint64_t>(n) * g.max_entry_flip <= 0xFFFFu;
  const bool off32 = offsets_fit_32bit();
  const auto run_exact = [&](double* out_cost, uint32_t* out_flip) {
    const dim3 grid((nsel + kSplitFeatures - 1) / kSplitFeatures, (na + kSumThreads - 1) / kSumThreads);
    const auto launch = [&](auto* flip) {
      if (off32) {
        k_split_sums_exact<uint32_t><<<grid, kSumThreads, 0, stream>>>(g.d_packed, g.d_fixed_table, g.d_ids, g.d_bits,
                                                                       words, n, na, nsel, g.fixed_L, g.fixed_Q,
                                                                       out_cost, flip);
      }
      else {
        k_split_sums_exact<size_t><<<grid, kSumThreads, 0, stream>>>(g.d_packed, g.d_fixed_table, g.d_ids, g.d_bits,
                                                                     words, n, na, nsel, g.fixed_L, g.fixed_Q,
                                                                     out_cost, flip);
      }
    };
    if (g.child_flip16) launch(reinterpret_cast<uint16_t*>(out_flip));
    else launch(out_flip);
  };
  if (g.d_limb_table == nullptr) {
    run_exact(g.d_child_cost, g.d_child_flip);
    return check(cudaGetLastError(), "split sums");
  }
  const dim3 grid((na + kTcActions - 1) / kTcActions, (nsel + kTcChunk - 1) / kTcChunk);
  if (off32) {
    launch_split_sums_tc<uint32_t>(grid, words, n, na, nsel);
  }
  else {
    launch_split_sums_tc<size_t>(grid, words, n, na, nsel);
  }
  if (!check(cudaGetLastError(), "split sums (tensor cores)")) {
    std::printf("   Depth-1 tensor cores: off from now on (launch failed)\n");
    cudaFree(g.d_limb_table);
    g.d_limb_table = nullptr;
    run_exact(g.d_child_cost, g.d_child_flip);
    return check(cudaGetLastError(), "split sums");
  }

  // STREED_GPU_SPLIT_CHECK=1: compare every output with k_split_sums_exact (debug only, slow)
  static const bool split_check = [] {
    const char* env = std::getenv("STREED_GPU_SPLIT_CHECK");
    return env != nullptr && std::strcmp(env, "0") != 0;
  }();
  if (split_check) {
    double* d_ref_cost = nullptr;
    uint32_t* d_ref_flip = nullptr;
    if (!check(cudaMalloc(&d_ref_cost, child_needed * sizeof(double)), "cudaMalloc check sums")
      || !check(cudaMalloc(&d_ref_flip, child_needed * sizeof(uint32_t)), "cudaMalloc check flips")) {
      std::exit(1);
    }
    run_exact(d_ref_cost, d_ref_flip);
    std::vector<double> tc_cost(child_needed), ref_cost(child_needed);
    std::vector<uint32_t> tc_flip(child_needed), ref_flip(child_needed);
    const size_t flip_bytes = g.child_flip16 ? sizeof(uint16_t) : sizeof(uint32_t);
    std::vector<unsigned char> tc_raw(child_needed * flip_bytes), ref_raw(child_needed * flip_bytes);
    cudaMemcpyAsync(tc_cost.data(), g.d_child_cost, child_needed * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(tc_raw.data(), g.d_child_flip, tc_raw.size(), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(ref_cost.data(), d_ref_cost, child_needed * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(ref_raw.data(), d_ref_flip, ref_raw.size(), cudaMemcpyDeviceToHost, stream);
    if (!check(cudaStreamSynchronize(stream), "split check")) std::exit(1);
    cudaFree(d_ref_cost);
    cudaFree(d_ref_flip);
    for (size_t i = 0; i < child_needed; ++i) {
      if (g.child_flip16) {
        tc_flip[i] = reinterpret_cast<const uint16_t*>(tc_raw.data())[i];
        ref_flip[i] = reinterpret_cast<const uint16_t*>(ref_raw.data())[i];
      } else {
        tc_flip[i] = reinterpret_cast<const uint32_t*>(tc_raw.data())[i];
        ref_flip[i] = reinterpret_cast<const uint32_t*>(ref_raw.data())[i];
      }
    }
    size_t bad = 0;
    for (size_t i = 0; i < child_needed; ++i) {
      if (std::memcmp(&tc_cost[i], &ref_cost[i], sizeof(double)) != 0 || tc_flip[i] != ref_flip[i]) {
        if (bad++ < 5) {
          std::printf("SPLIT MISMATCH child %zu action %zu: tc %.17g %u | exact %.17g %u\n", i / na, i % na,
                      tc_cost[i], tc_flip[i], ref_cost[i], ref_flip[i]);
        }
      }
    }
    static size_t checked = 0;
    ++checked;
    if (bad > 0) {
      std::printf("SPLIT MISMATCH: %zu of %zu outputs differ (n=%u, nsel=%u)\n", bad, child_needed, n, nsel);
      std::exit(1);
    }
    if (checked % 25 == 1) std::printf("   split check: batch %zu identical (n=%u, nsel=%u)\n", checked, n, nsel);
  }
  return true;
}

// Grows a device buffer to `count` elements (contents not kept)
template <typename T>
static bool ensure_device(T*& ptr, size_t& cap, const size_t count, const char* what) {
  if (count <= cap) return true;
  cudaFree(ptr);
  ptr = nullptr;
  cap = 0;
  if (!check(cudaMalloc(&ptr, count * sizeof(T)), what)) return false;
  cap = count;
  return true;
}

// The ids (recourse_gpu_ids_buffer(), n of them) and the n x words bits of a sums pass, to the GPU (async)
static bool upload_ids_bits(const uint32_t n, const uint32_t* h_bits, const uint32_t words) {
  const size_t bits_needed = static_cast<size_t>(n) * words;
  if (!ensure_device(g.d_bits, g.bits_cap, bits_needed, "cudaMalloc split bits")) return false;
  cudaMemcpyAsync(g.d_ids, g.h_ids, n * sizeof(uint32_t), cudaMemcpyHostToDevice, g.stream);
  cudaMemcpyAsync(g.d_bits, h_bits, bits_needed * sizeof(uint32_t), cudaMemcpyHostToDevice, g.stream);
  return true;
}

// Sibling subtraction is possible: exact sums on tensor cores
extern "C" bool recourse_gpu_subtract_ready() {
  return g.ready && g.exact && g.d_limb_table != nullptr;
}

// Sibling subtraction, parent pass: the exact present sums of each of a depth-2 node's nf features over its n
// instance ids (in recourse_gpu_ids_buffer(); h_bits as recourse_gpu_split_sums) and its totals, kept on the GPU for
// the following recourse_gpu_pair_sums calls. Waits for the GPU: the ids buffer may be refilled right after.
extern "C" bool recourse_gpu_parent_sums(const uint32_t n, const uint32_t* h_bits, const uint32_t words, const uint32_t nf) {
  if (!recourse_gpu_subtract_ready() || n == 0 || nf == 0) return false;
  const uint32_t na = g.num_actions;
  const size_t rows = static_cast<size_t>(nf + 1) * na;
  if (!ensure_device(g.d_par_x, g.par_cap, rows, "cudaMalloc parent sums")
    || !ensure_device(g.d_par_f, g.par_f_cap, rows, "cudaMalloc parent flips")) {
    g.par_rows = 0;
    return false;
  }
  if (!prof.parent_start) {
    cudaEventCreate(&prof.parent_start);
    cudaEventCreate(&prof.parent_end);
  }
  cudaEventRecord(prof.parent_start, g.stream);
  if (!upload_ids_bits(n, h_bits, words)) return false;
  const dim3 grid((na + kTcActions - 1) / kTcActions, (nf + kTcChunk - 1) / kTcChunk);
  if (offsets_fit_32bit()) launch_split_sums_tc_exact<uint32_t>(grid, words, n, na, nf, g.d_par_x, g.d_par_f);
  else launch_split_sums_tc_exact<size_t>(grid, words, n, na, nf, g.d_par_x, g.d_par_f);
  cudaEventRecord(prof.parent_end, g.stream);
  if (!check(cudaGetLastError(), "parent sums") || !check(cudaStreamSynchronize(g.stream), "parent sums")) {
    g.par_rows = 0;
    return false;
  }
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, prof.parent_start, prof.parent_end);
  prof.sums_ms += ms;
  g.par_rows = nf;
  return true;
}

// Sibling subtraction, one split of that node: the exact sums of its smaller child over nu features (its n instance
// ids in recourse_gpu_ids_buffer(), h_bits n x words), then the 2 * nslots children's doubles of
// recourse_gpu_split_sums: slot k from small row src[nslots + k], or parent row src[k] minus it (src[k] != kNoRow,
// the larger child). n_parent bounds the children's flips. Then recourse_gpu_split_fronts as after
// recourse_gpu_split_sums.
extern "C" bool recourse_gpu_pair_sums(const uint32_t n, const uint32_t* h_bits, const uint32_t words, const uint32_t nu,
                                       const uint32_t* h_src, const uint32_t nslots, const uint32_t n_parent) {
  if (!recourse_gpu_subtract_ready() || g.par_rows == 0 || n == 0 || nu == 0 || nslots == 0) return false;
  cudaStream_t stream = g.stream;
  const uint32_t na = g.num_actions;
  const size_t small_rows = static_cast<size_t>(nu + 1) * na;
  if (!ensure_device(g.d_small_x, g.small_cap, small_rows, "cudaMalloc small sums")
    || !ensure_device(g.d_small_f, g.small_f_cap, small_rows, "cudaMalloc small flips")) {
    return false;
  }
  const size_t child_needed = static_cast<size_t>(2) * nslots * na;
  if (child_needed > g.child_cap) {
    cudaFree(g.d_child_cost);
    cudaFree(g.d_child_flip);
    g.d_child_cost = nullptr;
    g.d_child_flip = nullptr;
    g.child_cap = 0;
    if (!check(cudaMalloc(&g.d_child_cost, child_needed * sizeof(double)), "cudaMalloc child sums")
      || !check(cudaMalloc(&g.d_child_flip, child_needed * sizeof(uint32_t)), "cudaMalloc child flips")) {
      return false;
    }
    g.child_cap = child_needed;
  }
  if (!ensure_device(g.d_src, g.src_cap, 2 * static_cast<size_t>(nslots), "cudaMalloc combine sources")) return false;
  if (!prof.start) {
    cudaEventCreate(&prof.start);
    cudaEventCreate(&prof.sums_done);
    cudaEventCreate(&prof.end);
  }
  cudaEventRecord(prof.start, stream);
  if (!upload_ids_bits(n, h_bits, words)) return false;
  cudaMemcpyAsync(g.d_src, h_src, 2 * static_cast<size_t>(nslots) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
  const dim3 grid((na + kTcActions - 1) / kTcActions, (nu + kTcChunk - 1) / kTcChunk);
  if (offsets_fit_32bit()) launch_split_sums_tc_exact<uint32_t>(grid, words, n, na, nu, g.d_small_x, g.d_small_f);
  else launch_split_sums_tc_exact<size_t>(grid, words, n, na, nu, g.d_small_x, g.d_small_f);
  g.child_flip16 = static_cast<uint64_t>(n_parent) * g.max_entry_flip <= 0xFFFFu;
  const dim3 cgrid((na + kSumThreads - 1) / kSumThreads, nslots);
  if (g.child_flip16) {
    k_split_combine<uint16_t><<<cgrid, kSumThreads, 0, stream>>>(
      g.d_par_x, g.d_par_f, g.par_rows, g.d_small_x, g.d_small_f, nu, g.d_src, nslots, na, g.fixed_Q,
      g.d_child_cost, reinterpret_cast<uint16_t*>(g.d_child_flip));
  } else {
    k_split_combine<uint32_t><<<cgrid, kSumThreads, 0, stream>>>(
      g.d_par_x, g.d_par_f, g.par_rows, g.d_small_x, g.d_small_f, nu, g.d_src, nslots, na, g.fixed_Q,
      g.d_child_cost, g.d_child_flip);
  }
  return check(cudaGetLastError(), "pair sums");
}

static bool ensure_seg_buffers(uint32_t nchild, size_t total) {
  if (nchild + 1 > g.seg_cap) {
    cudaFree(g.d_seg_off);
    g.d_seg_off = nullptr;
    g.seg_cap = 0;
    if (!check(cudaMalloc(&g.d_seg_off, (nchild + 1) * sizeof(uint32_t)), "cudaMalloc segment offsets")) {
      return false;
    }
    g.seg_cap = nchild + 1;
  }
  if (total <= g.bucket_total_cap) {
    return true;
  }
  cudaFree(g.d_seg_key);
  cudaFree(g.d_seg_cost);
  cudaFree(g.d_seg_act);
  cudaFree(g.d_seg_prefix);
  cudaFree(g.d_seg_surv);
  cudaFree(g.d_seg_out_key);
  cudaFree(g.d_seg_out_cost);
  cudaFree(g.d_seg_out_flip);
  cudaFreeHost(g.h_seg_out_key);
  cudaFreeHost(g.h_seg_out_cost);
  cudaFreeHost(g.h_seg_out_flip);
  g.d_seg_key = g.d_seg_act = g.d_seg_surv = g.d_seg_out_flip = g.h_seg_out_flip = nullptr;
  g.d_seg_cost = g.d_seg_out_key = g.h_seg_out_key = nullptr;
  g.d_seg_prefix = g.d_seg_out_cost = g.h_seg_out_cost = nullptr;
  g.bucket_total_cap = 0;
  const size_t cap = total + total / 4; // grow with headroom: node sizes vary
  if (!check(cudaMalloc(&g.d_seg_key, cap * sizeof(uint32_t)), "cudaMalloc segment keys")
    || !check(cudaMalloc(&g.d_seg_cost, cap * sizeof(unsigned long long)), "cudaMalloc segment buckets")
    || !check(cudaMalloc(&g.d_seg_act, cap * sizeof(uint32_t)), "cudaMalloc segment args")
    || !check(cudaMalloc(&g.d_seg_prefix, cap * sizeof(double)), "cudaMalloc segment prefix")
    || !check(cudaMalloc(&g.d_seg_surv, cap * sizeof(uint32_t)), "cudaMalloc segment survivors")
    || !check(cudaMalloc(&g.d_seg_out_key, cap * sizeof(unsigned long long)), "cudaMalloc segment out keys")
    || !check(cudaMalloc(&g.d_seg_out_cost, cap * sizeof(double)), "cudaMalloc segment out cost")
    || !check(cudaMalloc(&g.d_seg_out_flip, cap * sizeof(uint32_t)), "cudaMalloc segment out flip")
    || !check(cudaHostAlloc(&g.h_seg_out_key, cap * sizeof(unsigned long long), cudaHostAllocMapped),
              "cudaHostAlloc segment keys")
    || !check(cudaHostAlloc(&g.h_seg_out_cost, cap * sizeof(double), cudaHostAllocMapped),
              "cudaHostAlloc segment cost")
    || !check(cudaHostAlloc(&g.h_seg_out_flip, cap * sizeof(uint32_t), cudaHostAllocMapped),
              "cudaHostAlloc segment flip"))
    return false;
  g.bucket_total_cap = cap;
  return true;
}

// Thrust path for the batched fronts (fallback, and reference for STREED_GPU_FRONTS_CHECK): the fronts of all children
// into g.d_seg_out_*, grouped by child and sorted by action. g.d_seg_off must be uploaded. Returns the number of
// points; copy_if synchronizes the stream.
static uint32_t split_fronts_thrust(const uint32_t nchild, const size_t total) {
  cudaStream_t stream = g.stream;
  auto policy = thrust::cuda::par(thrust_cache).on(stream);
  const uint32_t na = g.num_actions;
  k_seg_init<<<nchild, 256, 0, stream>>>(g.d_seg_off, g.d_seg_cost, g.d_seg_act, g.d_seg_key);
  const dim3 grid((na + 255) / 256, nchild);
  const auto min_arg = [&](const auto* flips) {
    k_seg_min<<<grid, 256, 0, stream>>>(g.d_child_cost, flips, na, g.d_seg_off, g.d_seg_cost);
    k_seg_arg<<<grid, 256, 0, stream>>>(g.d_child_cost, flips, na, g.d_seg_off, g.d_seg_cost, g.d_seg_act);
  };
  if (g.child_flip16) min_arg(reinterpret_cast<const uint16_t*>(g.d_child_flip));
  else min_arg(g.d_child_flip);

  const auto* bucket = reinterpret_cast<const double*>(g.d_seg_cost);
  const auto key = thrust::device_pointer_cast(g.d_seg_key);
  thrust::exclusive_scan_by_key(
    policy, key, key + static_cast<std::ptrdiff_t>(total), thrust::device_pointer_cast(bucket),
    thrust::device_pointer_cast(g.d_seg_prefix), std::numeric_limits<double>::infinity(),
    thrust::equal_to<uint32_t>(), thrust::minimum<double>()
  );
  const IsSurvivor pred{bucket, g.d_seg_act, g.d_seg_prefix};
  const auto surv_end = thrust::copy_if(
    policy, thrust::counting_iterator<uint32_t>(0),
    thrust::counting_iterator<uint32_t>(static_cast<uint32_t>(total)),
    thrust::device_pointer_cast(g.d_seg_surv), pred
  );
  const auto m = static_cast<uint32_t>(surv_end - thrust::device_pointer_cast(g.d_seg_surv));
  if (m == 0) return 0;
  k_seg_gather<<<(m + 255) / 256, 256, 0, stream>>>(
    g.d_seg_surv, m, g.d_seg_key, g.d_seg_off, bucket, g.d_seg_act,
    g.d_seg_out_key, g.d_seg_out_cost, g.d_seg_out_flip
  );
  const auto out_k = thrust::device_pointer_cast(g.d_seg_out_key);
  const auto vals = thrust::make_zip_iterator(
  thrust::make_tuple(thrust::device_pointer_cast(g.d_seg_out_cost),
    thrust::device_pointer_cast(g.d_seg_out_flip))
  );
  thrust::sort_by_key(policy, out_k, out_k + m, vals);
  return m;
}

// Per-child front counts of k_seg_fronts, in pinned host memory the kernel writes to directly
static bool ensure_count_buffer(uint32_t nchild) {
  if (nchild <= g.count_cap) {
    return true;
  }
  cudaFreeHost(g.h_seg_count);
  g.h_seg_count = nullptr;
  g.count_cap = 0;
  if (!check(cudaHostAlloc(&g.h_seg_count, nchild * sizeof(uint32_t), cudaHostAllocMapped), "cudaHostAlloc front counts")) {
    return false;
  }
  g.count_cap = nchild;
  return true;
}

// Fronts of the children of the last recourse_gpu_split_sums call, in one batch (one sync). child_n[c] = instances
// of child c (2k + 1 = selected feature k present, 2k = absent), 0 to skip it. Returns the total number of front
// points, grouped by child and sorted by action within a child: out_key[j] = (child << 32) | action. Each child's
// front equals what front_from_sums returns for it.
// One k_seg_fronts launch writes every child's front into its region of the pinned output buffers; the regions are
// then moved together on the host. Falls back to the Thrust path when the action bitmap does not fit in shared memory.
extern "C" uint32_t recourse_gpu_split_fronts
(
  const uint32_t* child_n, uint32_t nchild,
  const unsigned long long** out_key,
  const double** out_cost, const uint32_t** out_flip
) {
  *out_key = g.h_seg_out_key;
  *out_cost = g.h_seg_out_cost;
  *out_flip = g.h_seg_out_flip;
  if (!g.ready || !g.exact || nchild == 0) return 0;
  std::vector<uint32_t> seg_off(nchild + 1, 0);
  for (uint32_t c = 0; c < nchild; ++c) {
    seg_off[c + 1] = seg_off[c] + (child_n[c] ? child_n[c] * g.max_entry_flip + 1 : 0);
  }
  const size_t total = seg_off[nchild];
  if (total == 0 || !ensure_seg_buffers(nchild, total)) {
    return 0;
  }
  *out_key = g.h_seg_out_key;
  *out_cost = g.h_seg_out_cost;
  *out_flip = g.h_seg_out_flip;
  cudaStream_t stream = g.stream;
  const uint32_t na = g.num_actions;
  cudaEventRecord(prof.sums_done, stream);
  cudaMemcpyAsync(g.d_seg_off, seg_off.data(), (nchild + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);

  constexpr size_t kMaxBitmapBytes = 36 * 1024; // + the kernel's 12 KB static arrays stay under the 48 KB default
  const size_t bitmap_bytes = static_cast<size_t>((na + 31) / 32) * sizeof(uint32_t);
  uint32_t m = 0;
  if (bitmap_bytes <= kMaxBitmapBytes && ensure_count_buffer(nchild)) {
    unsigned long long* dk = nullptr;
    double* dc = nullptr;
    uint32_t* df = nullptr;
    uint32_t* dn = nullptr;
    if (!check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dk), g.h_seg_out_key, 0), "mapped front keys")
      || !check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dc), g.h_seg_out_cost, 0), "mapped front costs")
      || !check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&df), g.h_seg_out_flip, 0), "mapped front flips")
      || !check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dn), g.h_seg_count, 0), "mapped front counts")) {
      return 0;
    }
    if (g.child_flip16) {
      k_seg_fronts<<<nchild, kFrontThreads, bitmap_bytes, stream>>>(
        g.d_child_cost, reinterpret_cast<const uint16_t*>(g.d_child_flip), na, g.d_seg_off, g.d_seg_cost, g.d_seg_act,
        dk, dc, df, dn
      );
    } else {
      k_seg_fronts<<<nchild, kFrontThreads, bitmap_bytes, stream>>>(
        g.d_child_cost, g.d_child_flip, na, g.d_seg_off, g.d_seg_cost, g.d_seg_act, dk, dc, df, dn
      );
    }
    cudaEventRecord(prof.end, stream);
    if (!check(cudaStreamSynchronize(stream), "split fronts")) return 0;
    // Move the child regions together (ascending child order, so each move goes left or stays)
    for (uint32_t c = 0; c < nchild; ++c) {
      const uint32_t n = g.h_seg_count[c];
      if (n > 0 && seg_off[c] != m) {
        std::memmove(g.h_seg_out_key + m, g.h_seg_out_key + seg_off[c], n * sizeof(unsigned long long));
        std::memmove(g.h_seg_out_cost + m, g.h_seg_out_cost + seg_off[c], n * sizeof(double));
        std::memmove(g.h_seg_out_flip + m, g.h_seg_out_flip + seg_off[c], n * sizeof(uint32_t));
      }
      m += n;
    }

    // STREED_GPU_FRONTS_CHECK=1: compare with the Thrust path (debug only, slow)
    static const bool fronts_check = [] {
      const char* env = std::getenv("STREED_GPU_FRONTS_CHECK");
      return env != nullptr && std::strcmp(env, "0") != 0;
    }();
    if (fronts_check) {
      const std::vector<unsigned long long> fk(g.h_seg_out_key, g.h_seg_out_key + m);
      const std::vector<double> fc(g.h_seg_out_cost, g.h_seg_out_cost + m);
      const std::vector<uint32_t> ff(g.h_seg_out_flip, g.h_seg_out_flip + m);
      const uint32_t mr = split_fronts_thrust(nchild, total);
      cudaMemcpyAsync(g.h_seg_out_key, g.d_seg_out_key, mr * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(g.h_seg_out_cost, g.d_seg_out_cost, mr * sizeof(double), cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(g.h_seg_out_flip, g.d_seg_out_flip, mr * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
      if (!check(cudaStreamSynchronize(stream), "fronts check")) std::exit(1);
      bool same = mr == m;
      for (uint32_t j = 0; same && j < m; ++j) {
        same = fk[j] == g.h_seg_out_key[j] && std::memcmp(&fc[j], &g.h_seg_out_cost[j], sizeof(double)) == 0
          && ff[j] == g.h_seg_out_flip[j];
      }
      if (!same) {
        std::printf("FRONTS MISMATCH: fused %u points, thrust %u points (nchild=%u)\n", m, mr, nchild);
        std::exit(1);
      }
      static size_t checked = 0;
      if (++checked % 1000 == 1) std::printf("   fronts check: batch %zu identical (%u points)\n", checked, m);
    }
  } else {
    m = split_fronts_thrust(nchild, total);
    if (m == 0) return 0;
    cudaMemcpyAsync(g.h_seg_out_key, g.d_seg_out_key, m * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(g.h_seg_out_cost, g.d_seg_out_cost, m * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(g.h_seg_out_flip, g.d_seg_out_flip, m * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(prof.end, stream);
    if (!check(cudaStreamSynchronize(stream), "split fronts")) return 0;
  }
  if (m == 0) return 0;
  float sums_ms = 0.0f, fronts_ms = 0.0f;
  cudaEventElapsedTime(&sums_ms, prof.start, prof.sums_done);
  cudaEventElapsedTime(&fronts_ms, prof.sums_done, prof.end);
  prof.sums_ms += sums_ms;
  prof.fronts_ms += fronts_ms;
  ++prof.batches;
  prof.front_points += m;
  prof.buckets += total;
  return m;
}

// Depth-1 batch profile of the current solve (only batches that produced a front are counted)
extern "C" void recourse_gpu_batch_profile(double* sums_ms, double* fronts_ms, unsigned long long* batches,
                                           unsigned long long* front_points, unsigned long long* buckets) {
  *sums_ms = prof.sums_ms;
  *fronts_ms = prof.fronts_ms;
  *batches = prof.batches;
  *front_points = prof.front_points;
  *buckets = prof.buckets;
}

