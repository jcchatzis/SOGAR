//
// recourse_metal_api.h
// Part of the Recourse Task for Actionable-Recourse optimization in STreeD
// IKC (Ioannis Chatzis), 2026
//
#pragma once
#include <cstddef>
#include <cstdint>

// The Metal side of recourse-metal (recourse_metal_device.mm), a plain C interface so that the Objective-C++ file
// does not include the solver headers. The calls share the GPU buffers: one at a time (recourse-metal serializes the
// search's and its look-ahead worker's calls), and their outputs are valid until the next call.
//
// recourse_metal_init: the packed cache is mapped for the GPU in place when it is page aligned (Apple silicon shares
// memory between CPU and GPU), copied otherwise. fixed: per cost index the fixed-point value as {hi, lo} (see
// RecourseMetal). gpu_fronts: set up recourse_metal_split_fronts (falls back to recourse_metal_split_sums when its
// kernel is unavailable). pattern_runs: the depth-1 kernels take RecourseMetalRuns (see below; they fall back to the
// row-by-row kernels when those cannot be built). fast_rows (with pattern_runs): the run loop takes 4 rows at a time,
// adds a run with a branch per feature, and reads 32-bit row offsets when the cache has fewer than 2^32 entries
// (recourse_metal_row_offsets). fast_offer: the fronts kernel skips rounding a sum whose truncated value already
// loses. message receives the device description or the reason setup failed.
extern "C" bool recourse_metal_init(const uint16_t* packed, uint32_t num_actions, uint32_t num_instances,
                                    const uint64_t* fixed, uint32_t table_size, bool gpu_fronts, bool pattern_runs,
                                    bool fast_rows, bool fast_offer, char* message, size_t message_size);
// Per action, the exact fixed-point sums over the leaf instances ids[0..n): hi and lo parts and the flip count, in
// buffers owned by the Metal side and valid until the next call. False (and the reason in stderr) on a GPU error.
extern "C" bool recourse_metal_leaf_sums(const uint32_t* ids, uint32_t n, const uint64_t** out_hi,
                                         const uint64_t** out_lo, const uint32_t** out_flip);
// Depth-1 node: the selected features per recourse_metal_split_sums call (a multiple of 8; 0 when the split buffers
// could not be allocated)
extern "C" uint32_t recourse_metal_split_features();
// Pattern runs of a depth-1 call: the instances sorted, per group g of W = `group` selected features (k0 + Wg ..
// k0 + Wg + W - 1; W is 8 or 16), by which of them are present (a W-bit pattern; bit j: feature k0 + Wg + j, only
// features below k0 + nk), so the kernel adds a row once into its run and a run once into the features of its pattern.
// order[g * n .. g * n + n): the instance ids in group g's order (times num_actions when recourse_metal_row_offsets()
// is true); runs[run_off[g] .. run_off[g + 1]): group g's runs in that order, each (end << W) | pattern, end the run's
// exclusive end in the group's order (n < 2^24 for W = 8, n < 2^16 for W = 16). common != 0: every group has the same
// order (the threadgroups then hold the groups of 32 actions, see recourse_metal_device.mm). W = 16 needs
// recourse_metal_group16() and k0 a multiple of 16; the calls' feature chunks are multiples of 16.
struct RecourseMetalRuns {
  const uint32_t* order;
  const uint32_t* runs;
  const uint32_t* run_off;  // ceil(nk / W) + 1 entries
  uint32_t group;           // W: 8 or 16
  uint32_t common;
};
// True when the 16-wide depth-1 kernels are set up: the fronts kernel, and with pair also the parent and pair kernels
extern "C" bool recourse_metal_group16(bool pair);
// True when the depth-1 kernels in use take pattern runs: the depth-1 calls then need runs (not nullptr)
extern "C" bool recourse_metal_pattern_runs();
// True when the run order must hold row offsets (instance id * num_actions) instead of instance ids
extern "C" bool recourse_metal_row_offsets();
// Depth-1 node over the instances ids[0..n) (ascending): for the selected features [k0, k0 + nk) (k0 a multiple of 8,
// nk <= recourse_metal_split_features()), per child and action the exact sums as recourse_metal_leaf_sums, at
// [(child - 2 * k0) * num_actions + a]; child 2k is the side without feature k, 2k + 1 the side with it.
// bits[i * words + w] bit j: selected feature 32w + j present on instance ids[i]. runs: as above (nullptr when
// recourse_metal_pattern_runs() is false).
extern "C" bool recourse_metal_split_sums(const uint32_t* ids, uint32_t n, const uint32_t* bits, uint32_t words,
                                          uint32_t k0, uint32_t nk, const RecourseMetalRuns* runs,
                                          const uint64_t** out_hi, const uint64_t** out_lo, const uint32_t** out_flip);
// Depth-1 node with the leaf results on the GPU: the same sums as recourse_metal_split_sums, but instead of all of
// them, per needed child only the candidates for its front. Child c in [0, 2 nk) is child 2 k0 + c of the node
// (as above); needed[c] != 0 for the children wanted; bucket_off (2 nk + 1 entries) the prefix sums of child size + 1
// (0 for a child not needed), the child's flip buckets; L: fixed-point split (sum = hi * 2^L + lo). Child c's
// candidates are out[c * num_actions .. c * num_actions + count[c]) in no particular order: key = the IEEE bits of
// the child's exact sum rounded to nearest double (cost = ldexp(bit_cast<double>(key), Q)), action, flip count. Zero
// sums are left out (as on the CPU), and every action whose key has the smallest upper 32 bits of its flip bucket is
// among them, so the cheapest action per flip count (ties: the lowest action) taken over the candidates is exact.
struct RecourseMetalCandidate {
  uint64_t key;
  uint32_t action;
  uint32_t flip;
};
// The selected features per recourse_metal_split_fronts call (a multiple of 16); 0 when not set up
extern "C" uint32_t recourse_metal_front_features();
extern "C" bool recourse_metal_split_fronts(const uint32_t* ids, uint32_t n, const uint32_t* bits, uint32_t words,
                                            uint32_t k0, uint32_t nk, const RecourseMetalRuns* runs, uint32_t L,
                                            const uint8_t* needed, const uint32_t* bucket_off,
                                            const RecourseMetalCandidate** out, const uint32_t** count);
// Sibling subtraction (the look-ahead worker's splits, with the leaf results on the GPU): a depth-2 node's sums are
// kept on the GPU, and of each split only the smaller child is summed; the larger child's sums are the node's minus
// the smaller's, exact as all sums are integers (the same words a direct sum gives).
// True when both kernels below are set up
extern "C" bool recourse_metal_subtract_ready();
// The node's sums over its instances ids[0..n) (ascending) for its features [k0, k0 + nk) (bits, runs: as
// recourse_metal_split_sums): the sums of the instances with feature k at row k, and with k0 == 0 the node total at
// row total_row; rows 0 .. total_row are kept until the next call (one call with k0 = 0, nk = total_row is the usual)
extern "C" bool recourse_metal_parent_sums(const uint32_t* ids, uint32_t n, const uint32_t* bits, uint32_t words,
                                           uint32_t k0, uint32_t nk, const RecourseMetalRuns* runs, uint32_t total_row);
// The selected features per recourse_metal_pair_fronts call (a multiple of 16; 0 when not set up)
extern "C" uint32_t recourse_metal_pair_features();
// A split of the node of the last recourse_metal_parent_sums, as recourse_metal_split_fronts over the smaller child's
// instances ids[0..n) for the selected features [k0, k0 + nk): children 2k (without feature k) and 2k + 1 (with it) are
// the smaller child's; 2 nk + 2k and 2 nk + 2k + 1 the same of the larger child, from the node's sums minus the smaller
// child's (parent_row[k]: selected feature k0 + k's row in the node's sums, total_row: the node total's row). needed and
// bucket_off have 4 nk (+ 1) entries; out and count as recourse_metal_split_fronts.
extern "C" bool recourse_metal_pair_fronts(const uint32_t* ids, uint32_t n, const uint32_t* bits, uint32_t words,
                                           uint32_t k0, uint32_t nk, const RecourseMetalRuns* runs, uint32_t L,
                                           const uint8_t* needed, const uint32_t* bucket_off,
                                           const uint32_t* parent_row, uint32_t total_row,
                                           const RecourseMetalCandidate** out, const uint32_t** count);
// The depth-1 calls (split sums and fronts, parent sums, pair fronts) since recourse_metal_init, in seconds: kernel =
// the GPU's own start-to-end time of their command buffers, setup = the host work in them before the commit (copies,
// clears, encoding); the rest of a call is the launch and the wait for the GPU
extern "C" void recourse_metal_split_times(double* kernel_seconds, double* setup_seconds);
// Kernel time per kind of depth-1 call since recourse_metal_init: [0] split sums, [1] split fronts (direct batches),
// [2] parent sums and [3] pair fronts (sibling subtraction); the GPU's start-to-end time of the command buffers.
// Diagnostic (STREED_METAL_DIAG=N, N >= 1): every N-th fronts call and every N-th pair call runs again without the
// offers (no_offers; pair calls: nor the larger child's subtraction) and without the offers and the packed reads
// (no_reads); diag_seconds is the real kernel time of those same calls, so the shares are exact for the sample. The
// results always come from the real kernels. diag_every is 0 when the diagnostic is off.
struct RecourseMetalKernelTimes {
  uint32_t diag_every;
  uint64_t calls[4];
  double seconds[4];
  uint64_t diag_calls[2];  // [0] split fronts, [1] pair fronts
  double diag_seconds[2];
  double no_offers[2];
  double no_reads[2];
};
extern "C" void recourse_metal_kernel_times(RecourseMetalKernelTimes* out);
extern "C" void recourse_metal_free();
