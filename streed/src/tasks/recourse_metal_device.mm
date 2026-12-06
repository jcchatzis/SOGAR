//
// recourse_metal_device.mm
// Implementation of the Recourse Metal Task for Actionable-Recourse optimization in STreeD
// IKC (Ioannis Chatzis), 2026
//
// Metal side of recourse-metal (Objective-C++, ARC). The kernels are compiled from source when the task starts, so a
// build needs only the Command Line Tools (no offline Metal compiler).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "tasks/recourse_metal_api.h"

namespace {
  // Per action (one thread each), the exact sums over the leaf instances: every cost index maps to its fixed-point
  // value hi * 2^L + lo; integer adds only (Apple GPUs have no doubles), so the result does not depend on the order.
  // Every kernel is compiled with WIDE 1 (hi and lo sums) or, when every hi part is zero, WIDE 0: lo sums only, one
  // 64-bit word instead of two (Apple GPUs emulate 64-bit adds), and the hi sums written as 0. Exact either way: the
  // lo parts are below 2^L = 2^(64 - nbits) and a leaf has fewer than 2^nbits instances, so no lo sum overflows.
  const char* kLeafSumsSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Fixed {
  ulong hi;
  ulong lo;
};

kernel void leaf_sums_exact(device const ushort* packed [[buffer(0)]],
                            device const Fixed* fixed [[buffer(1)]],
                            device const uint* ids [[buffer(2)]],
                            device ulong* out_hi [[buffer(3)]],
                            device ulong* out_lo [[buffer(4)]],
                            device uint* out_flip [[buffer(5)]],
                            constant uint& n [[buffer(6)]],
                            constant uint& na [[buffer(7)]],
                            uint a [[thread_position_in_grid]]) {
  if (a >= na) return;
  ulong hs = 0;
  ulong ls = 0;
  uint f = 0;
  for (uint i = 0; i < n; ++i) {
    const ushort v = packed[ulong(ids[i]) * na + a];
#if WIDE
    const Fixed x = fixed[v & 0x7FFF];
    hs += x.hi;
    ls += x.lo;
#else
    ls += fixed[v & 0x7FFF].lo;
#endif
    f += v >> 15;
  }
  out_hi[a] = hs;
  out_lo[a] = ls;
  out_flip[a] = f;
}
)MSL";

  // Depth-1 node: thread (a, g) sums, over the node's instances, the node total and the side with each of the 8
  // selected features k0 + 8g .. k0 + 8g + 7 present (one pass over the rows for 16 children); the side without is
  // the total minus the side with, exact as the sums are integers. Child 2k: without feature k, 2k + 1: with it.
  // Both depth-1 kernels are compiled with RUNS 1 (pattern runs, RecourseMetalRuns: the rows come sorted by which of
  // the 8 features they have, so a row is added once into its run and a run once into the features it has; the
  // pattern is the same for every action, so the loops do not diverge) or RUNS 0 (every row into all 8, masked).
  // PARENT 1 (sibling subtraction, parent_sums_exact's pipeline): a depth-2 node's sums for its pair calls, the side
  // with feature k at row k0 + k and the total at row total_row, instead of both children of each feature.
  const char* kSplitSumsSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

// GROUP: the selected features per thread (8 or 16); a run is (end << GROUP) | pattern
#if GROUP == 16
#define GROUP_MASK 0xFFFFu
#else
#define GROUP_MASK 0xFFu
#endif

struct Fixed {
  ulong hi;
  ulong lo;
};

// The packed entry of row i of the thread's run order (ROW_OFFSETS: the order holds id * na, so no 64-bit multiply)
#if DIAG == 2
#define ROW_ENTRY(i) ushort((rows[i] + a) & DIAG_MASK)  // diagnostic: no packed read
#elif ROW_OFFSETS
#define ROW_ENTRY(i) packed[rows[i] + a]
#else
#define ROW_ENTRY(i) packed[ulong(rows[i]) * na + a]
#endif
// One row into the run's sums
#if WIDE
#define ADD_ROW(v) { const Fixed x_ = fixed[(v) & 0x7FFF]; run_hi += x_.hi; run_lo += x_.lo; run_flip += (v) >> 15; }
#else
#define ADD_ROW(v) { run_lo += fixed[(v) & 0x7FFF].lo; run_flip += (v) >> 15; }
#endif

kernel void split_sums_exact(device const ushort* packed [[buffer(0)]],
                             device const Fixed* fixed [[buffer(1)]],
                             device const uint* ids [[buffer(2)]],
                             device const uint* bits [[buffer(3)]],
                             device ulong* out_hi [[buffer(4)]],
                             device ulong* out_lo [[buffer(5)]],
                             device uint* out_flip [[buffer(6)]],
                             constant uint& n [[buffer(7)]],
                             constant uint& na [[buffer(8)]],
                             constant uint& words [[buffer(9)]],
                             constant uint& k0 [[buffer(10)]],
                             constant uint& nk [[buffer(11)]],
#if RUNS
                             device const uint* order [[buffer(12)]],
                             device const uint* runs [[buffer(13)]],
                             device const uint* run_off [[buffer(14)]],
#endif
#if PARENT
                             constant uint& total_row [[buffer(15)]],
#endif
                             uint2 pos [[thread_position_in_grid]]) {
  const uint a = pos.x;
  const uint g = pos.y;
  if (a >= na || GROUP * g >= nk) return;
  ulong total_hi = 0;
  ulong total_lo = 0;
  uint total_flip = 0;
  ulong hs[GROUP];
  ulong ls[GROUP];
  uint fs[GROUP];
  #pragma unroll
  for (uint k = 0; k < GROUP; ++k) {
    hs[k] = 0;
    ls[k] = 0;
    fs[k] = 0;
  }
#if RUNS
  device const uint* rows = order + ulong(g) * n;
  uint i = 0;
  for (uint r = run_off[g]; r < run_off[g + 1]; ++r) {
    const uint run = runs[r];
    const uint stop = run >> GROUP;
#if WIDE
    ulong run_hi = 0;
#endif
    ulong run_lo = 0;
    uint run_flip = 0;
#if FAST_ROWS
    // four rows at a time: their loads do not depend on each other, so they are in flight together
    for (; i + 4 <= stop; i += 4) {
      const ushort v0 = ROW_ENTRY(i);
      const ushort v1 = ROW_ENTRY(i + 1);
      const ushort v2 = ROW_ENTRY(i + 2);
      const ushort v3 = ROW_ENTRY(i + 3);
      ADD_ROW(v0);
      ADD_ROW(v1);
      ADD_ROW(v2);
      ADD_ROW(v3);
    }
#endif
    for (; i < stop; ++i) {
      const ushort v = ROW_ENTRY(i);
      ADD_ROW(v);
    }
#if WIDE
    total_hi += run_hi;
#endif
    total_lo += run_lo;
    total_flip += run_flip;
    const uint present = run & GROUP_MASK;
#if FAST_ROWS
    // the pattern is the same for every thread of the group, so these branches do not diverge, and the features
    // the run lacks cost nothing
    #pragma unroll
    for (uint k = 0; k < GROUP; ++k) {
      if (((present >> k) & 1u) != 0) {
#if WIDE
        hs[k] += run_hi;
#endif
        ls[k] += run_lo;
        fs[k] += run_flip;
      }
    }
#else
    if (present != 0) {
      #pragma unroll
      for (uint k = 0; k < GROUP; ++k) {
        const ulong mask = ulong(0) - ulong((present >> k) & 1u);
#if WIDE
        hs[k] += run_hi & mask;
#endif
        ls[k] += run_lo & mask;
        fs[k] += run_flip & uint(mask);
      }
    }
#endif
  }
#else
  const uint first = k0 + GROUP * g;  // the selected feature of bit 0 (k0 is a multiple of GROUP: its bits share a word)
  const uint word = first / 32;
  const uint shift = first % 32;
  for (uint i = 0; i < n; ++i) {
    const ushort v = packed[ulong(ids[i]) * na + a];
#if WIDE
    const Fixed x = fixed[v & 0x7FFF];
    const ulong xhi = x.hi;
    const ulong xlo = x.lo;
    total_hi += xhi;
#else
    const ulong xlo = fixed[v & 0x7FFF].lo;
#endif
    const uint f = v >> 15;
    total_lo += xlo;
    total_flip += f;
    const uint present = (bits[ulong(i) * words + word] >> shift) & GROUP_MASK;
    #pragma unroll
    for (uint k = 0; k < GROUP; ++k) {
      const ulong mask = ulong(0) - ulong((present >> k) & 1u);
#if WIDE
      hs[k] += xhi & mask;
#endif
      ls[k] += xlo & mask;
      fs[k] += f & uint(mask);
    }
  }
#endif
#if PARENT
  #pragma unroll
  for (uint k = 0; k < GROUP; ++k) {
    if (GROUP * g + k < nk) {
      const ulong row = ulong(k0 + GROUP * g + k) * na + a;
      out_hi[row] = hs[k];
      out_lo[row] = ls[k];
      out_flip[row] = fs[k];
    }
  }
  if (g == 0 && k0 == 0) {
    const ulong row = ulong(total_row) * na + a;
    out_hi[row] = total_hi;
    out_lo[row] = total_lo;
    out_flip[row] = total_flip;
  }
#else
  #pragma unroll
  for (uint k = 0; k < GROUP; ++k) {
    if (GROUP * g + k < nk) {
      const ulong with_feature = ulong(2 * (GROUP * g + k) + 1) * na + a;
      const ulong without_feature = with_feature - na;
      out_hi[with_feature] = hs[k];
      out_lo[with_feature] = ls[k];
      out_flip[with_feature] = fs[k];
      out_hi[without_feature] = total_hi - hs[k];
      out_lo[without_feature] = total_lo - ls[k];
      out_flip[without_feature] = total_flip - fs[k];
    }
  }
#endif
}
)MSL";

  // Depth-1 node with the leaf results on the GPU: the sums as split_sums_exact, then per child and action the exact
  // sum T = hi * 2^L + lo rounded to the IEEE bits of the nearest double (double_bits: as recourse_metal.cpp's
  // FixedToDouble, integer operations only). Positive doubles order like their bits, so the cheapest action of a flip
  // count has the smallest bits. bucket_hi keeps per child and flip count the smallest upper 32 bits seen so far; an
  // action is written out (a candidate) when its upper bits are at most that value when it runs. The final minimum
  // never exceeds the value an action sees, so every action with the minimal upper bits, the cheapest included, is a
  // candidate; the host takes the exact minimum (ties: the lowest action) over the few candidates.
  // PAIR 1 (sibling subtraction, the pair_fronts pipeline): the instances are the smaller child of a split of a
  // depth-2 node whose sums parent_sums_exact left on the GPU; the larger child's sums are the node's minus these, word
  // by word (each word an exact integer sum, the smaller child's rows a subset of the node's, so nothing wraps), which
  // are the words a direct sum over the larger child gives. Its children are 2 nk + 2k and 2 nk + 2k + 1.
  const char* kSplitFrontsSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

// GROUP: the selected features per thread (8 or 16); a run is (end << GROUP) | pattern
#if GROUP == 16
#define GROUP_MASK 0xFFFFu
#else
#define GROUP_MASK 0xFFu
#endif

struct Fixed {
  ulong hi;
  ulong lo;
};

struct Candidate {
  ulong key;
  uint action;
  uint flip;
};

// The packed entry of row i of the thread's run order (ROW_OFFSETS: the order holds id * na, so no 64-bit multiply)
#if DIAG == 2
#define ROW_ENTRY(i) ushort((rows[i] + a) & DIAG_MASK)  // diagnostic: no packed read
#elif ROW_OFFSETS
#define ROW_ENTRY(i) packed[rows[i] + a]
#else
#define ROW_ENTRY(i) packed[ulong(rows[i]) * na + a]
#endif
// One row into the run's sums
#if WIDE
#define ADD_ROW(v) { const Fixed x_ = fixed[(v) & 0x7FFF]; run_hi += x_.hi; run_lo += x_.lo; run_flip += (v) >> 15; }
#else
#define ADD_ROW(v) { run_lo += fixed[(v) & 0x7FFF].lo; run_flip += (v) >> 15; }
#endif

uint clz64(ulong x) {
  return (x >> 32) != 0 ? clz(uint(x >> 32)) : 32 + clz(uint(x));
}

// The IEEE-754 bits of t1 * 2^64 + t0 rounded to nearest (ties to even); 0 for 0
ulong double_bits(ulong t1, ulong t0) {
  if (t1 == 0 && t0 == 0) return 0;
  const uint msb = t1 != 0 ? 127 - clz64(t1) : 63 - clz64(t0);
  uint e = msb;
  ulong m;
  if (msb < 53) {
    m = t0 << (52 - msb);
  } else {
    const uint shift = msb - 52;  // 1 .. 75
    bool up;
    if (shift < 64) {
      m = (t0 >> shift) | (t1 << (64 - shift));
      const ulong rem = t0 & ((ulong(1) << shift) - 1);
      const ulong halfway = ulong(1) << (shift - 1);
      up = rem > halfway || (rem == halfway && (m & 1) != 0);
    } else if (shift == 64) {
      m = t1;
      const ulong halfway = ulong(1) << 63;
      up = t0 > halfway || (t0 == halfway && (m & 1) != 0);
    } else {
      const uint s = shift - 64;  // 1 .. 11
      m = t1 >> s;
      const ulong rem_hi = t1 & ((ulong(1) << s) - 1);
      const ulong halfway_hi = ulong(1) << (s - 1);
      up = rem_hi > halfway_hi || (rem_hi == halfway_hi && (t0 != 0 || (m & 1) != 0));
    }
    if (up) {
      m += 1;
      if ((m >> 53) != 0) {
        m >>= 1;
        e += 1;
      }
    }
  }
  return (ulong(e + 1023) << 52) | (m & ((ulong(1) << 52) - 1));
}

// The upper 32 bits of the IEEE bits of t1 * 2^64 + t0 (not 0) truncated to a double instead of rounded. Rounding
// adds 0 or 1 to the 64-bit pattern, so double_bits' upper 32 bits are these or these + 1, never less.
uint truncated_upper_bits(ulong t1, ulong t0) {
  const uint msb = t1 != 0 ? 127 - clz64(t1) : 63 - clz64(t0);
  ulong top;  // the leading one at bit 20, the 20 bits below it under it
  if (msb < 20) {
    top = t0 << (20 - msb);
  } else {
    const uint low = msb - 20;
    if (low >= 64) {
      top = t1 >> (low - 64);
    } else if (low == 0) {
      top = t0;
    } else {
      top = (t0 >> low) | (t1 << (64 - low));
    }
  }
  return ((msb + 1023) << 20) | (uint(top) & 0xFFFFFu);
}

void offer(ulong hs, ulong ls, uint f, uint c, uint a, uint L, uint na, device const uint* bucket_off,
                  device atomic_uint* bucket_hi, device atomic_uint* count, device Candidate* out) {
  const ulong t0 = ls + (hs << L);  // L in [1, 63]
  const ulong t1 = (hs >> (64 - L)) + (t0 < ls ? 1 : 0);
#if FAST_OFFER
  if (t1 == 0 && t0 == 0) return;  // zero cost: left out, as on the CPU
  const uint first = bucket_off[c];
  if (f >= bucket_off[c + 1] - first) return;  // a flip count above the child size cannot occur
  device atomic_uint* b = bucket_hi + first + f;
  const uint seen = atomic_load_explicit(b, memory_order_relaxed);
  // the rounded key's upper bits are at least the truncated ones: when those already exceed what the bucket holds,
  // the action is no candidate (as below) and the rounding is skipped, which is most actions once the bucket is low
  if (truncated_upper_bits(t1, t0) > seen) return;
  const ulong key = double_bits(t1, t0);
  const uint kh = uint(key >> 32);
  if (kh <= seen) {
#else
  const ulong key = double_bits(t1, t0);
  if (key == 0) return;  // zero cost: left out, as on the CPU
  const uint first = bucket_off[c];
  if (f >= bucket_off[c + 1] - first) return;  // a flip count above the child size cannot occur
  device atomic_uint* b = bucket_hi + first + f;
  const uint kh = uint(key >> 32);
  if (kh <= atomic_load_explicit(b, memory_order_relaxed)) {
#endif
    atomic_fetch_min_explicit(b, kh, memory_order_relaxed);
    const uint slot = atomic_fetch_add_explicit(count + c, 1u, memory_order_relaxed);
    out[ulong(c) * na + slot] = Candidate{key, a, f};
  }
}

kernel void split_fronts_exact(device const ushort* packed [[buffer(0)]],
                               device const Fixed* fixed [[buffer(1)]],
                               device const uint* ids [[buffer(2)]],
                               device const uint* bits [[buffer(3)]],
                               device const uchar* needed [[buffer(4)]],
                               device const uint* bucket_off [[buffer(5)]],
                               device atomic_uint* bucket_hi [[buffer(6)]],
                               device atomic_uint* count [[buffer(7)]],
                               device Candidate* out [[buffer(8)]],
                               constant uint& n [[buffer(9)]],
                               constant uint& na [[buffer(10)]],
                               constant uint& words [[buffer(11)]],
                               constant uint& k0 [[buffer(12)]],
                               constant uint& nk [[buffer(13)]],
                               constant uint& L [[buffer(14)]],
#if RUNS
                               device const uint* order [[buffer(15)]],
                               device const uint* runs [[buffer(16)]],
                               device const uint* run_off [[buffer(17)]],
#endif
#if PAIR
                               device const ulong* parent_hi [[buffer(18)]],
                               device const ulong* parent_lo [[buffer(19)]],
                               device const uint* parent_flip [[buffer(20)]],
                               device const uint* parent_row [[buffer(21)]],
                               constant uint& total_row [[buffer(22)]],
#endif
                               uint2 pos [[thread_position_in_grid]]) {
  const uint a = pos.x;
  const uint g = pos.y;
  if (a >= na || GROUP * g >= nk) return;
  ulong total_hi = 0;
  ulong total_lo = 0;
  uint total_flip = 0;
  ulong hs[GROUP];
  ulong ls[GROUP];
  uint fs[GROUP];
  #pragma unroll
  for (uint k = 0; k < GROUP; ++k) {
    hs[k] = 0;
    ls[k] = 0;
    fs[k] = 0;
  }
#if RUNS
  device const uint* rows = order + ulong(g) * n;
  uint i = 0;
  for (uint r = run_off[g]; r < run_off[g + 1]; ++r) {
    const uint run = runs[r];
    const uint stop = run >> GROUP;
#if WIDE
    ulong run_hi = 0;
#endif
    ulong run_lo = 0;
    uint run_flip = 0;
#if FAST_ROWS
    // four rows at a time: their loads do not depend on each other, so they are in flight together
    for (; i + 4 <= stop; i += 4) {
      const ushort v0 = ROW_ENTRY(i);
      const ushort v1 = ROW_ENTRY(i + 1);
      const ushort v2 = ROW_ENTRY(i + 2);
      const ushort v3 = ROW_ENTRY(i + 3);
      ADD_ROW(v0);
      ADD_ROW(v1);
      ADD_ROW(v2);
      ADD_ROW(v3);
    }
#endif
    for (; i < stop; ++i) {
      const ushort v = ROW_ENTRY(i);
      ADD_ROW(v);
    }
#if WIDE
    total_hi += run_hi;
#endif
    total_lo += run_lo;
    total_flip += run_flip;
    const uint present = run & GROUP_MASK;
#if FAST_ROWS
    // the pattern is the same for every thread of the group, so these branches do not diverge, and the features
    // the run lacks cost nothing
    #pragma unroll
    for (uint k = 0; k < GROUP; ++k) {
      if (((present >> k) & 1u) != 0) {
#if WIDE
        hs[k] += run_hi;
#endif
        ls[k] += run_lo;
        fs[k] += run_flip;
      }
    }
#else
    if (present != 0) {
      #pragma unroll
      for (uint k = 0; k < GROUP; ++k) {
        const ulong mask = ulong(0) - ulong((present >> k) & 1u);
#if WIDE
        hs[k] += run_hi & mask;
#endif
        ls[k] += run_lo & mask;
        fs[k] += run_flip & uint(mask);
      }
    }
#endif
  }
#else
  const uint first = k0 + GROUP * g;  // the selected feature of bit 0 (k0 is a multiple of GROUP: its bits share a word)
  const uint word = first / 32;
  const uint shift = first % 32;
  for (uint i = 0; i < n; ++i) {
#if DIAG == 2
    const ushort v = ushort((ids[i] + a) & DIAG_MASK);  // diagnostic: no packed read
#else
    const ushort v = packed[ulong(ids[i]) * na + a];
#endif
#if WIDE
    const Fixed x = fixed[v & 0x7FFF];
    const ulong xhi = x.hi;
    const ulong xlo = x.lo;
    total_hi += xhi;
#else
    const ulong xlo = fixed[v & 0x7FFF].lo;
#endif
    const uint f = v >> 15;
    total_lo += xlo;
    total_flip += f;
    const uint present = (bits[ulong(i) * words + word] >> shift) & GROUP_MASK;
    #pragma unroll
    for (uint k = 0; k < GROUP; ++k) {
      const ulong mask = ulong(0) - ulong((present >> k) & 1u);
#if WIDE
      hs[k] += xhi & mask;
#endif
      ls[k] += xlo & mask;
      fs[k] += f & uint(mask);
    }
  }
#endif
#if DIAG
  // Diagnostic build (STREED_METAL_DIAG=1): the sums without the offers. They feed a store that practically never
  // happens (count is a scratch buffer in these runs), so the compiler cannot drop them.
  ulong keep = total_hi + total_lo + total_flip;
  #pragma unroll
  for (uint k = 0; k < GROUP; ++k) {
    keep += hs[k] + ls[k] + fs[k];
  }
  if (keep == 0x9E3779B97F4A7C15ul) {
    atomic_store_explicit(count, 0u, memory_order_relaxed);
  }
#else
#if PAIR
  // the larger child's total: the node's minus the smaller child's
  const ulong total_at = ulong(total_row) * na + a;
  const ulong big_total_hi = parent_hi[total_at] - total_hi;
  const ulong big_total_lo = parent_lo[total_at] - total_lo;
  const uint big_total_flip = parent_flip[total_at] - total_flip;
#endif
  #pragma unroll
  for (uint k = 0; k < GROUP; ++k) {
    if (GROUP * g + k >= nk) break;
    const uint with_feature = 2 * (GROUP * g + k) + 1;  // child 2k: without feature k, 2k + 1: with it
    if (needed[with_feature] != 0) {
      offer(hs[k], ls[k], fs[k], with_feature, a, L, na, bucket_off, bucket_hi, count, out);
    }
    if (needed[with_feature - 1] != 0) {
      offer(total_hi - hs[k], total_lo - ls[k], total_flip - fs[k], with_feature - 1, a, L, na, bucket_off, bucket_hi,
            count, out);
    }
#if PAIR
    const uint big_with = 2 * nk + with_feature;
    if (needed[big_with] != 0 || needed[big_with - 1] != 0) {
      const ulong row = ulong(parent_row[GROUP * g + k]) * na + a;
      const ulong big_hi = parent_hi[row] - hs[k];
      const ulong big_lo = parent_lo[row] - ls[k];
      const uint big_flip = parent_flip[row] - fs[k];
      if (needed[big_with] != 0) {
        offer(big_hi, big_lo, big_flip, big_with, a, L, na, bucket_off, bucket_hi, count, out);
      }
      if (needed[big_with - 1] != 0) {
        offer(big_total_hi - big_hi, big_total_lo - big_lo, big_total_flip - big_flip, big_with - 1, a, L, na,
              bucket_off, bucket_hi, count, out);
      }
    }
#endif
  }
#endif
}
)MSL";

  // The depth-1 output buffers hold this many bytes (2 children per feature, 20 bytes per child and action), which
  // sets the features per call; at most kMaxSplitFeatures
  constexpr size_t kSplitOutputBytes = size_t(256) << 20;
  constexpr uint32_t kMaxSplitFeatures = 512;

  // A depth-1 kernel variant: RUNS (pattern runs), FAST_ROWS (4 rows at a time, a branch per feature at a run's end),
  // ROW_OFFSETS (the run order holds id * num_actions, 32 bits), FAST_OFFER (fronts: the truncated pre-check)
  struct KernelFlags {
    bool runs = false;
    bool fast_rows = false;
    bool row_offsets = false;
    bool fast_offer = false;
    bool operator==(const KernelFlags& o) const {
      return runs == o.runs && fast_rows == o.fast_rows && row_offsets == o.row_offsets && fast_offer == o.fast_offer;
    }
  };

  struct MetalState {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> leaf_sums;
    id<MTLComputePipelineState> split_sums;
    id<MTLComputePipelineState> split_fronts;
    id<MTLBuffer> packed;
    id<MTLBuffer> fixed;
    id<MTLBuffer> ids;
    id<MTLBuffer> out_hi;
    id<MTLBuffer> out_lo;
    id<MTLBuffer> out_flip;
    id<MTLBuffer> bits;
    id<MTLBuffer> split_hi;
    id<MTLBuffer> split_lo;
    id<MTLBuffer> split_flip;
    id<MTLBuffer> needed;      // GPU fronts: per child of a call, wanted or not
    id<MTLBuffer> bucket_off;  // per child of a call, its first flip bucket (prefix sums of child size + 1)
    id<MTLBuffer> bucket_hi;   // per flip bucket, the smallest upper 32 bits of a cost seen
    id<MTLBuffer> count;       // per child of a call, its number of candidates
    id<MTLBuffer> candidates;  // per child of a call, num_actions slots
    id<MTLBuffer> run_order;   // pattern runs (RecourseMetalRuns): order, runs, run_off
    id<MTLBuffer> run_list;
    id<MTLBuffer> run_off;
    // sibling subtraction: split_sums_exact built with PARENT 1, split_fronts_exact with PAIR 1 (same flags as the
    // depth-1 kernel in use); the depth-2 node's sums (rows of num_actions) and a pair call's parent rows
    id<MTLComputePipelineState> parent_sums;
    id<MTLComputePipelineState> pair_fronts;
    // 16 selected features per thread (GROUP 16) for the calls the host gives 16-bit pattern runs: fronts, parent, pair
    // (with the leaf results on the GPU and pattern runs only); nil when not built
    id<MTLComputePipelineState> split_fronts16;
    id<MTLComputePipelineState> parent_sums16;
    id<MTLComputePipelineState> pair_fronts16;
    id<MTLBuffer> parent_hi;
    id<MTLBuffer> parent_lo;
    id<MTLBuffer> parent_flip;
    id<MTLBuffer> parent_row;
    uint32_t parent_rows = 0;  // rows in the node's sums (0: none on the GPU)
    uint32_t pair_features = 0;
    uint32_t num_actions = 0;
    uint32_t num_instances = 0;
    uint32_t split_features = 0;
    uint32_t front_features = 0;
    bool wide = true;  // the kernels' WIDE: hi parts summed (some are not zero, or STREED_METAL_NARROW=0)
    bool runs = false;  // the depth-1 kernel in use was built with RUNS 1 (takes pattern runs)
    KernelFlags flags;  // the depth-1 kernel in use (flags.runs == runs)
    // STREED_METAL_DIAG=N: the fronts and pair kernels without the offers (DIAG 1) and also without the packed reads
    // (DIAG 2), run after every N-th fronts / pair call on the same data and timed apart; their sums go nowhere
    id<MTLComputePipelineState> diag_fronts[2];
    id<MTLComputePipelineState> diag_pair[2];
    id<MTLComputePipelineState> diag_fronts16[2];
    id<MTLComputePipelineState> diag_pair16[2];
    id<MTLBuffer> diag_count;  // scratch for the store the diagnostic kernels practically never make
    RecourseMetalKernelTimes times{};  // per kind of depth-1 call (recourse_metal_kernel_times)
    double split_kernel_seconds = 0.0;  // depth-1 calls: the GPU's own start-to-end time of the command buffers
    double split_setup_seconds = 0.0;   // depth-1 calls: host work before the commit (copies, clears, encoding)
  };
  MetalState g;

  // source compiled with WIDE (g.wide), the flags, DIAG (0: the real kernel; DIAG_MASK: cost indices below the
  // table size for DIAG 2), PARENT and PAIR (sibling subtraction) defined
  id<MTLComputePipelineState> MakePipeline(const char* source, NSString* name, const KernelFlags& flags,
                                           NSString** reason, int diag = 0, uint32_t diag_mask = 0, int parent = 0,
                                           int pair = 0, int group = 8) {
    NSError* error = nil;
    NSString* text = [NSString stringWithFormat:@"#define WIDE %d\n#define RUNS %d\n#define FAST_ROWS %d\n"
                                                 "#define ROW_OFFSETS %d\n#define FAST_OFFER %d\n#define DIAG %d\n"
                                                 "#define DIAG_MASK %uu\n#define PARENT %d\n#define PAIR %d\n"
                                                 "#define GROUP %d\n%s",
                      g.wide ? 1 : 0, flags.runs ? 1 : 0, flags.fast_rows ? 1 : 0, flags.row_offsets ? 1 : 0,
                      flags.fast_offer ? 1 : 0, diag, diag_mask, parent, pair, group, source];
    id<MTLLibrary> library = [g.device newLibraryWithSource:text options:[MTLCompileOptions new] error:&error];
    if (library == nil) {
      // one line, every compiler error kept (the console line is often filtered by line)
      NSString* text = [error.localizedDescription stringByReplacingOccurrencesOfString:@"\n" withString:@" | "];
      *reason = [NSString stringWithFormat:@"%@ compile failed: %@", name, text];
      return nil;
    }
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (function == nil) {
      *reason = [NSString stringWithFormat:@"kernel %@ not found", name];
      return nil;
    }
    id<MTLComputePipelineState> pipeline = [g.device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil) {
      *reason = [NSString stringWithFormat:@"%@ pipeline failed: %@", name, error.localizedDescription];
    }
    return pipeline;
  }

  // b holds at least bytes (grown when not); false when it cannot be allocated
  bool Ensure(id<MTLBuffer> __strong& b, size_t bytes) {
    bytes = std::max<size_t>(bytes, 1);
    if (b == nil || b.length < bytes) {
      b = [g.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    return b != nil;
  }

  // Copies the call's pattern runs to the GPU (groups of 8 features, n instances); false when a buffer is missing
  bool UploadRuns(const RecourseMetalRuns* runs, uint32_t groups, uint32_t n) {
    if (runs == nullptr) return false;
    const size_t order_bytes = static_cast<size_t>(groups) * n * sizeof(uint32_t);
    const size_t run_bytes = static_cast<size_t>(runs->run_off[groups]) * sizeof(uint32_t);
    const size_t off_bytes = (static_cast<size_t>(groups) + 1) * sizeof(uint32_t);
    if (!Ensure(g.run_order, order_bytes) || !Ensure(g.run_list, run_bytes) || !Ensure(g.run_off, off_bytes)) {
      return false;
    }
    std::memcpy(g.run_order.contents, runs->order, order_bytes);
    std::memcpy(g.run_list.contents, runs->runs, run_bytes);
    std::memcpy(g.run_off.contents, runs->run_off, off_bytes);
    return true;
  }

  // Runs one command buffer and waits for it; false (and the reason in stderr) when the GPU reports an error.
  // kernel_seconds (optional) gets the GPU's own start-to-end time of the command buffer added.
  bool Run(id<MTLCommandBuffer> command, const char* what, double* kernel_seconds = nullptr) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      NSString* reason = command.error != nil ? command.error.localizedDescription : @"unknown error";
      std::fprintf(stderr, " Metal: %s command failed: %s\n", what, reason.UTF8String);
      return false;
    }
    if (kernel_seconds != nullptr && command.GPUEndTime > command.GPUStartTime) {
      *kernel_seconds += command.GPUEndTime - command.GPUStartTime;
    }
    return true;
  }

  // The group width of a depth-1 call: 16 when the host gave 16-bit pattern runs, else 8
  uint32_t GroupOf(const RecourseMetalRuns* runs) {
    return runs != nullptr && runs->group == 16 ? 16 : 8;
  }

  // A depth-1 call: one thread per action and group of `group` features. With one row order for all groups of a call
  // (runs->common) a threadgroup holds the groups of 32 actions (one SIMD group each), which read the same packed
  // entries in the same order at about the same time, so the GPU's cache serves all but the first read of an entry;
  // else threadgroups of up to 256 actions of one group. The shape changes nothing in the results.
  void DispatchSplit(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, uint32_t nk,
                     const RecourseMetalRuns* runs) {
    const uint32_t group = GroupOf(runs);
    const NSUInteger groups = (nk + group - 1) / group;
    if (runs != nullptr && runs->common != 0) {
      const NSUInteger width = std::min<NSUInteger>(pipeline.threadExecutionWidth, pipeline.maxTotalThreadsPerThreadgroup);
      const NSUInteger height = std::max<NSUInteger>(1, std::min<NSUInteger>(groups,
                                                                             pipeline.maxTotalThreadsPerThreadgroup / width));
      [encoder dispatchThreads:MTLSizeMake(g.num_actions, groups, 1) threadsPerThreadgroup:MTLSizeMake(width, height, 1)];
      return;
    }
    const NSUInteger width = std::min<NSUInteger>(pipeline.maxTotalThreadsPerThreadgroup, 256);
    [encoder dispatchThreads:MTLSizeMake(g.num_actions, groups, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
  }
}

extern "C" void recourse_metal_free() {
  g.split_kernel_seconds = 0.0;
  g.split_setup_seconds = 0.0;
  g.parent_sums = nil;
  g.pair_fronts = nil;
  g.split_fronts16 = nil;
  g.parent_sums16 = nil;
  g.pair_fronts16 = nil;
  g.diag_fronts16[0] = g.diag_fronts16[1] = g.diag_pair16[0] = g.diag_pair16[1] = nil;
  g.parent_hi = nil;
  g.parent_lo = nil;
  g.parent_flip = nil;
  g.parent_row = nil;
  g.parent_rows = 0;
  g.pair_features = 0;
  g.run_off = nil;
  g.run_list = nil;
  g.run_order = nil;
  g.runs = false;
  g.flags = KernelFlags{};
  g.diag_fronts[0] = g.diag_fronts[1] = nil;
  g.diag_pair[0] = g.diag_pair[1] = nil;
  g.diag_count = nil;
  g.times = RecourseMetalKernelTimes{};
  g.candidates = nil;
  g.count = nil;
  g.bucket_hi = nil;
  g.bucket_off = nil;
  g.needed = nil;
  g.split_fronts = nil;
  g.front_features = 0;
  g.split_flip = nil;
  g.split_lo = nil;
  g.split_hi = nil;
  g.bits = nil;
  g.out_flip = nil;
  g.out_lo = nil;
  g.out_hi = nil;
  g.ids = nil;
  g.fixed = nil;
  g.packed = nil;
  g.split_sums = nil;
  g.leaf_sums = nil;
  g.queue = nil;
  g.device = nil;
  g.num_actions = 0;
  g.num_instances = 0;
  g.split_features = 0;
}

extern "C" bool recourse_metal_init(const uint16_t* packed, uint32_t num_actions, uint32_t num_instances,
                                    const uint64_t* fixed, uint32_t table_size, bool gpu_fronts, bool pattern_runs,
                                    bool fast_rows, bool fast_offer, char* message, size_t message_size) {
  @autoreleasepool {
    recourse_metal_free();
    auto fail = [&](NSString* reason) {
      std::snprintf(message, message_size, "%s", reason.UTF8String);
      recourse_metal_free();
      return false;
    };
    g.device = MTLCreateSystemDefaultDevice();
    if (g.device == nil) return fail(@"no Metal device");
    g.queue = [g.device newCommandQueue];
    if (g.queue == nil) return fail(@"no Metal command queue");
    // one 64-bit word per sum when every hi part is zero (STREED_METAL_NARROW=0: always two)
    g.wide = false;
    for (uint32_t k = 0; k < table_size; ++k) {
      if (fixed[2 * k] != 0) g.wide = true;
    }
    if (const char* narrow = std::getenv("STREED_METAL_NARROW"); narrow != nullptr && std::strcmp(narrow, "0") == 0) {
      g.wide = true;
    }
    NSString* reason = nil;
    g.leaf_sums = MakePipeline(kLeafSumsSource, @"leaf_sums_exact", KernelFlags{}, &reason);
    if (g.leaf_sums == nil) return fail(reason);

    const size_t bytes = static_cast<size_t>(num_instances) * num_actions * sizeof(uint16_t);
    const auto page = static_cast<size_t>(getpagesize());
    const size_t mapped = (bytes + page - 1) / page * page;
    if (mapped > g.device.maxBufferLength) {
      return fail([NSString stringWithFormat:@"the packed cache (%.1f MB) exceeds the GPU's largest buffer (%.1f MB)",
                   bytes / 1048576.0, g.device.maxBufferLength / 1048576.0]);
    }
    bool copied = false;
    if (reinterpret_cast<uintptr_t>(packed) % page == 0) {
      // The cache stays where it is (shared memory; the caller keeps it alive, so no deallocator). The pages up to the
      // rounded length are mapped because the last byte's page is; the GPU only reads the cache's own entries.
      g.packed = [g.device newBufferWithBytesNoCopy:const_cast<uint16_t*>(packed) length:mapped
                                            options:MTLResourceStorageModeShared deallocator:nil];
    }
    if (g.packed == nil) {
      g.packed = [g.device newBufferWithBytes:packed length:bytes options:MTLResourceStorageModeShared];
      copied = true;
    }
    g.fixed = [g.device newBufferWithBytes:fixed length:static_cast<size_t>(table_size) * 2 * sizeof(uint64_t)
                                   options:MTLResourceStorageModeShared];
    g.ids = [g.device newBufferWithLength:std::max<size_t>(1, num_instances) * sizeof(uint32_t)
                                  options:MTLResourceStorageModeShared];
    g.out_hi = [g.device newBufferWithLength:static_cast<size_t>(num_actions) * sizeof(uint64_t)
                                     options:MTLResourceStorageModeShared];
    g.out_lo = [g.device newBufferWithLength:static_cast<size_t>(num_actions) * sizeof(uint64_t)
                                     options:MTLResourceStorageModeShared];
    g.out_flip = [g.device newBufferWithLength:static_cast<size_t>(num_actions) * sizeof(uint32_t)
                                       options:MTLResourceStorageModeShared];
    if (g.packed == nil || g.fixed == nil || g.ids == nil || g.out_hi == nil || g.out_lo == nil || g.out_flip == nil) {
      return fail(@"GPU buffer allocation failed");
    }
    g.num_actions = num_actions;
    g.num_instances = num_instances;

    // Depth-1 batches: optional, the single-leaf sums work without them. With gpu_fronts the candidates of each
    // child's front (16 bytes per child and action at most), else (or when that kernel is unavailable) all the sums
    NSString* split_note = @"";
    if (pattern_runs && num_instances >= (1u << 24)) {
      pattern_runs = false;
      split_note = @"; pattern runs unavailable (too many instances)";
    }
    // The depth-1 kernel asked for; when it cannot be built, the same without the fast rows and offers, then without
    // the pattern runs too (each failure noted). Row offsets need the runs and fit 32 bits up to 2^32 cache entries.
    KernelFlags wanted;
    wanted.runs = pattern_runs;
    wanted.fast_rows = fast_rows && pattern_runs;
    wanted.row_offsets = wanted.fast_rows && static_cast<uint64_t>(num_instances) * num_actions <= 0xFFFFFFFFull;
    wanted.fast_offer = fast_offer;
    auto make_split = [&](const char* source, NSString* name) -> id<MTLComputePipelineState> {
      KernelFlags plain_runs;
      plain_runs.runs = pattern_runs;
      const KernelFlags variants[] = {wanted, plain_runs, KernelFlags{}};
      for (size_t k = 0; k < 3; ++k) {
        bool tried = false;
        for (size_t j = 0; j < k; ++j) tried = tried || variants[j] == variants[k];
        if (tried) continue;
        NSString* why = nil;
        id<MTLComputePipelineState> pipeline = MakePipeline(source, name, variants[k], &why);
        if (pipeline != nil) {
          g.flags = variants[k];
          g.runs = variants[k].runs;
          return pipeline;
        }
        split_note = [split_note stringByAppendingFormat:@"; %@ (runs %d, fast rows %d, row offsets %d, fast offers %d) "
                      "unavailable (%@)", name, variants[k].runs ? 1 : 0, variants[k].fast_rows ? 1 : 0,
                      variants[k].row_offsets ? 1 : 0, variants[k].fast_offer ? 1 : 0, why];
        reason = why;
      }
      g.flags = KernelFlags{};
      g.runs = false;
      return nil;
    };
    if (gpu_fronts) {
      g.split_fronts = make_split(kSplitFrontsSource, @"split_fronts_exact");
      if (g.split_fronts == nil) {
        split_note = [split_note stringByAppendingFormat:@"; GPU fronts unavailable (%@)", reason];
      } else if (num_instances >= (1u << 31)) {
        g.split_fronts = nil;
        split_note = [split_note stringByAppendingString:@"; GPU fronts unavailable (too many instances)"];
      } else {
        // a multiple of 16: the calls of a node start at multiples of 16, as 16-wide calls need
        const size_t per_feature = 2 * static_cast<size_t>(num_actions) * sizeof(RecourseMetalCandidate);
        const auto features = static_cast<uint32_t>(
          std::max<size_t>(16, std::min<size_t>(kMaxSplitFeatures, kSplitOutputBytes / per_feature) / 16 * 16));
        g.candidates = [g.device newBufferWithLength:2 * static_cast<size_t>(features) * num_actions *
                                                     sizeof(RecourseMetalCandidate)
                                             options:MTLResourceStorageModeShared];
        g.count = [g.device newBufferWithLength:2 * static_cast<size_t>(features) * sizeof(uint32_t)
                                        options:MTLResourceStorageModeShared];
        if (g.candidates == nil || g.count == nil) {
          g.candidates = g.count = nil;
          g.split_fronts = nil;
          split_note = [split_note stringByAppendingString:@"; GPU front buffers could not be allocated"];
        } else {
          g.front_features = features;
        }
      }
    }
    g.split_sums = g.front_features > 0 ? nil : make_split(kSplitSumsSource, @"split_sums_exact");
    if (g.front_features > 0) {
      // the leaf results on the GPU: no split sums buffers
    } else if (g.split_sums == nil) {
      split_note = [split_note stringByAppendingFormat:@"; depth-1 kernel unavailable (%@)", reason];
    } else {
      const size_t per_feature = 2 * static_cast<size_t>(num_actions) * (2 * sizeof(uint64_t) + sizeof(uint32_t));
      const auto features = static_cast<uint32_t>(
        std::max<size_t>(8, std::min<size_t>(kMaxSplitFeatures, kSplitOutputBytes / per_feature) / 8 * 8));
      const size_t entries = 2 * static_cast<size_t>(features) * num_actions;
      g.split_hi = [g.device newBufferWithLength:entries * sizeof(uint64_t) options:MTLResourceStorageModeShared];
      g.split_lo = [g.device newBufferWithLength:entries * sizeof(uint64_t) options:MTLResourceStorageModeShared];
      g.split_flip = [g.device newBufferWithLength:entries * sizeof(uint32_t) options:MTLResourceStorageModeShared];
      if (g.split_hi == nil || g.split_lo == nil || g.split_flip == nil) {
        g.split_hi = g.split_lo = g.split_flip = nil;
        split_note = [split_note stringByAppendingString:@"; depth-1 buffers could not be allocated"];
      } else {
        g.split_features = features;
      }
    }
    // Sibling subtraction (with the leaf results on the GPU): the parent and pair kernels with the depth-1 fronts
    // kernel's flags; without them the look-ahead's splits run as direct batches
    if (g.front_features > 0) {
      NSString* why = nil;
      g.parent_sums = MakePipeline(kSplitSumsSource, @"split_sums_exact", g.flags, &why, 0, 0, 1, 0);
      g.pair_fronts = g.parent_sums == nil ? nil
                      : MakePipeline(kSplitFrontsSource, @"split_fronts_exact", g.flags, &why, 0, 0, 0, 1);
      if (g.parent_sums == nil || g.pair_fronts == nil) {
        g.parent_sums = g.pair_fronts = nil;
        split_note = [split_note stringByAppendingFormat:@"; sibling subtraction unavailable (%@)", why];
      } else {
        // a pair call has 4 children per selected feature (the smaller and the larger child's two each)
        g.pair_features = std::max<uint32_t>(16, g.front_features / 2 / 16 * 16);
      }
    }
    // 16 features per thread (STREED_METAL_GROUP16, on unless 0): the depth-1 fronts, parent and pair kernels again
    // with GROUP 16, for the calls the host gives 16-bit pattern runs (large ones: their rows are read half as often)
    const char* group16_env = std::getenv("STREED_METAL_GROUP16");
    if (g.front_features > 0 && g.flags.runs && (group16_env == nullptr || std::strcmp(group16_env, "0") != 0)) {
      NSString* why = nil;
      g.split_fronts16 = MakePipeline(kSplitFrontsSource, @"split_fronts_exact", g.flags, &why, 0, 0, 0, 0, 16);
      if (g.split_fronts16 != nil && g.parent_sums != nil) {
        g.parent_sums16 = MakePipeline(kSplitSumsSource, @"split_sums_exact", g.flags, &why, 0, 0, 1, 0, 16);
        g.pair_fronts16 = g.parent_sums16 == nil ? nil
                          : MakePipeline(kSplitFrontsSource, @"split_fronts_exact", g.flags, &why, 0, 0, 0, 1, 16);
      }
      if (g.split_fronts16 == nil || (g.parent_sums != nil && (g.parent_sums16 == nil || g.pair_fronts16 == nil))) {
        g.split_fronts16 = g.parent_sums16 = g.pair_fronts16 = nil;
        split_note = [split_note stringByAppendingFormat:@"; 16 features per thread unavailable (%@)", why];
      } else {
        split_note = [split_note stringByAppendingString:@"; 16 features per thread for large calls"];
      }
    }
    if (g.front_features > 0 || g.split_features > 0) {
      if (g.flags.fast_rows) {
        split_note = [split_note stringByAppendingFormat:@"; depth-1 rows 4 at a time%s, a branch per feature",
                      g.flags.row_offsets ? " with 32-bit row offsets" : ""];
      } else if (!fast_rows) {
        split_note = [split_note stringByAppendingString:@"; depth-1 rows one at a time (STREED_METAL_FAST_ROWS=0)"];
      }
      if (g.front_features > 0 && g.flags.fast_offer) {
        split_note = [split_note stringByAppendingString:@"; offers pre-checked on the truncated sum"];
      } else if (g.front_features > 0 && !fast_offer) {
        split_note = [split_note stringByAppendingString:@"; offers always rounded (STREED_METAL_FAST_OFFER=0)"];
      }
    }
    const char* diag = std::getenv("STREED_METAL_DIAG");
    if (const int every = diag != nullptr ? std::atoi(diag) : 0; every > 0 && g.front_features > 0) {
      uint32_t mask = 1;  // a power of two at most the table size, minus 1: DIAG 2's made-up cost indices stay in it
      while (2 * mask <= table_size) mask *= 2;
      NSString* why = nil;
      bool built = true;
      for (int d = 0; d < 2; ++d) {
        g.diag_fronts[d] = MakePipeline(kSplitFrontsSource, @"split_fronts_exact", g.flags, &why, d + 1, mask - 1);
        built = built && g.diag_fronts[d] != nil;
        if (g.pair_fronts != nil) {
          g.diag_pair[d] = MakePipeline(kSplitFrontsSource, @"split_fronts_exact", g.flags, &why, d + 1, mask - 1, 0, 1);
          built = built && g.diag_pair[d] != nil;
        }
        if (g.split_fronts16 != nil) {
          g.diag_fronts16[d] = MakePipeline(kSplitFrontsSource, @"split_fronts_exact", g.flags, &why, d + 1, mask - 1,
                                            0, 0, 16);
          built = built && g.diag_fronts16[d] != nil;
        }
        if (g.pair_fronts16 != nil) {
          g.diag_pair16[d] = MakePipeline(kSplitFrontsSource, @"split_fronts_exact", g.flags, &why, d + 1, mask - 1,
                                          0, 1, 16);
          built = built && g.diag_pair16[d] != nil;
        }
      }
      g.diag_count = [g.device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
      if (!built || g.diag_count == nil) {
        g.diag_fronts[0] = g.diag_fronts[1] = g.diag_pair[0] = g.diag_pair[1] = nil;
        g.diag_fronts16[0] = g.diag_fronts16[1] = g.diag_pair16[0] = g.diag_pair16[1] = nil;
        split_note = [split_note stringByAppendingFormat:@"; diagnostic kernels unavailable (%@)", why];
      } else {
        g.times.diag_every = static_cast<uint32_t>(every);
        split_note = [split_note stringByAppendingFormat:@"; diagnostic kernels on every %d-th fronts and pair call "
                                                          "(STREED_METAL_DIAG=%d)", every, every];
      }
    }
    std::snprintf(message, message_size, "%s, packed cache %s (%.1f MB), sums in %s%s", g.device.name.UTF8String,
                  copied ? "copied to a GPU buffer (not page aligned)" : "mapped in place", bytes / 1048576.0,
                  g.wide ? "two 64-bit words" : "one 64-bit word", split_note.UTF8String);
    return true;
  }
}

extern "C" bool recourse_metal_leaf_sums(const uint32_t* ids, uint32_t n, const uint64_t** out_hi,
                                         const uint64_t** out_lo, const uint32_t** out_flip) {
  @autoreleasepool {
    if (g.leaf_sums == nil || n > g.num_instances) return false;
    std::memcpy(g.ids.contents, ids, static_cast<size_t>(n) * sizeof(uint32_t));
    id<MTLCommandBuffer> command = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:g.leaf_sums];
    [encoder setBuffer:g.packed offset:0 atIndex:0];
    [encoder setBuffer:g.fixed offset:0 atIndex:1];
    [encoder setBuffer:g.ids offset:0 atIndex:2];
    [encoder setBuffer:g.out_hi offset:0 atIndex:3];
    [encoder setBuffer:g.out_lo offset:0 atIndex:4];
    [encoder setBuffer:g.out_flip offset:0 atIndex:5];
    [encoder setBytes:&n length:sizeof(n) atIndex:6];
    [encoder setBytes:&g.num_actions length:sizeof(g.num_actions) atIndex:7];
    const NSUInteger width = std::min<NSUInteger>(g.leaf_sums.maxTotalThreadsPerThreadgroup, 256);
    [encoder dispatchThreads:MTLSizeMake(g.num_actions, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    if (!Run(command, "leaf sums")) return false;
    *out_hi = static_cast<const uint64_t*>(g.out_hi.contents);
    *out_lo = static_cast<const uint64_t*>(g.out_lo.contents);
    *out_flip = static_cast<const uint32_t*>(g.out_flip.contents);
    return true;
  }
}

extern "C" uint32_t recourse_metal_split_features() {
  return g.split_features;
}

extern "C" void recourse_metal_split_times(double* kernel_seconds, double* setup_seconds) {
  *kernel_seconds = g.split_kernel_seconds;
  *setup_seconds = g.split_setup_seconds;
}

extern "C" void recourse_metal_kernel_times(RecourseMetalKernelTimes* out) {
  *out = g.times;
}

namespace {
  // A depth-1 call of kind k done (its kernel time t): the totals, and with the diagnostic on, every diag_every-th
  // call of kind k = 1 (fronts) or 3 (pair) runs again through the stripped kernels from rerun(d, seconds)
  template <class Rerun>
  void CountCall(int k, double t, Rerun rerun) {
    ++g.times.calls[k];
    g.times.seconds[k] += t;
    g.split_kernel_seconds += t;
    const int j = k == 1 ? 0 : k == 3 ? 1 : -1;
    if (j < 0 || g.times.diag_every == 0 || (g.times.calls[k] - 1) % g.times.diag_every != 0) return;
    double no_offers = 0.0, no_reads = 0.0;
    if (!rerun(0, &no_offers) || !rerun(1, &no_reads)) {
      g.times.diag_every = 0;  // a diagnostic run failed: off for the rest (the real results are not affected)
      return;
    }
    ++g.times.diag_calls[j];
    g.times.diag_seconds[j] += t;
    g.times.no_offers[j] += no_offers;
    g.times.no_reads[j] += no_reads;
  }
}

extern "C" bool recourse_metal_row_offsets() {
  return g.flags.row_offsets && (g.front_features > 0 || g.split_features > 0);
}

extern "C" bool recourse_metal_pattern_runs() {
  return g.runs && (g.front_features > 0 || g.split_features > 0);
}

extern "C" bool recourse_metal_split_sums(const uint32_t* ids, uint32_t n, const uint32_t* bits, uint32_t words,
                                          uint32_t k0, uint32_t nk, const RecourseMetalRuns* runs,
                                          const uint64_t** out_hi, const uint64_t** out_lo, const uint32_t** out_flip) {
  @autoreleasepool {
    const auto start = std::chrono::steady_clock::now();
    // 8 features per thread only (no 16-wide sums kernel)
    if (g.split_features == 0 || n > g.num_instances || nk == 0 || nk > g.split_features || k0 % 8 != 0 ||
        GroupOf(runs) != 8) {
      return false;
    }
    if (g.runs && !UploadRuns(runs, (nk + 7) / 8, n)) return false;
    std::memcpy(g.ids.contents, ids, static_cast<size_t>(n) * sizeof(uint32_t));
    const size_t bits_bytes = static_cast<size_t>(n) * words * sizeof(uint32_t);
    if (g.bits == nil || g.bits.length < std::max<size_t>(bits_bytes, 1)) {
      g.bits = [g.device newBufferWithLength:std::max<size_t>(bits_bytes, 1) options:MTLResourceStorageModeShared];
      if (g.bits == nil) return false;
    }
    std::memcpy(g.bits.contents, bits, bits_bytes);
    id<MTLCommandBuffer> command = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:g.split_sums];
    [encoder setBuffer:g.packed offset:0 atIndex:0];
    [encoder setBuffer:g.fixed offset:0 atIndex:1];
    [encoder setBuffer:g.ids offset:0 atIndex:2];
    [encoder setBuffer:g.bits offset:0 atIndex:3];
    [encoder setBuffer:g.split_hi offset:0 atIndex:4];
    [encoder setBuffer:g.split_lo offset:0 atIndex:5];
    [encoder setBuffer:g.split_flip offset:0 atIndex:6];
    [encoder setBytes:&n length:sizeof(n) atIndex:7];
    [encoder setBytes:&g.num_actions length:sizeof(g.num_actions) atIndex:8];
    [encoder setBytes:&words length:sizeof(words) atIndex:9];
    [encoder setBytes:&k0 length:sizeof(k0) atIndex:10];
    [encoder setBytes:&nk length:sizeof(nk) atIndex:11];
    if (g.runs) {
      [encoder setBuffer:g.run_order offset:0 atIndex:12];
      [encoder setBuffer:g.run_list offset:0 atIndex:13];
      [encoder setBuffer:g.run_off offset:0 atIndex:14];
    }
    DispatchSplit(encoder, g.split_sums, nk, g.runs ? runs : nullptr);
    [encoder endEncoding];
    g.split_setup_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    double t = 0.0;
    if (!Run(command, "depth-1 sums", &t)) return false;
    CountCall(0, t, [](int, double*) { return true; });
    *out_hi = static_cast<const uint64_t*>(g.split_hi.contents);
    *out_lo = static_cast<const uint64_t*>(g.split_lo.contents);
    *out_flip = static_cast<const uint32_t*>(g.split_flip.contents);
    return true;
  }
}

extern "C" uint32_t recourse_metal_front_features() {
  return g.front_features;
}

extern "C" bool recourse_metal_split_fronts(const uint32_t* ids, uint32_t n, const uint32_t* bits, uint32_t words,
                                            uint32_t k0, uint32_t nk, const RecourseMetalRuns* runs, uint32_t L,
                                            const uint8_t* needed, const uint32_t* bucket_off,
                                            const RecourseMetalCandidate** out, const uint32_t** count) {
  @autoreleasepool {
    const auto start = std::chrono::steady_clock::now();
    const uint32_t group = GroupOf(runs);
    id<MTLComputePipelineState> pipeline = group == 16 ? g.split_fronts16 : g.split_fronts;
    if (g.front_features == 0 || n > g.num_instances || nk == 0 || nk > g.front_features || k0 % group != 0 || L == 0 ||
        L > 63 || pipeline == nil || (group == 16 && (!g.runs || n >= (1u << 16)))) {
      return false;
    }
    const uint32_t children = 2 * nk;
    const size_t bits_bytes = static_cast<size_t>(n) * words * sizeof(uint32_t);
    const size_t buckets = bucket_off[children];
    if (!Ensure(g.bits, bits_bytes) || !Ensure(g.needed, children) ||
        !Ensure(g.bucket_off, (static_cast<size_t>(children) + 1) * sizeof(uint32_t)) ||
        !Ensure(g.bucket_hi, buckets * sizeof(uint32_t)) || (g.runs && !UploadRuns(runs, (nk + group - 1) / group, n))) {
      return false;
    }
    std::memcpy(g.ids.contents, ids, static_cast<size_t>(n) * sizeof(uint32_t));
    std::memcpy(g.bits.contents, bits, bits_bytes);
    std::memcpy(g.needed.contents, needed, children);
    std::memcpy(g.bucket_off.contents, bucket_off, (static_cast<size_t>(children) + 1) * sizeof(uint32_t));
    std::memset(g.bucket_hi.contents, 0xFF, buckets * sizeof(uint32_t));
    std::memset(g.count.contents, 0, static_cast<size_t>(children) * sizeof(uint32_t));
    // one command buffer with the kernel; the diagnostic ones get a scratch count buffer
    auto encode = [&](id<MTLComputePipelineState> kernel, id<MTLBuffer> count_buffer) -> id<MTLCommandBuffer> {
      id<MTLCommandBuffer> command = [g.queue commandBuffer];
      id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
      [encoder setComputePipelineState:kernel];
      [encoder setBuffer:g.packed offset:0 atIndex:0];
      [encoder setBuffer:g.fixed offset:0 atIndex:1];
      [encoder setBuffer:g.ids offset:0 atIndex:2];
      [encoder setBuffer:g.bits offset:0 atIndex:3];
      [encoder setBuffer:g.needed offset:0 atIndex:4];
      [encoder setBuffer:g.bucket_off offset:0 atIndex:5];
      [encoder setBuffer:g.bucket_hi offset:0 atIndex:6];
      [encoder setBuffer:count_buffer offset:0 atIndex:7];
      [encoder setBuffer:g.candidates offset:0 atIndex:8];
      [encoder setBytes:&n length:sizeof(n) atIndex:9];
      [encoder setBytes:&g.num_actions length:sizeof(g.num_actions) atIndex:10];
      [encoder setBytes:&words length:sizeof(words) atIndex:11];
      [encoder setBytes:&k0 length:sizeof(k0) atIndex:12];
      [encoder setBytes:&nk length:sizeof(nk) atIndex:13];
      [encoder setBytes:&L length:sizeof(L) atIndex:14];
      if (g.runs) {
        [encoder setBuffer:g.run_order offset:0 atIndex:15];
        [encoder setBuffer:g.run_list offset:0 atIndex:16];
        [encoder setBuffer:g.run_off offset:0 atIndex:17];
      }
      DispatchSplit(encoder, kernel, nk, g.runs ? runs : nullptr);
      [encoder endEncoding];
      return command;
    };
    id<MTLCommandBuffer> command = encode(pipeline, g.count);
    g.split_setup_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    double t = 0.0;
    if (!Run(command, "depth-1 fronts", &t)) return false;
    // STREED_METAL_DIAG=N: the stripped kernels on the same call, each timed apart; they write nothing the caller reads
    CountCall(1, t, [&](int d, double* seconds) {
      id<MTLComputePipelineState> diag = group == 16 ? g.diag_fronts16[d] : g.diag_fronts[d];
      return diag != nil && Run(encode(diag, g.diag_count), "diagnostic fronts", seconds);
    });
    *out = static_cast<const RecourseMetalCandidate*>(g.candidates.contents);
    *count = static_cast<const uint32_t*>(g.count.contents);
    return true;
  }
}

extern "C" bool recourse_metal_group16(bool pair) {
  return g.split_fronts16 != nil && (!pair || (g.parent_sums16 != nil && g.pair_fronts16 != nil));
}

extern "C" bool recourse_metal_subtract_ready() {
  return g.parent_sums != nil && g.pair_fronts != nil && g.pair_features > 0;
}

extern "C" uint32_t recourse_metal_pair_features() {
  return recourse_metal_subtract_ready() ? g.pair_features : 0;
}

extern "C" bool recourse_metal_parent_sums(const uint32_t* ids, uint32_t n, const uint32_t* bits, uint32_t words,
                                           uint32_t k0, uint32_t nk, const RecourseMetalRuns* runs, uint32_t total_row) {
  @autoreleasepool {
    const auto start = std::chrono::steady_clock::now();
    if (k0 == 0) g.parent_rows = 0;  // a new node: its sums are not on the GPU until this call completes
    const uint32_t group = GroupOf(runs);
    id<MTLComputePipelineState> pipeline = group == 16 ? g.parent_sums16 : g.parent_sums;
    if (!recourse_metal_subtract_ready() || n > g.num_instances || nk == 0 || k0 % group != 0 ||
        static_cast<uint64_t>(k0) + nk > total_row || pipeline == nil || (group == 16 && (!g.runs || n >= (1u << 16)))) {
      return false;
    }
    const size_t entries = (static_cast<size_t>(total_row) + 1) * g.num_actions;
    const size_t bits_bytes = static_cast<size_t>(n) * words * sizeof(uint32_t);
    if (!Ensure(g.parent_hi, entries * sizeof(uint64_t)) || !Ensure(g.parent_lo, entries * sizeof(uint64_t)) ||
        !Ensure(g.parent_flip, entries * sizeof(uint32_t)) || !Ensure(g.bits, bits_bytes) ||
        (g.runs && !UploadRuns(runs, (nk + group - 1) / group, n))) {
      return false;
    }
    std::memcpy(g.ids.contents, ids, static_cast<size_t>(n) * sizeof(uint32_t));
    std::memcpy(g.bits.contents, bits, bits_bytes);
    id<MTLCommandBuffer> command = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:g.packed offset:0 atIndex:0];
    [encoder setBuffer:g.fixed offset:0 atIndex:1];
    [encoder setBuffer:g.ids offset:0 atIndex:2];
    [encoder setBuffer:g.bits offset:0 atIndex:3];
    [encoder setBuffer:g.parent_hi offset:0 atIndex:4];
    [encoder setBuffer:g.parent_lo offset:0 atIndex:5];
    [encoder setBuffer:g.parent_flip offset:0 atIndex:6];
    [encoder setBytes:&n length:sizeof(n) atIndex:7];
    [encoder setBytes:&g.num_actions length:sizeof(g.num_actions) atIndex:8];
    [encoder setBytes:&words length:sizeof(words) atIndex:9];
    [encoder setBytes:&k0 length:sizeof(k0) atIndex:10];
    [encoder setBytes:&nk length:sizeof(nk) atIndex:11];
    if (g.runs) {
      [encoder setBuffer:g.run_order offset:0 atIndex:12];
      [encoder setBuffer:g.run_list offset:0 atIndex:13];
      [encoder setBuffer:g.run_off offset:0 atIndex:14];
    }
    [encoder setBytes:&total_row length:sizeof(total_row) atIndex:15];
    DispatchSplit(encoder, pipeline, nk, g.runs ? runs : nullptr);
    [encoder endEncoding];
    g.split_setup_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    double t = 0.0;
    if (!Run(command, "parent sums", &t)) return false;
    CountCall(2, t, [](int, double*) { return true; });
    if (k0 == 0) g.parent_rows = total_row + 1;
    return true;
  }
}

extern "C" bool recourse_metal_pair_fronts(const uint32_t* ids, uint32_t n, const uint32_t* bits, uint32_t words,
                                           uint32_t k0, uint32_t nk, const RecourseMetalRuns* runs, uint32_t L,
                                           const uint8_t* needed, const uint32_t* bucket_off,
                                           const uint32_t* parent_row, uint32_t total_row,
                                           const RecourseMetalCandidate** out, const uint32_t** count) {
  @autoreleasepool {
    const auto start = std::chrono::steady_clock::now();
    const uint32_t group = GroupOf(runs);
    id<MTLComputePipelineState> pipeline = group == 16 ? g.pair_fronts16 : g.pair_fronts;
    if (!recourse_metal_subtract_ready() || n > g.num_instances || nk == 0 || nk > g.pair_features || k0 % group != 0 ||
        L == 0 || L > 63 || total_row >= g.parent_rows || pipeline == nil || (group == 16 && (!g.runs || n >= (1u << 16)))) {
      return false;
    }
    for (uint32_t k = 0; k < nk; ++k) {
      if (parent_row[k] >= g.parent_rows) return false;  // the kernel reads only rows of the node's sums
    }
    const uint32_t children = 4 * nk;
    const size_t bits_bytes = static_cast<size_t>(n) * words * sizeof(uint32_t);
    const size_t buckets = bucket_off[children];
    if (!Ensure(g.bits, bits_bytes) || !Ensure(g.needed, children) ||
        !Ensure(g.bucket_off, (static_cast<size_t>(children) + 1) * sizeof(uint32_t)) ||
        !Ensure(g.bucket_hi, buckets * sizeof(uint32_t)) || !Ensure(g.count, children * sizeof(uint32_t)) ||
        !Ensure(g.candidates, static_cast<size_t>(children) * g.num_actions * sizeof(RecourseMetalCandidate)) ||
        !Ensure(g.parent_row, nk * sizeof(uint32_t)) || (g.runs && !UploadRuns(runs, (nk + group - 1) / group, n))) {
      return false;
    }
    std::memcpy(g.ids.contents, ids, static_cast<size_t>(n) * sizeof(uint32_t));
    std::memcpy(g.bits.contents, bits, bits_bytes);
    std::memcpy(g.needed.contents, needed, children);
    std::memcpy(g.bucket_off.contents, bucket_off, (static_cast<size_t>(children) + 1) * sizeof(uint32_t));
    std::memcpy(g.parent_row.contents, parent_row, nk * sizeof(uint32_t));
    std::memset(g.bucket_hi.contents, 0xFF, buckets * sizeof(uint32_t));
    std::memset(g.count.contents, 0, static_cast<size_t>(children) * sizeof(uint32_t));
    // one command buffer with the kernel; the diagnostic ones get a scratch count buffer
    auto encode = [&](id<MTLComputePipelineState> kernel, id<MTLBuffer> count_buffer) -> id<MTLCommandBuffer> {
      id<MTLCommandBuffer> command = [g.queue commandBuffer];
      id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
      [encoder setComputePipelineState:kernel];
      [encoder setBuffer:g.packed offset:0 atIndex:0];
      [encoder setBuffer:g.fixed offset:0 atIndex:1];
      [encoder setBuffer:g.ids offset:0 atIndex:2];
      [encoder setBuffer:g.bits offset:0 atIndex:3];
      [encoder setBuffer:g.needed offset:0 atIndex:4];
      [encoder setBuffer:g.bucket_off offset:0 atIndex:5];
      [encoder setBuffer:g.bucket_hi offset:0 atIndex:6];
      [encoder setBuffer:count_buffer offset:0 atIndex:7];
      [encoder setBuffer:g.candidates offset:0 atIndex:8];
      [encoder setBytes:&n length:sizeof(n) atIndex:9];
      [encoder setBytes:&g.num_actions length:sizeof(g.num_actions) atIndex:10];
      [encoder setBytes:&words length:sizeof(words) atIndex:11];
      [encoder setBytes:&k0 length:sizeof(k0) atIndex:12];
      [encoder setBytes:&nk length:sizeof(nk) atIndex:13];
      [encoder setBytes:&L length:sizeof(L) atIndex:14];
      if (g.runs) {
        [encoder setBuffer:g.run_order offset:0 atIndex:15];
        [encoder setBuffer:g.run_list offset:0 atIndex:16];
        [encoder setBuffer:g.run_off offset:0 atIndex:17];
      }
      [encoder setBuffer:g.parent_hi offset:0 atIndex:18];
      [encoder setBuffer:g.parent_lo offset:0 atIndex:19];
      [encoder setBuffer:g.parent_flip offset:0 atIndex:20];
      [encoder setBuffer:g.parent_row offset:0 atIndex:21];
      [encoder setBytes:&total_row length:sizeof(total_row) atIndex:22];
      DispatchSplit(encoder, kernel, nk, g.runs ? runs : nullptr);
      [encoder endEncoding];
      return command;
    };
    id<MTLCommandBuffer> command = encode(pipeline, g.count);
    g.split_setup_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    double t = 0.0;
    if (!Run(command, "pair fronts", &t)) return false;
    CountCall(3, t, [&](int d, double* seconds) {
      id<MTLComputePipelineState> diag = group == 16 ? g.diag_pair16[d] : g.diag_pair[d];
      return diag != nil && Run(encode(diag, g.diag_count), "diagnostic pair fronts", seconds);
    });
    *out = static_cast<const RecourseMetalCandidate*>(g.candidates.contents);
    *count = static_cast<const uint32_t*>(g.count.contents);
    return true;
  }
}
