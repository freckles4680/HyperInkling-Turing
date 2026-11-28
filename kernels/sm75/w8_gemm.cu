// HyperInkling, Turing (sm75): the INT8 W8A16 linears (ops/linear_w8.py) at decode and
// verify size (1-8 rows) on the fp16 tensor cores. Triton emits no tensor-core MMA for
// sm75, so `_w8_gemv_kernel` does every multiply-add on the FMA units: at 5-8 rows
// (a verify step) it is compute bound at ~270 GB/s of the card's ~600.
//
// `mma.sync.m16n8k8` (f16 inputs, f32 accumulators) with the weight as the A operand:
// 16 output channels by 8 inputs per instruction, the rows of x (up to 8 tokens) as the
// N side. The int8 codes become fp16 exactly (|code| <= 127): byte_perm under 0x64 gives
// 1024 + (code + 128), minus 1152. Each 128-input group sums into fresh accumulators that
// are then scaled by the group's bf16 scale (fp32) and added to the running sum, so
// products and scales stay in fp32 as in the Triton kernel; only the summation order
// differs.
//
// K order inside a group: lane (g, t) of the mma fragments (g = lane / 4, t = lane % 4)
// reads 32 contiguous bytes of channels g and g + 8 and the 32 matching fp16 of token g;
// step j of the 16 mmas uses its pair j. A k permutation applied to both operands leaves
// the dot product unchanged, and every load is 16 contiguous bytes.
//
// A block is S warps on one tile of 16 channels: warp w takes groups w, w + S, ...,
// and the warps' sums are added in warp order through shared memory (fixed order: the
// same input gives the same output, bit for bit). Tiles never cross a segment: columns
// [0, c1) take x rows [0, M), [c1, c2) rows [M, 2M), [c2, N) rows [2M, 3M) (a full
// layer's q side, k and v from three inputs in one launch).
//
//   scripts/build-sm75-kernels.sh        # with rel_attention.cu, venv/hyperinkling_sm75.so
#include <cuda_fp16.h>
#include <stdint.h>

struct W8Args {
  const void* x;      // fp16 [segments * M, K], row stride stride_x
  const int8_t* w;    // [N, K], row stride stride_w
  const uint16_t* s;  // bf16 [N, K / 128], row stride stride_s
  void* y;            // fp16 or fp32 [M, N], row stride stride_y
  int64_t stride_x, stride_w, stride_s, stride_y;
  int m, n, k;
  int c1, c2;      // segment starts (n: no segment)
  int tiles1, tiles2;  // first tile of segments 1 and 2
  int y_fp32;
};

#define GROUP 128
#define MAX_WARPS 8

__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t biased, uint32_t sel) {
  // `biased` = codes ^ 0x80808080; two of its bytes under 0x64: 1024 + code + 128.
  uint32_t r = __byte_perm(biased, 0x64646464u, sel);
  const uint32_t magic = 0x64806480u;  // 1152, 1152
  uint32_t out;
  asm("sub.f16x2 %0, %1, %2;" : "=r"(out) : "r"(r), "r"(magic));
  return out;
}

__device__ __forceinline__ void mma_m16n8k8(float* c, uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ float bf16_to_float(uint16_t bits) {
  return __uint_as_float((uint32_t)bits << 16);
}

__global__ void __launch_bounds__(MAX_WARPS * 32) w8_gemm_kernel(W8Args a) {
  __shared__ float red[MAX_WARPS - 1][32][4];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  // The tile's segment and channel range.
  int tile = blockIdx.x, seg = 0, lo = 0, hi = a.c1;
  if (tile >= a.tiles2) {
    seg = 2, tile -= a.tiles2, lo = a.c2, hi = a.n;
  } else if (tile >= a.tiles1) {
    seg = 1, tile -= a.tiles1, lo = a.c1, hi = a.c2;
  }
  const int ch0 = lo + tile * 16;
  const int chA = min(ch0 + g, hi - 1), chB = min(ch0 + g + 8, hi - 1);
  const int8_t* wA = a.w + (int64_t)chA * a.stride_w + t * 32;
  const int8_t* wB = a.w + (int64_t)chB * a.stride_w + t * 32;
  const bool has_x = g < a.m;
  const __half* xg = (const __half*)a.x + (int64_t)(seg * a.m + (has_x ? g : 0)) * a.stride_x + t * 32;
  const uint16_t* sA = a.s + (int64_t)chA * a.stride_s;
  const uint16_t* sB = a.s + (int64_t)chB * a.stride_s;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int groups = a.k / GROUP;
  for (int grp = warp; grp < groups; grp += warps) {
    const int k0 = grp * GROUP;
    uint4 wa0 = __ldg((const uint4*)(wA + k0)), wa1 = __ldg((const uint4*)(wA + k0 + 16));
    uint4 wb0 = __ldg((const uint4*)(wB + k0)), wb1 = __ldg((const uint4*)(wB + k0 + 16));
    uint4 x0 = make_uint4(0, 0, 0, 0), x1 = x0, x2 = x0, x3 = x0;
    if (has_x) {
      const uint4* xp = (const uint4*)(xg + k0);
      x0 = __ldg(xp), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
    }
    const float scA = bf16_to_float(__ldg(sA + grp)), scB = bf16_to_float(__ldg(sB + grp));
    const uint32_t wa[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wa1.x, wa1.y, wa1.z, wa1.w};
    const uint32_t wb[8] = {wb0.x, wb0.y, wb0.z, wb0.w, wb1.x, wb1.y, wb1.z, wb1.w};
    const uint32_t xs[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                             x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const uint32_t ua = wa[i] ^ 0x80808080u, ub = wb[i] ^ 0x80808080u;
      mma_m16n8k8(c, i8x2_to_h2(ua, 0x5140), i8x2_to_h2(ub, 0x5140), xs[2 * i]);
      mma_m16n8k8(c, i8x2_to_h2(ua, 0x5342), i8x2_to_h2(ub, 0x5342), xs[2 * i + 1]);
    }
    acc[0] += c[0] * scA;
    acc[1] += c[1] * scA;
    acc[2] += c[2] * scB;
    acc[3] += c[3] * scB;
  }
  if (warp > 0) {
    for (int i = 0; i < 4; i++) red[warp - 1][lane][i] = acc[i];
  }
  __syncthreads();
  if (warp > 0) return;
  for (int w = 1; w < warps; w++)
    for (int i = 0; i < 4; i++) acc[i] += red[w - 1][lane][i];
  // c0, c1: channel g, tokens 2t, 2t + 1; c2, c3: channel g + 8.
  for (int i = 0; i < 4; i++) {
    const int ch = ch0 + g + (i >= 2 ? 8 : 0), tok = 2 * t + (i & 1);
    if (ch >= hi || tok >= a.m) continue;
    const int64_t off = (int64_t)tok * a.stride_y + ch;
    if (a.y_fp32) ((float*)a.y)[off] = acc[i];
    else ((__half*)a.y)[off] = __float2half_rn(acc[i]);
  }
}

extern "C" {
// 0 or a CUDA error. `warps`: 1-8, the K split of a tile.
int hi_sm75_w8_gemm(const W8Args* a, int warps, void* stream) {
  if (a->m < 1 || a->m > 8 || a->k % GROUP || warps < 1 || warps > MAX_WARPS) return -1;
  const int tiles = a->tiles2 + (a->n - a->c2 + 15) / 16;
  w8_gemm_kernel<<<tiles, warps * 32, 0, (cudaStream_t)stream>>>(*a);
  return (int)cudaGetLastError();
}
int hi_sm75_w8_abi(void) { return 1; }
}
