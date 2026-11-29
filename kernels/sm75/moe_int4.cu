// Turing (sm75): the routed experts' INT4 GEMM at prefill sizes, on tensor cores, from
// the tensors Marlin already holds (repacked weights, permuted scales, packed zero
// points: no second copy of the experts).
//
// vLLM's sm75 Marlin reaches ~44 TFLOPS on full 64-row blocks (the card's mma.sync rate
// with fp16 accumulators is ~93) and pads every expert's rows to a block. Measured here:
// a warp is bound to one of the SM's four tensor units, and next to mma.sync an integer
// instruction costs about 1/8 of one and an fp16 multiply or subtract about 1/3. So the
// dequantization is the cost to share out, and a block must never stall all its warps.
//
// A block takes up to 16*MB*RW rows of one expert and 256 output columns. For every 32 k
// it stages the rows of the input and the dequantized weights in shared memory (each
// weight dequantized once for the block's rows, by the warp that reads its column group
// in Marlin's order); its RW*4 warps (RW row groups of 16*MB rows x 4 column groups of
// 64) read both with ldmatrix into fp16 accumulators held in registers. Under 32 KB of
// shared memory and 128 registers, so two blocks share an SM and one computes while the
// other stages. Rows are taken through the sorted row list, as Marlin's blocks are, and
// a row's result does not depend on the block it falls in.
//
// Numerics: fp16 accumulators, as vLLM's sm75 Marlin (use_fp16_accum), over all of k or
// over segments of `segment_k` added in fp16 (Marlin: k split over two warps, reduced in
// fp32). Against fp64 on random data, of the output's norm: 2.5e-3 at k = 2304 and 1.8e-3
// at 1152 over all of k, 1.3e-3 with segments of 576; Marlin 1.8e-3 and 1.3e-3. A segment
// boundary writes and reads back the block's sums (75 MB at 16k rows: +10% each).
// Weights are (q - zero) * scale in fp16, one rounding, as Marlin's.
//
// Build with -maxrregcount=128 (scripts/build-sm75-kernels.sh): eight more registers and
// only one block fits an SM, at two thirds of the speed.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

struct MoeInt4Args {
  const uint16_t* a;     // [*, k] fp16 input rows
  const uint32_t* q;     // Marlin weights [E, k / 16, n / 64, 32 lanes, 4]
  const uint16_t* s;     // Marlin scales [E, k / 128, n / 64, 8, 8] fp16
  const uint32_t* z;     // Marlin zero points [E, k / 128, n / 8]
  uint16_t* c;           // [*, n] fp16 output rows
  uint32_t* tmp;         // scratch when k > segment_k > 0: ntasks * (n / 256) * 2048 * mb * rw ints
  const int32_t* tasks;  // (expert, first entry of ids, rows) per task
  const int32_t* ids;    // output rows sorted by expert; the input row is id / top_k
  int64_t q_stride, s_stride, z_stride;  // elements per expert
  int32_t k, n, ntasks, top_k;
  int32_t segment_k;     // fp16 sums over this many k, then added in fp16; 0: over all k
};

#define MMA(c, a0, a1, bb) asm volatile( \
  "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" \
  : "=r"(c[0]), "=r"(c[1]) : "r"(a0), "r"(a1), "r"(bb), "r"(c[0]), "r"(c[1]))
#define LDM4(r, addr) asm volatile( \
  "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
  : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr))
#define LDM2(r, addr) asm volatile( \
  "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" \
  : "=r"(r[0]), "=r"(r[1]) : "r"(addr))

static __device__ __forceinline__ __half2& h2(uint32_t& x) { return *reinterpret_cast<__half2*>(&x); }

static __device__ __forceinline__ uint32_t add2(uint32_t x, uint32_t y) {
  __half2 sum = __hadd2(h2(x), h2(y));
  return *reinterpret_cast<uint32_t*>(&sum);
}

// Two codes (bits 0-3 and 16-19 of x) -> fp16 weights: 1024 + q is exact in fp16 with the
// code in the mantissa, so is the subtraction of 1024 + zero.
static __device__ __forceinline__ uint32_t dequant(uint32_t x, uint32_t zero, uint32_t scale) {
  x = (x & 0x000F000Fu) | 0x64006400u;
  __half2 w = __hmul2(__hsub2(h2(x), h2(zero)), h2(scale));
  return *reinterpret_cast<uint32_t*>(&w);
}

constexpr int STAGE_K = 32;
constexpr int ROW_BYTES = STAGE_K * 2 + 16;  // 16 bytes of padding: ldmatrix rows on distinct banks
constexpr int COLS = 256;

template <int MB, int RW>
__global__ void moe_int4_kernel(MoeInt4Args p) {
  constexpr int R = 16 * MB * RW, T = RW * 4 * 32;
  extern __shared__ uint4 sh[];
  char* sh_a = (char*)sh;
  char* sh_b = sh_a + R * ROW_BYTES;
  int32_t* sh_ids = (int32_t*)(sh_b + COLS * ROW_BYTES);  // output rows, -1 past the task's
  int32_t* sh_src = sh_ids + R;                          // input rows
  const int nb = p.n / COLS, task = blockIdx.x / nb, cb = blockIdx.x % nb;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int wr = warp / 4, wc = warp % 4;
  const int expert = p.tasks[3 * task], first = p.tasks[3 * task + 1], rows = p.tasks[3 * task + 2];
  if (tid < R) {
    const int id = tid < rows ? p.ids[first + tid] : -1;
    sh_ids[tid] = id;
    sh_src[tid] = id < 0 ? -1 : id / p.top_k;
  }
  __syncthreads();
  const int ct = cb * 4 + wc;
  const uint4* q = (const uint4*)(p.q + expert * p.q_stride + (ct * 32 + lane) * 4);
  const int q_step = p.n / 2;  // uint4 per 16 k
  const uint4* s = (const uint4*)(p.s + expert * p.s_stride + ct * 64 + g * 8);
  const uint32_t* z = p.z + expert * p.z_stride + ct * 8 + g;
  const int sz_step = p.n / 8;
  const uint32_t a_ld = (uint32_t)__cvta_generic_to_shared(sh_a) + (wr * 16 * MB + lane % 16) * ROW_BYTES;
  const uint32_t b_ld = (uint32_t)__cvta_generic_to_shared(sh_b) + (wc * 64 + lane) * ROW_BYTES;
  uint32_t c[MB][8][2];
#pragma unroll
  for (int mb = 0; mb < MB; mb++)
#pragma unroll
    for (int j = 0; j < 8; j++) c[mb][j][0] = c[mb][j][1] = 0;
  const int stages = p.k / STAGE_K, segment = p.segment_k > 0 ? p.segment_k / STAGE_K : stages;
  for (int st = 0; st < stages; st++) {
    __syncthreads();
    for (int i = tid; i < R * 4; i += T) {
      const int r = i / 4, v = i % 4, src = sh_src[r];
      uint4 x = make_uint4(0, 0, 0, 0);
      if (src >= 0) x = ((const uint4*)(p.a + (int64_t)src * p.k))[st * 4 + v];
      *(uint4*)(sh_a + r * ROW_BYTES + v * 16) = x;
    }
    {
      const uint4 s4 = s[(int64_t)(st / 4) * sz_step];
      const uint32_t zq = z[(int64_t)(st / 4) * sz_step];
      const uint32_t sw[4] = {s4.x, s4.y, s4.z, s4.w};
      // the stage's two steps of 16 k, split over the RW warps on this column group
#pragma unroll
      for (int i = 0; i < 2 / RW; i++) {
        const int kk = RW == 2 ? wr : i;
        const uint4 q4 = q[(int64_t)(st * 2 + kk) * q_step];
        const uint32_t qw[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {  // column tile jj: 16-column tile jj / 2, half jj % 2
          const uint32_t sv = (sw[jj / 2] >> (16 * (jj % 2))) & 0xFFFFu, scale = sv | (sv << 16);
          const uint32_t zv = (zq >> (4 * ((jj >> 1) + 4 * (jj & 1)))) & 0xFu;
          const uint32_t zero = 0x64006400u | zv | (zv << 16);
#pragma unroll
          for (int h = 0; h < 2; h++)
            *(uint32_t*)(sh_b + (wc * 64 + jj * 8 + g) * ROW_BYTES + (kk * 16 + h * 8 + 2 * t) * 2) =
                dequant(qw[jj / 2] >> (8 * (jj % 2) + 4 * h), zero, scale);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < STAGE_K / 8; ks++) {
      uint32_t bf[2][4];
      LDM4(bf[0], b_ld + ks * 16);
      LDM4(bf[1], b_ld + 32 * ROW_BYTES + ks * 16);
#pragma unroll
      for (int mb = 0; mb < MB; mb++) {
        uint32_t af[2];
        LDM2(af, a_ld + mb * 16 * ROW_BYTES + ks * 16);
#pragma unroll
        for (int jj = 0; jj < 8; jj++) MMA(c[mb][jj], af[0], af[1], bf[jj / 4][jj % 4]);
      }
    }
    const bool last = st + 1 == stages;
    if ((st + 1) % segment == 0 || last) {
      // A segment of k ends: its sums join the earlier segments', kept in `tmp` in this
      // thread's own order (16 bytes a store) until the last one.
      uint4* tmp = (uint4*)(p.tmp + ((int64_t)blockIdx.x * T + tid) * (16 * MB));
      if (st >= segment) {
#pragma unroll
        for (int mb = 0; mb < MB; mb++)
#pragma unroll
          for (int j = 0; j < 8; j += 2) {
            uint4 old = tmp[mb * 4 + j / 2];
            c[mb][j][0] = add2(c[mb][j][0], old.x);
            c[mb][j][1] = add2(c[mb][j][1], old.y);
            c[mb][j + 1][0] = add2(c[mb][j + 1][0], old.z);
            c[mb][j + 1][1] = add2(c[mb][j + 1][1], old.w);
          }
      }
      if (!last) {
#pragma unroll
        for (int mb = 0; mb < MB; mb++)
#pragma unroll
          for (int j = 0; j < 8; j += 2) {
            tmp[mb * 4 + j / 2] = make_uint4(c[mb][j][0], c[mb][j][1], c[mb][j + 1][0], c[mb][j + 1][1]);
            c[mb][j][0] = c[mb][j][1] = c[mb][j + 1][0] = c[mb][j + 1][1] = 0;
          }
      }
    }
  }
#pragma unroll
  for (int mb = 0; mb < MB; mb++)
#pragma unroll
    for (int half = 0; half < 2; half++) {
      const int id = sh_ids[wr * 16 * MB + mb * 16 + half * 8 + g];
      if (id < 0) continue;
      uint32_t* out = (uint32_t*)(p.c + ((int64_t)id * p.n + ct * 64 + 2 * t));
#pragma unroll
      for (int j = 0; j < 8; j++) out[j * 4] = c[mb][j][half];
    }
}

template <int MB, int RW>
static int launch(const MoeInt4Args* p, void* stream) {
  const int R = 16 * MB * RW;
  const size_t smem = (R + COLS) * ROW_BYTES + R * 8;
  static bool set = false;
  if (!set) {
    cudaFuncSetAttribute(moe_int4_kernel<MB, RW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    set = true;
  }
  moe_int4_kernel<MB, RW><<<p->ntasks * (p->n / COLS), RW * 128, smem, (cudaStream_t)stream>>>(*p);
  return (int)cudaGetLastError();
}

extern "C" {
// 0, a CUDA error, or -1 for a shape the kernel does not take. `mb` blocks of 16 rows a
// warp and `rw` row groups: tasks of up to 16 * mb * rw rows.
int hi_sm75_moe_int4(const MoeInt4Args* p, int mb, int rw, void* stream) {
  if (p->ntasks <= 0) return 0;
  if (p->n % COLS || p->k % 128 || p->top_k < 1 || p->segment_k % STAGE_K ||
      (p->segment_k > 0 && p->k > p->segment_k && !p->tmp))
    return -1;
  switch (mb * 10 + rw) {  // the sizes moe_int4_sm75.py plans: 64, 96 and 128 rows
    case 41: return launch<4, 1>(p, stream);
    case 32: return launch<3, 2>(p, stream);
    case 42: return launch<4, 2>(p, stream);
  }
  return -1;
}
int hi_sm75_moe_int4_abi(void) { return 4; }

// The plan of one routing, on the host (a counting sort, ~20 us for 16k rows). `ids[r]`:
// the expert of flat row r, outside 0..num_experts-1 for rows that are not local. Into
// `out` (room for 2 * rows + 100 * num_experts + 16 ints), at the offsets left in `meta`
// (19 ints):
//   order    rows sorted by expert, ascending inside one: offset 0, meta[17] entries
//   tasks    (expert, first entry of order, rows): an expert's rows in 128s, and its last
//            rows when over `tail_max`, grouped by size (up to 64, 96, 128 rows):
//            offset meta[7], tasks per size meta[0..2]
//   Marlin blocks of 16, 32 and 48 rows for the tails of up to `tail_max` rows, blocks
//            meta[3..5]: sorted ids padded with `rows` at meta[8..10], expert ids at
//            meta[11..13], the padded row count at meta[14..16]
//   meta[18] ints used
int hi_sm75_moe_plan(const int32_t* ids, int rows, int num_experts, int tail_max,
                     int32_t* out, int32_t* meta) {
  if (rows < 0 || num_experts < 1 || num_experts > 4096 || tail_max < 0 || tail_max > 48) return -1;
  int32_t count[4097] = {0}, first[4097];
  for (int r = 0; r < rows; r++) {
    const uint32_t e = (uint32_t)ids[r];
    if (e < (uint32_t)num_experts) count[e]++;
  }
  int total = 0;
  for (int e = 0; e < num_experts; e++) { first[e] = total; total += count[e]; }
  int32_t* order = out;
  {
    int32_t next[4097];
    for (int e = 0; e < num_experts; e++) next[e] = first[e];
    for (int r = 0; r < rows; r++) {
      const uint32_t e = (uint32_t)ids[r];
      if (e < (uint32_t)num_experts) order[next[e]++] = r;
    }
  }
  int32_t* w = out + total;
  meta[6] = 0;
  meta[7] = (int32_t)(w - out);
  static const int bound[3] = {64, 96, 128};
  for (int cls = 0; cls < 3; cls++) {
    int n = 0;
    for (int e = 0; e < num_experts; e++) {
      const int full = count[e] / 128, rem = count[e] % 128;
      if (cls == 2)
        for (int i = 0; i < full; i++, n++) { *w++ = e; *w++ = first[e] + 128 * i; *w++ = 128; }
      if (rem > tail_max && rem <= bound[cls] && (cls == 0 || rem > bound[cls - 1])) {
        *w++ = e; *w++ = first[e] + 128 * full; *w++ = rem; n++;
      }
    }
    meta[cls] = n;
  }
  for (int b = 0; b < 3; b++) {
    const int bm = 16 * (b + 1);
    while ((w - out) & 3) *w++ = 0;  // Marlin reads the ids 16 bytes at a time
    int32_t* sorted = w;
    int n = 0;
    for (int e = 0; e < num_experts; e++) {
      const int rem = count[e] % 128;
      if (rem == 0 || rem > tail_max || (rem + 15) / 16 != b + 1) continue;
      const int32_t* src = order + first[e] + count[e] - rem;
      for (int i = 0; i < bm; i++) *w++ = i < rem ? src[i] : rows;
      n++;
    }
    int32_t* experts = w;
    for (int e = 0; e < num_experts; e++) {
      const int rem = count[e] % 128;
      if (rem == 0 || rem > tail_max || (rem + 15) / 16 != b + 1) continue;
      *w++ = e;
    }
    meta[3 + b] = n;
    meta[8 + b] = (int32_t)(sorted - out);
    meta[11 + b] = (int32_t)(experts - out);
    meta[14 + b] = (int32_t)(w - out);
    *w++ = n * bm;
  }
  meta[17] = total;
  meta[18] = (int32_t)(w - out);
  return 0;
}
}
