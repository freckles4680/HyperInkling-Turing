// HyperInkling, Turing (sm75): relative-bias paged attention on the fp16 tensor cores.
// Triton emits no tensor-core MMA for sm75, so `_rel_attention_kernel`
// (ops/attention_sm90.py) runs its two dots as FMA through shared memory there. On a
// 2080 Ti that is 74% of an 8k prefill and, at 90k tokens, ~43 ms of a decode step whose KV
// reads take ~3 ms at the card's bandwidth.
//
// rel_decode_kernel and rel_prefill_kernel, at the end, do the same work in registers on
// mma.sync (decode partials and prefill); this phased kernel stays for the CPU build
// (tests) and as the fallback.
//
// Same contract as `_rel_attention_kernel` over a uint8 E4M3 cache, for two of its modes:
// - MODE_PARTIAL: fp32 split partials with log2 LSEs (decode and verify, merged by
//   `_rel_decode_combine_kernel`);
// - MODE_OUT_LSE: the fp32 output and natural-log LSE (prefill, a single split).
// Full and sliding-window layers, with the sheared relative logits or without (the draft).
//
// A block owns the whole tokens that fit in `NW * 16` rows (tokens x GQA group: 5, 10 or
// 21 tokens of the model's 3 heads per KV head) of one request and KV head: one or two
// warps for decode, four or eight for prefill, so a prefill tile reads its keys once for 64
// or 128 rows (a full layer over a long context is bound by those reads). Each
// warp keeps its 16 rows' Q and output accumulators in tensor-core fragments; the block
// shares the decoded keys and values, 32 keys an iteration. A key's 128 bytes are read by
// a whole warp (lane `l` takes word `l`): one contiguous transaction a key. (A lane
// reading its own key scatters every load over 32 rows 2 KB apart: 85 GB/s, measured.)
//
// Everything the threads exchange goes through shared memory between `PHASE`s, and
// fragments only move to and from shared memory, so the same phases run on the CPU
// (HOST_EMU, one thread after the other) against the Triton kernel:
// tests/test_sm75_attention.py.
//
//   scripts/build-sm75-kernels.sh        # venv/hyperinkling_sm75.so, about a minute
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef HOST_EMU
#define DEV
static inline float half_bits_to_float(uint16_t bits) {
  _Float16 h;
  memcpy(&h, &bits, 2);
  return (float)h;
}
static inline uint16_t float_to_half_bits(float x) {
  _Float16 h = (_Float16)x;
  uint16_t bits;
  memcpy(&bits, &h, 2);
  return bits;
}
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;
#define DEV __device__ __forceinline__
static DEV float half_bits_to_float(uint16_t bits) {
  return __half2float(__ushort_as_half(bits));
}
static DEV uint16_t float_to_half_bits(float x) {
  return __half_as_ushort(__float2half_rn(x));
}
#endif

#define D 128      // head dim
#define ROWS 16    // rows of a warp
#define BN 32      // keys per iteration
#define DT (D / 16)
#define NT (BN / 16)
#define LOG2E 1.4426950408889634f
#define LN2 0.6931471805599453f
// -DABLATE=<bits>: a build that leaves parts out, for timing them on the card
// (tests/test_sm75_attention.py::test_phases); its results are wrong.
#ifndef ABLATE
#define ABLATE 0
#endif
#define NO_LOADS 1    // the K and V reads from the cache
#define NO_QK 2       // the Q K^T products
#define NO_LOGITS 4   // scale, bias and mask
#define NO_SOFTMAX 8  // max, probabilities, running state
#define NO_PV 16      // the P V products
#define MODE_OUT_LSE 0
#define MODE_PARTIAL 2

struct HiSm75AttnArgs {
  const uint16_t* q;        // fp16 (T, H, D), head stride D
  const uint8_t* k;         // E4M3 bytes, paged
  const uint8_t* v;
  const uint16_t* rel;      // fp16 sheared relative logits (T + 128, H, E + 256); unused if draft
  const int32_t* block_table;
  const int32_t* seq_lens;
  const int32_t* cu_seqlens_q;
  float* out;               // fp32: (S, T, H, D) partials, or (T, H, D) by strides
  float* lse;               // fp32: (S, T, H) log2 partials, or (H, T) natural log by strides
  int64_t stride_q_t;
  int64_t stride_kv_blk;
  int64_t stride_kv_slot;
  int64_t stride_kv_h;
  int64_t stride_rel_t;
  int64_t stride_bt;
  int64_t stride_out_t;     // MODE_OUT_LSE
  int64_t stride_out_h;
  int64_t stride_lse_h;
  int64_t stride_lse_t;
  float softmax_scale;
  int32_t num_tokens;
  int32_t num_splits;
  int32_t num_kv_heads;
  int32_t num_heads;
  int32_t group;            // GQA group: heads per KV head, at most 16
  int32_t extent;           // E
  int32_t page;             // a power of two
  int32_t page_shift;
  int32_t window;           // keys a query sees, itself included; 0: all
  int32_t draft;
  int32_t mode;
};
typedef struct HiSm75AttnArgs Args;

// A warp's part of the block's shared memory.
struct alignas(32) WarpShared {
  float s[ROWS * BN];       // scaled, biased, masked logits (log2 units); once the
                            // probabilities are final, room for an accumulator fragment
  uint16_t p[ROWS * BN];    // fp16 probabilities relative to the running max
  float part_max[32];
  float part_sum[32];
  float m[ROWS];            // running max (log2 units)
  float l[ROWS];            // running sum
  float alpha[ROWS];        // negative: the row has a new reference in this iteration
};

// 11.7 KB for one warp (five blocks per SM in Turing's 64 KB), 15.3 for two (four), 22.3
// for four (two), 36.4 for eight and 64.5 for sixteen (one). The warps of an SM, not its
// tensor cores, bound the kernel (an iteration takes about as long with 5 warps on the SM
// as with 8), so a block's warps per KB matter.
template <int NW>
struct alignas(32) Shared {
  uint16_t kv[BN * D];      // fp16 bits: a warp's Q at start, then K and V of the iteration
  WarpShared w[NW];
  int32_t redo, rescale;
};

// Per-thread registers: word `lane` of the V bytes of this thread's keys, decoded after
// the QK product.
struct Lane {
  uint32_t vraw[BN];
};

#ifdef HOST_EMU
// A fragment is the whole 16x16 tile, owned by lane 0 of its warp.
struct FragH { float e[16][16]; };
struct FragF { float e[16][16]; };
#define ONCE if (lane == 0)
static inline void frag_zero(FragF& f, int lane) { ONCE memset(&f, 0, sizeof f); }
static inline void frag_add(FragF& f, const FragF& g, int lane) {
  ONCE for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) f.e[i][j] += g.e[i][j];
}
static inline void load_a_row(FragH& f, const uint16_t* ptr, int ldm, int lane) {
  ONCE for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++)
    f.e[i][j] = half_bits_to_float(ptr[i * ldm + j]);
}
static inline void mma_col_b(FragF& c, const FragH& a, const uint16_t* b, int ldm, int lane) {
  // b: (k, n) at b[n * ldm + k]
  ONCE for (int i = 0; i < 16; i++) for (int n = 0; n < 16; n++) {
    float acc = c.e[i][n];
    for (int k = 0; k < 16; k++) acc += a.e[i][k] * half_bits_to_float(b[n * ldm + k]);
    c.e[i][n] = acc;
  }
}
static inline void mma_row_b(FragF& c, const FragH& a, const uint16_t* b, int ldm, int lane) {
  // b: (k, n) at b[k * ldm + n]
  ONCE for (int i = 0; i < 16; i++) for (int n = 0; n < 16; n++) {
    float acc = c.e[i][n];
    for (int k = 0; k < 16; k++) acc += a.e[i][k] * half_bits_to_float(b[k * ldm + n]);
    c.e[i][n] = acc;
  }
}
static inline void store_row(float* ptr, const FragF& f, int ldm, int lane) {
  ONCE for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) ptr[i * ldm + j] = f.e[i][j];
}
static inline void load_acc_row(FragF& f, const float* ptr, int ldm, int lane) {
  ONCE for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) f.e[i][j] = ptr[i * ldm + j];
}
#else
typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> FragH;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FragF;
static DEV void frag_zero(FragF& f, int) { wmma::fill_fragment(f, 0.0f); }
static DEV void frag_add(FragF& f, const FragF& g, int) {
  for (int i = 0; i < f.num_elements; i++) f.x[i] += g.x[i];
}
static DEV void load_a_row(FragH& f, const uint16_t* ptr, int ldm, int) {
  wmma::load_matrix_sync(f, (const __half*)ptr, ldm);
}
static DEV void mma_col_b(FragF& c, const FragH& a, const uint16_t* b, int ldm, int) {
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
  wmma::load_matrix_sync(fb, (const __half*)b, ldm);
  wmma::mma_sync(c, a, fb, c);
}
static DEV void mma_row_b(FragF& c, const FragH& a, const uint16_t* b, int ldm, int) {
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
  wmma::load_matrix_sync(fb, (const __half*)b, ldm);
  wmma::mma_sync(c, a, fb, c);
}
static DEV void store_row(float* ptr, const FragF& f, int ldm, int) {
  wmma::store_matrix_sync(ptr, f, ldm, wmma::mem_row_major);
}
static DEV void load_acc_row(FragF& f, const float* ptr, int ldm, int) {
  wmma::load_matrix_sync(f, ptr, ldm, wmma::mem_row_major);
}
#endif

// A warp's fragments.
struct Frags {
  FragH q[DT];
  FragF acc[DT];
  FragH pa[NT];
};

// What a block derives from its ids; the same in every thread.
struct Block {
  int32_t kv_head, split, req;
  int32_t group_inv;        // row / group == row * group_inv >> 16 for a block's rows
  int32_t q_start, q_len, seqlen_k, past, first_tok, tokens;
  int32_t n_lo, num_iters;
  float qk_scale;
};

static DEV bool block_init(const Args& a, int nw, int bx, int by, int bz, Block& b) {
  b.kv_head = by / a.num_splits;
  b.split = by % a.num_splits;
  b.req = bz;
  b.q_start = a.cu_seqlens_q[bz];
  b.q_len = a.cu_seqlens_q[bz + 1] - b.q_start;
  b.group_inv = (65536 + a.group - 1) / a.group;
  b.tokens = (nw * ROWS) / a.group;
  b.first_tok = bx * b.tokens;
  if (b.first_tok >= b.q_len) return false;
  b.seqlen_k = a.seq_lens[bz];
  b.past = b.seqlen_k - b.q_len;
  int32_t last = b.first_tok + b.tokens < b.q_len ? b.first_tok + b.tokens : b.q_len;
  int32_t pos_lo = a.draft ? b.seqlen_k - 1 : b.past + b.first_tok;
  int32_t pos_hi = a.draft ? b.seqlen_k - 1 : b.past + last - 1;
  b.n_lo = 0;
  if (a.window > 0 && pos_lo - (a.window - 1) > 0) b.n_lo = (pos_lo - (a.window - 1)) / BN;
  int32_t n_hi = pos_hi + 1 < b.seqlen_k ? pos_hi + 1 : b.seqlen_k;
  n_hi = (n_hi + BN - 1) / BN;
  int32_t iters = n_hi - b.n_lo - b.split + a.num_splits - 1;
  b.num_iters = iters > 0 ? iters / a.num_splits : 0;
  // The cache bytes moved into fp16 hold value * 2^-8 (`e4m3_f16_scaled`).
  b.qk_scale = a.softmax_scale * LOG2E * 256.0f;
  return true;
}

struct Row {
  int32_t tok, head;
  int64_t token;
  bool valid;
};

// Row `r` of warp `w`.
static DEV Row row_of(const Args& a, const Block& b, int w, int r) {
  int row_in_block = w * ROWS + r;
  Row row;
  int tok_in_block = (row_in_block * b.group_inv) >> 16;
  row.tok = b.first_tok + tok_in_block;
  row.valid = tok_in_block < b.tokens && row.tok < b.q_len;
  row.head = b.kv_head * a.group + (row_in_block - tok_in_block * a.group);
  row.token = (int64_t)b.q_start + row.tok;
  return row;
}

// Two E4M3 bytes -> two fp16 holding value * 2^-8: exponent and mantissa moved into the
// fp16 fields, the sign to bit 15 (exact, subnormals included).
static DEV uint32_t decode2(uint32_t two_bytes) {
  uint32_t x = (two_bytes & 0xFFu) | ((two_bytes & 0xFF00u) << 8);
  return ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
}

// Word `lane` of key row `j` (4 bytes) as 4 fp16 in `kv`.
static DEV void store_decoded(uint16_t* kv, int j, int lane, uint32_t word) {
  uint32_t* out = (uint32_t*)(kv + j * D) + 2 * lane;
  out[0] = decode2(word & 0xFFFFu);
  out[1] = decode2(word >> 16);
}

// The block's threads copy the Q rows of warp `w` into `kv` (zero past the request's
// tokens), and that warp resets its running max and sum.
template <int NW>
static DEV void phase_q(const Args& a, const Block& b, Shared<NW>& sm, int w, int t) {
  const int per_thread = ROWS * D / (NW * 32);
  for (int i = t * per_thread; i < (t + 1) * per_thread; i++) {
    int r = i / D, d = i % D;
    Row row = row_of(a, b, w, r);
    sm.kv[i] = row.valid ? a.q[row.token * a.stride_q_t + (int64_t)row.head * D + d] : (uint16_t)0;
  }
  if (t / 32 == w && t % 32 < ROWS) {
    sm.w[w].m[t % 32] = -INFINITY;
    sm.w[w].l[t % 32] = 0.0f;
  }
}

template <int NW>
static DEV void phase_q_frags(Shared<NW>& sm, Frags& f, int w, int t) {
  if (t / 32 != w) return;
  for (int dt = 0; dt < DT; dt++) {
    load_a_row(f.q[dt], sm.kv + dt * 16, D, t % 32);
    frag_zero(f.acc[dt], t % 32);
  }
}

// Keys `n * BN ..`, a key at a time for a warp: K decoded into `kv`, V kept as bytes.
template <int NW>
static DEV void phase_load(const Args& a, const Block& b, Shared<NW>& sm, Lane& ln, int n, int t) {
  const int keys = BN / NW, lane = t % 32, first = (t / 32) * keys;
  // Every read before the first store: with a store to shared memory between them, each
  // key's reads would wait for the key before (40% of a decode launch at 90k tokens).
  uint32_t kraw[BN / NW];
  for (int i = 0; i < keys; i++) {
    int32_t key = n * BN + first + i;
    kraw[i] = ln.vraw[i] = 0;
    if (!(ABLATE & NO_LOADS) && key < b.seqlen_k) {
      int32_t page = a.block_table[(int64_t)b.req * a.stride_bt + (key >> a.page_shift)];
      int64_t off = (int64_t)page * a.stride_kv_blk +
                    (int64_t)(key & (a.page - 1)) * a.stride_kv_slot +
                    (int64_t)b.kv_head * a.stride_kv_h;
      kraw[i] = ((const uint32_t*)(a.k + off))[lane];
      ln.vraw[i] = ((const uint32_t*)(a.v + off))[lane];
    }
  }
  for (int i = 0; i < keys; i++) store_decoded(sm.kv, first + i, lane, kraw[i]);
}

// S = Q K^T of the warp's rows for the 32 keys.
template <int NW>
static DEV void phase_qk(Shared<NW>& sm, Frags& f, int t) {
  WarpShared& ws = sm.w[t / 32];
  // Four accumulators (two per key tile), interleaved: one accumulator's 8 products depend
  // on each other, and that chain took a third of a prefill launch (2080 Ti, twice the
  // P V products, which have 8 accumulators).
  FragF c[NT][2];
  for (int j = 0; j < NT; j++) {
    frag_zero(c[j][0], t % 32);
    frag_zero(c[j][1], t % 32);
  }
  for (int dt = 0; dt < DT; dt++)
    for (int j = 0; j < NT; j++)
      mma_col_b(c[j][dt & 1], f.q[dt], sm.kv + j * 16 * D + dt * 16, D, t % 32);
  for (int j = 0; j < NT; j++) {
    frag_add(c[j][0], c[j][1], t % 32);
    store_row(ws.s + j * 16, c[j][0], BN, t % 32);
  }
}

// V replaces K in `kv`. Lane `c` takes key column `c` of its warp's 16 rows: scale, bias
// (a row's logits are contiguous along the keys) and mask.
template <int NW>
static DEV void phase_logits(const Args& a, const Block& b, Shared<NW>& sm, const Lane& ln,
                             int n, int t) {
  const int keys = BN / NW, w = t / 32, c = t % 32;
  for (int i = 0; i < keys; i++) store_decoded(sm.kv, w * keys + i, c, ln.vraw[i]);
  WarpShared& ws = sm.w[w];
  if (ABLATE & NO_LOGITS) return;
  const int32_t key = n * BN + c;
  const int32_t e_pad = a.extent + 256;
  for (int r = 0; r < ROWS; r++) {
    Row row = row_of(a, b, w, r);
    int32_t pos = a.draft ? b.seqlen_k - 1 : b.past + row.tok;
    int32_t dist = pos - key;
    bool visible = dist >= 0 && key < b.seqlen_k;
    if (a.window > 0) visible = visible && dist < a.window;
    float s = ws.s[r * BN + c] * b.qk_scale;
    if (!a.draft && visible && dist < a.extent && row.valid) {
      // Sheared layout of attention_prologue (128-row query tiles).
      int32_t tile_end = (row.tok / 128 + 1) * 128;
      if (tile_end > b.q_len) tile_end = b.q_len;
      int32_t rel_base = (b.past + tile_end + 127) / 128 * 128 - e_pad;
      const uint16_t* rel_row =
          a.rel + row.token * a.stride_rel_t + (int64_t)row.head * e_pad - rel_base;
      s += half_bits_to_float(rel_row[key]) * LOG2E;
    }
    ws.s[r * BN + c] = visible ? s : -INFINITY;
  }
  if (t == 0) sm.redo = sm.rescale = 0;
}

// A row's reference for its probabilities: the first finite maximum, kept while the
// logits stay within `HEADROOM` (log2) above it. Probabilities then reach 2^HEADROOM, well
// inside fp16, and the accumulators are rescaled only on a larger jump. (With the running
// maximum as the reference, some row of a block has a new maximum in most iterations, and
// each one costs a round trip of all the accumulators through shared memory.)
#ifndef HEADROOM
#define HEADROOM 10.0f
#endif

// Lane `l`, for 16 logits of row `l % 16`: their maximum, and their probabilities
// relative to the row's reference, as fp16, with their sum.
template <int NW>
static DEV void phase_probs(Shared<NW>& sm, int t) {
  WarpShared& ws = sm.w[t / 32];
  int lane = t % 32, r = lane % ROWS, c0 = (lane / ROWS) * 16;
  float m_safe = ws.m[r] == -INFINITY ? 0.0f : ws.m[r];
  float best = -INFINITY, sum = 0.0f;
  for (int c = c0; c < c0 + 16; c++) {
    float logit = ws.s[r * BN + c];
    best = fmaxf(best, logit);
    float p = exp2f(logit - m_safe);
    sum += p;
    ws.p[r * BN + c] = float_to_half_bits(p);
  }
  ws.part_max[lane] = best;
  ws.part_sum[lane] = sum;
}

// A row whose reference holds adds its sum. Else it takes the new maximum as its
// reference and asks for the redo (`sm.redo`): the probabilities again, then
// `phase_state_redo`, and the accumulators rescaled if any row had some (`sm.rescale`).
template <int NW>
static DEV void phase_state(Shared<NW>& sm, int t) {
  WarpShared& ws = sm.w[t / 32];
  int r = t % 32;
  if (r >= ROWS) return;
  float part = fmaxf(ws.part_max[r], ws.part_max[r + ROWS]);
  float m = ws.m[r];
  if (part <= m + HEADROOM) {
    ws.alpha[r] = 1.0f;
    ws.l[r] += ws.part_sum[r] + ws.part_sum[r + ROWS];
    return;
  }
  // Nothing is accumulated before a row's first finite maximum.
  float alpha = m == -INFINITY ? 1.0f : exp2f(m - part);
  ws.alpha[r] = -alpha;
  ws.m[r] = part;
  sm.redo = 1;  // every writer stores the same value
  if (alpha != 1.0f) sm.rescale = 1;
}

template <int NW>
static DEV void phase_state_redo(Shared<NW>& sm, int t) {
  WarpShared& ws = sm.w[t / 32];
  int r = t % 32;
  if (r >= ROWS || ws.alpha[r] > 0.0f) return;
  ws.l[r] = ws.l[r] * -ws.alpha[r] + (ws.part_sum[r] + ws.part_sum[r + ROWS]);
}

template <int NW>
static DEV void phase_scale(Shared<NW>& sm, int t) {
  WarpShared& ws = sm.w[t / 32];
  int lane = t % 32;
  for (int i = lane * 8; i < lane * 8 + 8; i++) ws.s[i] *= fabsf(ws.alpha[i / 16]);
}

// acc += P V.
template <int NW>
static DEV void phase_pv(Shared<NW>& sm, Frags& f, int t) {
  WarpShared& ws = sm.w[t / 32];
  for (int kt = 0; kt < NT; kt++) load_a_row(f.pa[kt], ws.p + kt * 16, BN, t % 32);
  for (int dt = 0; dt < DT; dt++)
    for (int kt = 0; kt < NT; kt++)
      mma_row_b(f.acc[dt], f.pa[kt], sm.kv + kt * 16 * D + dt * 16, D, t % 32);
}

template <int NW>
static DEV void phase_out(const Args& a, const Block& b, Shared<NW>& sm, int dt, int t) {
  int w = t / 32, lane = t % 32;
  WarpShared& ws = sm.w[w];
  for (int i = lane * 8; i < lane * 8 + 8; i++) {
    int r = i / 16;
    Row row = row_of(a, b, w, r);
    if (!row.valid) continue;
    float l = ws.l[r];
    float o = ws.s[i] * 256.0f / (l == 0.0f ? 1.0f : l);
    int d = dt * 16 + i % 16;
    if (a.mode == MODE_PARTIAL) {
      int64_t part = ((int64_t)b.split * a.num_tokens + row.token) * a.num_heads + row.head;
      a.out[part * D + d] = o;
    } else {
      a.out[row.token * a.stride_out_t + row.head * a.stride_out_h + d] = o;
    }
  }
}

template <int NW>
static DEV void phase_lse(const Args& a, const Block& b, Shared<NW>& sm, int t) {
  int w = t / 32, r = t % 32;
  if (r >= ROWS) return;
  Row row = row_of(a, b, w, r);
  if (!row.valid) return;
  float l = sm.w[w].l[r];
  float lse2 = l == 0.0f ? -INFINITY : sm.w[w].m[r] + log2f(l);
  if (a.mode == MODE_PARTIAL) {
    a.lse[((int64_t)b.split * a.num_tokens + row.token) * a.num_heads + row.head] = lse2;
  } else {
    a.lse[row.head * a.stride_lse_h + row.token * a.stride_lse_t] = lse2 * LN2;
  }
}

#ifdef COUNT_RESCALES  // HOST_EMU: iterations that rescaled, of all (hi_sm75_rescales)
static long rescales, iterations;
#endif

#ifdef HOST_EMU
#define PHASE(call) \
  for (int t = 0; t < NW * 32; t++) { Lane& ln = lanes[t]; Frags& f = frags[t / 32]; \
    (void)ln; (void)f; call; }
#define WARP_PHASE(call) PHASE(call)
#define KERNEL_HEAD template <int NW> static void run_block(const Args& a, int bx, int by, int bz)
#define KERNEL_STATE \
  static Shared<NW> sm; static Lane lanes[NW * 32]; static Frags frags[NW];
#else
#define PHASE(call) { call; __syncthreads(); }
// What only the same warp reads next.
#define WARP_PHASE(call) { call; __syncwarp(); }
#define KERNEL_HEAD template <int NW> __global__ void rel_attention_kernel(const Args a)
// Dynamic shared memory: a kernel's static `__shared__` data stops at 48 KB, and the
// sixteen-warp block takes 64.5 KB (opted into at its first launch).
#define KERNEL_STATE \
  extern __shared__ __align__(32) unsigned char shared_bytes[]; \
  Shared<NW>& sm = *reinterpret_cast<Shared<NW>*>(shared_bytes); Lane ln; Frags f; \
  const int t = threadIdx.x, bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
#endif

KERNEL_HEAD {
  KERNEL_STATE
  Block b;
  if (!block_init(a, NW, bx, by, bz, b)) return;
  for (int w = 0; w < NW; w++) {
    PHASE(phase_q(a, b, sm, w, t))
    PHASE(phase_q_frags(sm, f, w, t))
  }
#ifdef COUNT_RESCALES
  iterations += b.num_iters;
#endif
  for (int i = 0; i < b.num_iters; i++) {
    const int n = b.n_lo + b.split + i * a.num_splits;
    PHASE(phase_load(a, b, sm, ln, n, t))
    if (!(ABLATE & NO_QK)) PHASE(phase_qk(sm, f, t))
    PHASE(phase_logits(a, b, sm, ln, n, t))
    if (!(ABLATE & NO_SOFTMAX)) {
      WARP_PHASE(phase_probs(sm, t))
      PHASE(phase_state(sm, t))
    }
    if (sm.redo && !ABLATE) {
      WARP_PHASE(phase_probs(sm, t))
      PHASE(phase_state_redo(sm, t))
    }
    if (sm.rescale && !ABLATE) {
#ifdef COUNT_RESCALES
      rescales++;
#endif
      for (int dt = 0; dt < DT; dt++) {
        PHASE(store_row(sm.w[t / 32].s, f.acc[dt], 16, t % 32))
        PHASE(phase_scale(sm, t))
        PHASE(load_acc_row(f.acc[dt], sm.w[t / 32].s, 16, t % 32))
      }
    }
    if (!(ABLATE & NO_PV)) PHASE(phase_pv(sm, f, t))
  }
  for (int dt = 0; dt < DT; dt++) {
    PHASE(store_row(sm.w[t / 32].s, f.acc[dt], 16, t % 32))
    PHASE(phase_out(a, b, sm, dt, t))
  }
  PHASE(phase_lse(a, b, sm, t))
}

#ifndef HOST_EMU
template <int NW>
static int launch(const Args& a, dim3 grid, cudaStream_t stream) {
  static bool opted_in = false;
  if (sizeof(Shared<NW>) > 48 * 1024 && !opted_in) {
    cudaError_t error = cudaFuncSetAttribute(
        rel_attention_kernel<NW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)sizeof(Shared<NW>));
    if (error != cudaSuccess) return (int)error;
    opted_in = true;
  }
  rel_attention_kernel<NW><<<grid, NW * 32, sizeof(Shared<NW>), stream>>>(a);
  return (int)cudaGetLastError();
}

// ---- Decode partials in registers (MODE_PARTIAL, a warp's 16 rows) ----------------------
// The phased kernel above exchanges everything through shared memory between ~10
// synchronized phases an iteration and reads Q and the relative logits element by
// element: a sliding-window layer's decode launch (one 32-key iteration a block) took
// ~50-70 us for ~2 MB of KV. Here a one-warp block keeps it all in registers, on
// mma.sync m16n8k8 (f16 inputs, f32 accumulators):
// - S = Q K^T: A = Q (16 rows x 8 dims), B = K^T (8 dims x 8 keys). Lane (g, t) (g = lane
//   / 4, t = lane % 4) reads dims [32t, 32t + 32) of rows g and g + 8 and of key g of each
//   8-key tile, and step kk uses its pair kk: a permutation of the dims applied to both
//   operands, so every load is 16 contiguous bytes.
// - The softmax runs on S's accumulators (rows g and g + 8, the quad's lanes sharing a
//   row), online over the iterations (running max and sum per row, O rescaled in
//   registers); probabilities rounded to fp16 as in the phased kernel, sums in fp32.
// - O += P V: the accumulators of S are the A fragments of P (keys as k). B = V (8 keys x 8
//   output columns): output column n of dim tile j is dim 16n + j, so lane (g, t) reads
//   dims [16g, 16g + 16) of keys 2t and 2t + 1 of each 8-key step (16 bytes a key).
// Same Args, partials and LSE (log2) as rel_attention_kernel's MODE_PARTIAL.
static DEV void mma_16x8x8(float* c, uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b));
}

static DEV uint32_t pack_half2(float lo, float hi) {
  return (uint32_t)float_to_half_bits(lo) | ((uint32_t)float_to_half_bits(hi) << 16);
}

static DEV const uint8_t* kv_row(const Args& a, const Block& b, const uint8_t* base, int32_t key) {
  int32_t page = a.block_table[(int64_t)b.req * a.stride_bt + (key >> a.page_shift)];
  return base + (int64_t)page * a.stride_kv_blk + (int64_t)(key & (a.page - 1)) * a.stride_kv_slot +
         (int64_t)b.kv_head * a.stride_kv_h;
}

__global__ void __launch_bounds__(32) rel_decode_kernel(const Args a) {
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  Block b;
  if (!block_init(a, 1, blockIdx.x, blockIdx.y, blockIdx.z, b)) return;
  const Row rows[2] = {row_of(a, b, 0, g), row_of(a, b, 0, g + 8)};
  // Q: dims [32t, 32t + 32) of rows g and g + 8, as 16 fp16 pairs each.
  uint32_t q[2][16];
  for (int h = 0; h < 2; h++) {
    const uint4* src = (const uint4*)(a.q + rows[h].token * a.stride_q_t + (int64_t)rows[h].head * D + 32 * t);
    for (int i = 0; i < 4; i++) {
      uint4 v = rows[h].valid ? src[i] : make_uint4(0, 0, 0, 0);
      q[h][4 * i] = v.x, q[h][4 * i + 1] = v.y, q[h][4 * i + 2] = v.z, q[h][4 * i + 3] = v.w;
    }
  }
  int32_t pos[2];
  const uint16_t* rel_row[2];
  const int32_t e_pad = a.extent + 256;
  for (int h = 0; h < 2; h++) {
    pos[h] = a.draft ? b.seqlen_k - 1 : b.past + rows[h].tok;
    // Sheared layout of attention_prologue (decode: one 128-row query tile).
    int32_t tile_end = (rows[h].tok / 128 + 1) * 128;
    if (tile_end > b.q_len) tile_end = b.q_len;
    int32_t rel_base = (b.past + tile_end + 127) / 128 * 128 - e_pad;
    rel_row[h] = a.rel + rows[h].token * a.stride_rel_t + (int64_t)rows[h].head * e_pad - rel_base;
  }
  float o[16][4];
  for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};

  for (int it = 0; it < b.num_iters; it++) {
    const int32_t n0 = (b.n_lo + b.split + it * a.num_splits) * BN;
    // Every load of the iteration first: K for key g of each 8-key tile, V for keys 2t and
    // 2t + 1 of each 8-key step, the relative logits of this lane's 16 (row, key) pairs.
    uint4 kr[4][2], vr[4][2];
    for (int j = 0; j < 4; j++) {
      const int32_t key = n0 + 8 * j + g;
      kr[j][0] = kr[j][1] = make_uint4(0, 0, 0, 0);
      if (key < b.seqlen_k) {
        const uint4* src = (const uint4*)(kv_row(a, b, a.k, key) + 32 * t);
        kr[j][0] = src[0], kr[j][1] = src[1];
      }
      for (int i = 0; i < 2; i++) {
        const int32_t vkey = n0 + 8 * j + 2 * t + i;
        vr[j][i] = vkey < b.seqlen_k ? *(const uint4*)(kv_row(a, b, a.v, vkey) + 16 * g)
                                     : make_uint4(0, 0, 0, 0);
      }
    }
    float bias[2][4][2];
    bool vis[2][4][2];
    for (int h = 0; h < 2; h++)
      for (int j = 0; j < 4; j++)
        for (int i = 0; i < 2; i++) {
          const int32_t key = n0 + 8 * j + 2 * t + i, dist = pos[h] - key;
          bool visible = dist >= 0 && key < b.seqlen_k && (a.window <= 0 || dist < a.window);
          vis[h][j][i] = visible;
          bias[h][j][i] = !a.draft && visible && dist < a.extent && rows[h].valid
                              ? half_bits_to_float(rel_row[h][key]) * LOG2E
                              : 0.0f;
        }
    // S = Q K^T.
    float s[4][4];
    for (int j = 0; j < 4; j++) {
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
      const uint32_t kw[8] = {kr[j][0].x, kr[j][0].y, kr[j][0].z, kr[j][0].w,
                              kr[j][1].x, kr[j][1].y, kr[j][1].z, kr[j][1].w};
      for (int kk = 0; kk < 16; kk++) {
        const uint32_t pair = (kk & 1) ? kw[kk >> 1] >> 16 : kw[kk >> 1] & 0xFFFFu;
        mma_16x8x8(s[j], q[0][kk], q[1][kk], decode2(pair));
      }
    }
    // Logits (log2 units), the block's max per row, probabilities.
    float mx[2] = {-INFINITY, -INFINITY};
    for (int j = 0; j < 4; j++)
      for (int e = 0; e < 4; e++) {
        const int h = e >> 1, i = e & 1;
        s[j][e] = vis[h][j][i] ? s[j][e] * b.qk_scale + bias[h][j][i] : -INFINITY;
        mx[h] = fmaxf(mx[h], s[j][e]);
      }
    float alpha[2], ref[2];
    for (int h = 0; h < 2; h++) {
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xFFFFFFFFu, mx[h], 1));
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xFFFFFFFFu, mx[h], 2));
      const float m_new = fmaxf(m[h], mx[h]);
      ref[h] = m_new == -INFINITY ? 0.0f : m_new;
      alpha[h] = exp2f(m[h] - ref[h]);  // 0 before the row's first finite logit
      m[h] = m_new;
    }
    uint32_t pa[4][2];
    float sum[2] = {0.0f, 0.0f};
    for (int j = 0; j < 4; j++) {
      float p[4];
      for (int e = 0; e < 4; e++) {
        p[e] = exp2f(s[j][e] - ref[e >> 1]);
        sum[e >> 1] += p[e];
      }
      pa[j][0] = pack_half2(p[0], p[1]);
      pa[j][1] = pack_half2(p[2], p[3]);
    }
    for (int h = 0; h < 2; h++) {
      sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 1);
      sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 2);
      l[h] = l[h] * alpha[h] + sum[h];
    }
    // O = O * alpha + P V.
    for (int jd = 0; jd < 16; jd++) {
      o[jd][0] *= alpha[0], o[jd][1] *= alpha[0], o[jd][2] *= alpha[1], o[jd][3] *= alpha[1];
      const uint32_t sel = (jd & 3) | ((4 + (jd & 3)) << 4);
      for (int j = 0; j < 4; j++) {
        const uint32_t* va = (const uint32_t*)&vr[j][0];
        const uint32_t* vb = (const uint32_t*)&vr[j][1];
        const uint32_t two = __byte_perm(va[jd >> 2], vb[jd >> 2], sel);
        mma_16x8x8(o[jd], pa[j][0], pa[j][1], decode2(two));
      }
    }
  }
  // Partials: out (S, T, H, D) holding O / l (times 2^8: V moved into fp16 as value * 2^-8),
  // LSE (S, T, H) in log2 units. Column n of dim tile jd is dim 16n + jd, so a lane's
  // columns 2t and 2t + 1 over the 16 tiles are dims [32t, 32t + 32) of its rows: stored
  // 16 bytes at a time (4-byte stores 512 bytes apart took half of a local layer's launch).
  for (int h = 0; h < 2; h++) {
    if (!rows[h].valid) continue;
    const int64_t part = ((int64_t)b.split * a.num_tokens + rows[h].token) * a.num_heads + rows[h].head;
    const float inv = 256.0f / (l[h] == 0.0f ? 1.0f : l[h]);
    float4* dst = (float4*)(a.out + part * D + 32 * t);
    for (int i = 0; i < 4; i++) {
      dst[i] = make_float4(o[4 * i][2 * h] * inv, o[4 * i + 1][2 * h] * inv,
                           o[4 * i + 2][2 * h] * inv, o[4 * i + 3][2 * h] * inv);
      dst[4 + i] = make_float4(o[4 * i][2 * h + 1] * inv, o[4 * i + 1][2 * h + 1] * inv,
                               o[4 * i + 2][2 * h + 1] * inv, o[4 * i + 3][2 * h + 1] * inv);
    }
    if (t == 0) a.lse[part] = l[h] == 0.0f ? -INFINITY : m[h] + log2f(l[h]);
  }
}

// ---- Prefill (MODE_OUT_LSE) in registers, K and V shared ---------------------------------
// The phased kernel above ran a 90k-token prefill's attention at ~7 TFLOPS (69% of that
// prefill on a 2080 Ti, whose fp16 tensor cores with fp32 accumulators reach ~45 in
// cuBLAS). Here, as in rel_decode_kernel, each warp keeps its 16 rows' Q, S, P and O in
// registers on mma.sync m16n8k8 with an online softmax; the block's warps share K and V
// through shared memory: BN_ keys an iteration, decoded to fp16 once (16-byte chunks
// XOR-swizzled by key, so that ldmatrix reads 8 keys without bank conflicts) and read with
// ldmatrix (K: the B fragments of S = Q K^T; V, transposed: those of O += P V). The next
// iteration's bytes are read into registers while this one computes. A tile that every row
// sees whole skips the mask: without relative logits (a full layer away from the diagonal)
// or, in a sliding-window layer, with them for every key. Same rows (tokens x GQA group),
// logits, output and LSE as rel_attention_kernel's MODE_OUT_LSE. A 2048-token chunk on a
// 2080 Ti: a full layer at 90k tokens 327 -> 67 ms (33 TFLOPS), a sliding-window layer
// 5.0 -> 1.2 ms. Blocks of 4 warps (two an SM: 32 KB of shared memory and up to 255
// registers a thread each), 64 keys an iteration for full layers and 32 for window ones.
template <int BN_>
struct PrefillShared {
  uint4 k[BN_ * 16];  // key j, fp16 chunk c (dims [8c, 8c + 8)) at j * 16 + (c ^ (j & 7))
  uint4 v[BN_ * 16];
};

static DEV void ldsm_x4(uint32_t (&r)[4], const uint4* p) {
  const uint32_t addr = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

static DEV void ldsm_x4_trans(uint32_t (&r)[4], const uint4* p) {
  const uint32_t addr = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

// 16 E4M3 bytes -> fp16 chunks 0 (dims [0, 8)) and 1 (dims [8, 16)).
static DEV void decode16(uint4 raw, uint4& c0, uint4& c1) {
  c0 = make_uint4(decode2(raw.x & 0xFFFFu), decode2(raw.x >> 16), decode2(raw.y & 0xFFFFu),
                  decode2(raw.y >> 16));
  c1 = make_uint4(decode2(raw.z & 0xFFFFu), decode2(raw.z >> 16), decode2(raw.w & 0xFFFFu),
                  decode2(raw.w >> 16));
}

template <int NW, int BN_, bool EARLY>
__global__ void __launch_bounds__(NW * 32) rel_prefill_kernel(const Args a) {
  constexpr int NTILE = BN_ / 8;                 // 8-key tiles an iteration
  constexpr int LD = BN_ * 8 / (NW * 32);        // 16-byte chunks of K (and of V) a thread
  static_assert(LD >= 1, "BN_ too small for the block");
  __shared__ PrefillShared<BN_> sm;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  Block b;
  b.kv_head = blockIdx.y;
  b.split = 0;
  b.req = blockIdx.z;
  b.q_start = a.cu_seqlens_q[b.req];
  b.q_len = a.cu_seqlens_q[b.req + 1] - b.q_start;
  b.group_inv = (65536 + a.group - 1) / a.group;
  b.tokens = (NW * ROWS) / a.group;
  b.first_tok = blockIdx.x * b.tokens;
  if (b.first_tok >= b.q_len) return;
  b.seqlen_k = a.seq_lens[b.req];
  b.past = b.seqlen_k - b.q_len;
  const int32_t last = b.first_tok + b.tokens < b.q_len ? b.first_tok + b.tokens : b.q_len;
  const int32_t pos_lo = a.draft ? b.seqlen_k - 1 : b.past + b.first_tok;
  const int32_t pos_hi = a.draft ? b.seqlen_k - 1 : b.past + last - 1;
  int32_t n_lo = 0;
  if (a.window > 0 && pos_lo - (a.window - 1) > 0) n_lo = (pos_lo - (a.window - 1)) / BN_;
  const int32_t n_hi = ((pos_hi + 1 < b.seqlen_k ? pos_hi + 1 : b.seqlen_k) + BN_ - 1) / BN_;
  b.qk_scale = a.softmax_scale * LOG2E * 256.0f;

  const Row rows[2] = {row_of(a, b, w, g), row_of(a, b, w, g + 8)};
  // Q as A fragments: dims [8c + 2t, 8c + 2t + 2) of rows g and g + 8, chunk c.
  uint32_t q[2][16];
  int32_t pos[2];
  const uint16_t* rel_row[2];
  const int32_t e_pad = a.extent + 256;
  for (int h = 0; h < 2; h++) {
    const uint32_t* src =
        (const uint32_t*)(a.q + rows[h].token * a.stride_q_t + (int64_t)rows[h].head * D) + t;
    for (int c = 0; c < 16; c++) q[h][c] = rows[h].valid ? src[4 * c] : 0u;
    pos[h] = a.draft ? b.seqlen_k - 1 : b.past + rows[h].tok;
    // Sheared layout of attention_prologue (128-row query tiles).
    int32_t tile_end = (rows[h].tok / 128 + 1) * 128;
    if (tile_end > b.q_len) tile_end = b.q_len;
    const int32_t rel_base = (b.past + tile_end + 127) / 128 * 128 - e_pad;
    rel_row[h] = a.rel + rows[h].token * a.stride_rel_t + (int64_t)rows[h].head * e_pad - rel_base;
  }
  float o[16][4];
  for (int c = 0; c < 16; c++) o[c][0] = o[c][1] = o[c][2] = o[c][3] = 0.0f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};  // l: this lane's part

  uint4 kraw[LD], vraw[LD];
  auto fetch = [&](int32_t n) {
    for (int i = 0; i < LD; i++) {
      const int idx = tid + i * NW * 32, j = idx >> 3, c = idx & 7;
      const int32_t key = n * BN_ + j;
      kraw[i] = vraw[i] = make_uint4(0, 0, 0, 0);
      if (key < b.seqlen_k) {
        kraw[i] = *(const uint4*)(kv_row(a, b, a.k, key) + 16 * c);
        vraw[i] = *(const uint4*)(kv_row(a, b, a.v, key) + 16 * c);
      }
    }
  };
  auto stash = [&]() {
    for (int i = 0; i < LD; i++) {
      const int idx = tid + i * NW * 32, j = idx >> 3, c = idx & 7, s = j & 7;
      uint4 c0, c1;
      decode16(kraw[i], c0, c1);
      sm.k[j * 16 + ((2 * c) ^ s)] = c0;
      sm.k[j * 16 + ((2 * c + 1) ^ s)] = c1;
      decode16(vraw[i], c0, c1);
      sm.v[j * 16 + ((2 * c) ^ s)] = c0;
      sm.v[j * 16 + ((2 * c + 1) ^ s)] = c1;
    }
  };
  if (n_lo < n_hi) {
    fetch(n_lo);
    stash();
  }
  __syncthreads();
  for (int32_t n = n_lo; n < n_hi; n++) {
    if (n + 1 < n_hi) fetch(n + 1);
    // What the tile needs, the same in the whole block: nothing but the scale (`plain`: every
    // row sees every key, none within the extent), the relative logits of every key
    // (`banded`: every row sees every key, all within the extent: a sliding-window layer's
    // inner tiles; with EARLY only), or the mask too. Relative logits are read two keys at once (an even key:
    // 4-byte aligned): with EARLY (sliding-window layers, where most tiles have them) before
    // the products, to hide the reads; else after them (full layers: 16 more registers live
    // across the products cost a block of 64 keys 4%).
    const int32_t k0 = n * BN_;
    const bool whole = k0 + BN_ - 1 <= pos_lo && k0 + BN_ <= b.seqlen_k &&
                       (a.window <= 0 || pos_hi - k0 < a.window);
    const bool plain = whole && (a.draft || pos_lo - (k0 + BN_ - 1) >= a.extent);
    const bool banded = EARLY && whole && !a.draft && pos_hi - k0 < a.extent;
    // Two keys' relative logits, if any of the two is visible within the extent.
    auto load_pair = [&](int h, int nt) -> uint32_t {
      const int32_t key = k0 + 8 * nt + 2 * t;
      bool need = banded;
      if (!plain && !banded)
        for (int i = 0; i < 2; i++) {
          const int32_t dist = pos[h] - (key + i);
          need = need || (dist >= 0 && dist < a.extent && key + i < b.seqlen_k &&
                          (a.window <= 0 || dist < a.window));
        }
      need = need && !plain && !a.draft && rows[h].valid;
      return need ? *(const uint32_t*)(rel_row[h] + key) : 0u;
    };
    uint32_t pair[2][NTILE];
    if (EARLY)
      for (int h = 0; h < 2; h++)
        for (int nt = 0; nt < NTILE; nt++) pair[h][nt] = load_pair(h, nt);
    // S = Q K^T: ldmatrix matrix i of a call holds dim chunk 4cq + i of 8 keys.
    float s[NTILE][4];
    for (int nt = 0; nt < NTILE; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
    for (int cq = 0; cq < 4; cq++) {
      uint32_t kb[NTILE][4];
      for (int nt = 0; nt < NTILE; nt++) {
        const int j = 8 * nt + (lane & 7), c = 4 * cq + (lane >> 3);
        ldsm_x4(kb[nt], &sm.k[j * 16 + (c ^ (lane & 7))]);
      }
      for (int i = 0; i < 4; i++)
        for (int nt = 0; nt < NTILE; nt++)
          mma_16x8x8(s[nt], q[0][4 * cq + i], q[1][4 * cq + i], kb[nt][i]);
    }
    // Logits (log2 units): scale, relative logits, mask.
    if (plain) {
      for (int nt = 0; nt < NTILE; nt++)
        for (int e = 0; e < 4; e++) s[nt][e] *= b.qk_scale;
    } else if (banded) {
      for (int h = 0; h < 2; h++)
        for (int nt = 0; nt < NTILE; nt++)
          for (int i = 0; i < 2; i++) {
            const float bias = rows[h].valid
                                   ? half_bits_to_float((uint16_t)(pair[h][nt] >> (16 * i))) * LOG2E
                                   : 0.0f;
            float& x = s[nt][2 * h + i];
            x = x * b.qk_scale + bias;
          }
    } else {
      for (int h = 0; h < 2; h++)
        for (int nt = 0; nt < NTILE; nt++) {
          const int32_t key = k0 + 8 * nt + 2 * t;
          const uint32_t two = EARLY ? pair[h][nt] : load_pair(h, nt);
          for (int i = 0; i < 2; i++) {
            const int32_t dist = pos[h] - (key + i);
            const bool vis =
                dist >= 0 && key + i < b.seqlen_k && (a.window <= 0 || dist < a.window);
            const float bias =
                vis && dist < a.extent && !a.draft && rows[h].valid
                    ? half_bits_to_float((uint16_t)(two >> (16 * i))) * LOG2E
                    : 0.0f;
            float& x = s[nt][2 * h + i];
            x = vis ? x * b.qk_scale + bias : -INFINITY;
          }
        }
    }
    // Online softmax: the rows' max over the quad, probabilities as fp16 A fragments.
    float mx[2] = {-INFINITY, -INFINITY};
    for (int nt = 0; nt < NTILE; nt++)
      for (int e = 0; e < 4; e++) mx[e >> 1] = fmaxf(mx[e >> 1], s[nt][e]);
    float alpha[2], ref[2];
    for (int h = 0; h < 2; h++) {
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xFFFFFFFFu, mx[h], 1));
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xFFFFFFFFu, mx[h], 2));
      const float m_new = fmaxf(m[h], mx[h]);
      ref[h] = m_new == -INFINITY ? 0.0f : m_new;
      alpha[h] = exp2f(m[h] - ref[h]);  // 0 before the row's first finite logit
      m[h] = m_new;
    }
    uint32_t pa[NTILE][2];
    float sum[2] = {0.0f, 0.0f};
    for (int nt = 0; nt < NTILE; nt++) {
      float p[4];
      for (int e = 0; e < 4; e++) {
        p[e] = exp2f(s[nt][e] - ref[e >> 1]);
        sum[e >> 1] += p[e];
      }
      pa[nt][0] = pack_half2(p[0], p[1]);
      pa[nt][1] = pack_half2(p[2], p[3]);
    }
    l[0] = l[0] * alpha[0] + sum[0];
    l[1] = l[1] * alpha[1] + sum[1];
    for (int c = 0; c < 16; c++)
      o[c][0] *= alpha[0], o[c][1] *= alpha[0], o[c][2] *= alpha[1], o[c][3] *= alpha[1];
    // O += P V: ldmatrix (transposed) matrix i of a call holds dim chunk 4cq + i of 8 keys.
    for (int kc = 0; kc < NTILE; kc++)
      for (int cq = 0; cq < 4; cq++) {
        uint32_t vb[4];
        const int j = 8 * kc + (lane & 7), c = 4 * cq + (lane >> 3);
        ldsm_x4_trans(vb, &sm.v[j * 16 + (c ^ (lane & 7))]);
        for (int i = 0; i < 4; i++) mma_16x8x8(o[4 * cq + i], pa[kc][0], pa[kc][1], vb[i]);
      }
    __syncthreads();
    if (n + 1 < n_hi) stash();
    __syncthreads();
  }
  // Output (T, H, D) fp32 holding O / l (times 2^8: V moved into fp16 as value * 2^-8) and
  // the natural-log LSE (H, T), by strides.
  for (int h = 0; h < 2; h++) {
    l[h] += __shfl_xor_sync(0xFFFFFFFFu, l[h], 1);
    l[h] += __shfl_xor_sync(0xFFFFFFFFu, l[h], 2);
  }
  for (int h = 0; h < 2; h++) {
    if (!rows[h].valid) continue;
    const float denom = l[h] == 0.0f ? 1.0f : l[h];
    float* dst = a.out + rows[h].token * a.stride_out_t + (int64_t)rows[h].head * a.stride_out_h;
    for (int c = 0; c < 16; c++)
      *(float2*)(dst + 8 * c + 2 * t) =
          make_float2(o[c][2 * h] * 256.0f / denom, o[c][2 * h + 1] * 256.0f / denom);
    if (t == 0) {
      const float lse2 = l[h] == 0.0f ? -INFINITY : m[h] + log2f(l[h]);
      a.lse[(int64_t)rows[h].head * a.stride_lse_h + rows[h].token * a.stride_lse_t] = lse2 * LN2;
    }
  }
}

template <int NW, int BN_, bool EARLY>
static int launch_prefill_as(const Args& a, dim3 grid, cudaStream_t stream) {
  static bool configured = false;
  if (!configured) {
    // Two 32 KB blocks an SM need Turing's whole 64 KB of shared memory.
    cudaError_t error = cudaFuncSetAttribute(rel_prefill_kernel<NW, BN_, EARLY>,
                                             cudaFuncAttributePreferredSharedMemoryCarveout,
                                             (int)cudaSharedmemCarveoutMaxShared);
    if (error != cudaSuccess) return (int)error;
    configured = true;
  }
  rel_prefill_kernel<NW, BN_, EARLY><<<grid, NW * 32, 0, stream>>>(a);
  return (int)cudaGetLastError();
}

template <int NW, int BN_>
static int launch_prefill(const Args& a, dim3 grid, cudaStream_t stream) {
  return a.window > 0 ? launch_prefill_as<NW, BN_, true>(a, grid, stream)
                      : launch_prefill_as<NW, BN_, false>(a, grid, stream);
}
#endif

extern "C" {
// `tiles`: blocks along the query tokens (`warps * 16 / group` tokens each); `warps` 1, 2, 4, 8 or 16.
#ifdef HOST_EMU
int hi_sm75_rel_attention(const Args* a, int num_reqs, int tiles, int warps, void*) {
  for (int bz = 0; bz < num_reqs; bz++)
    for (int by = 0; by < a->num_kv_heads * a->num_splits; by++)
      for (int bx = 0; bx < tiles; bx++) {
        if (warps == 1) run_block<1>(*a, bx, by, bz);
        else if (warps == 2) run_block<2>(*a, bx, by, bz);
        else if (warps == 4) run_block<4>(*a, bx, by, bz);
        else if (warps == 8) run_block<8>(*a, bx, by, bz);
        else run_block<16>(*a, bx, by, bz);
      }
  return 0;
}
#else
int hi_sm75_rel_attention(const Args* a, int num_reqs, int tiles, int warps, void* stream) {
  dim3 grid(tiles, a->num_kv_heads * a->num_splits, num_reqs);
  cudaStream_t s = (cudaStream_t)stream;
  switch (warps) {
    case 1: return launch<1>(*a, grid, s);
    case 2: return launch<2>(*a, grid, s);
    case 4: return launch<4>(*a, grid, s);
    case 8: return launch<8>(*a, grid, s);
    default: return launch<16>(*a, grid, s);
  }
}
#endif
int hi_sm75_abi(void) { return 6; }
#ifndef HOST_EMU
// rel_decode_kernel: MODE_PARTIAL only, one-warp blocks of 16 rows (`tiles` along the tokens).
int hi_sm75_rel_decode(const Args* a, int num_reqs, int tiles, void* stream) {
  if (a->mode != MODE_PARTIAL || a->group > ROWS) return -1;
  dim3 grid(tiles, a->num_kv_heads * a->num_splits, num_reqs);
  rel_decode_kernel<<<grid, 32, 0, (cudaStream_t)stream>>>(*a);
  return (int)cudaGetLastError();
}
int hi_sm75_rel_decode_abi(void) { return 1; }
// rel_prefill_kernel: MODE_OUT_LSE only (one split), blocks of `warps` (4 or 8) warps of 16
// rows (`tiles` along the tokens, `warps * 16 / group` tokens each), `keys` (32 or 64) keys
// an iteration.
int hi_sm75_rel_prefill(const Args* a, int num_reqs, int tiles, int warps, int keys, void* stream) {
  if (a->mode != MODE_OUT_LSE || a->num_splits != 1 || a->group > ROWS) return -1;
  dim3 grid(tiles, a->num_kv_heads, num_reqs);
  cudaStream_t s = (cudaStream_t)stream;
  if (warps == 4 && keys == 64) return launch_prefill<4, 64>(*a, grid, s);
  if (warps == 4 && keys == 32) return launch_prefill<4, 32>(*a, grid, s);
  if (warps == 8 && keys == 64) return launch_prefill<8, 64>(*a, grid, s);
  if (warps == 8 && keys == 32) return launch_prefill<8, 32>(*a, grid, s);
  return -1;
}
int hi_sm75_rel_prefill_abi(void) { return 1; }
#endif
#ifdef COUNT_RESCALES
void hi_sm75_rescales(long* out) { out[0] = rescales; out[1] = iterations; }
#endif
}
