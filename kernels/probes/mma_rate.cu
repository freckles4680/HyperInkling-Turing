// Raw tensor-core rate of the card: mma.sync m16n8k8 in registers, with fp16 and with fp32
// accumulators. Nothing of the model in it. On the 2080 Ti as shipped: fp16 accumulate
// 115-123 TFLOPS, fp32 accumulate 58-61 at 1830-1860 MHz (2026-11-30; 93 and 47 the day
// before, in a state of the card that was not recorded). GeForce cards run the second
// at half rate: the 2:1 is the thing to watch, the level moves with the card's state.
// The check to run before and after anything that claims to change that (gpu-unlock,
// FOLLOWUPS.md): the fp32 lines must reach the fp16 ones, or nothing was gained.
// The first lines of a run from idle read low (the clock is still rising): run it twice.
//   $CUDA_HOME/bin/nvcc -arch=sm_75 -O3 -o /tmp/mma_rate kernels/probes/mma_rate.cu && /tmp/mma_rate
//   (with -ccbin g++-15 where the default gcc is 16, which nvcc 13.3 rejects)
// The GPU must be idle (no server): it takes every SM for about ten seconds.
#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cuda_runtime.h>
template <bool F16, int U>
__global__ void k(int iters, float* out) {
  uint32_t a0 = 0x3c003c00u + threadIdx.x, a1 = 0x3c003c00u, b = 0x00010001u;  // b tiny
  uint32_t c16[U][2]; float c32[U][4];
  for (int u = 0; u < U; u++) { c16[u][0] = c16[u][1] = 0; for (int j = 0; j < 4; j++) c32[u][j] = 0; }
  for (int i = 0; i < iters; i++) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      if (F16)
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
          : "=r"(c16[u][0]), "=r"(c16[u][1]) : "r"(a0), "r"(a1), "r"(b), "r"(c16[u][0]), "r"(c16[u][1]));
      else
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
          : "=f"(c32[u][0]), "=f"(c32[u][1]), "=f"(c32[u][2]), "=f"(c32[u][3])
          : "r"(a0), "r"(a1), "r"(b), "f"(c32[u][0]), "f"(c32[u][1]), "f"(c32[u][2]), "f"(c32[u][3]));
    }
  }
  float s = 0;
  for (int u = 0; u < U; u++) s += c32[u][0] + (float)c16[u][0];
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}
template <bool F16, int U> void run(const char* name, int threads) {
  float* out; cudaMalloc(&out, 4);
  int blocks = 68 * 16, iters = 200000;
  k<F16, U><<<blocks, threads>>>(1000, out); cudaDeviceSynchronize();
  auto t = std::chrono::steady_clock::now();
  k<F16, U><<<blocks, threads>>>(iters, out); cudaDeviceSynchronize();
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
  double flops = 2.0 * 16 * 8 * 8 * U * (double)iters * blocks * (threads / 32);
  printf("%s, %d accumulators a warp, %d threads a block: %.1f TFLOPS\n", name, U, threads, flops / s / 1e12);
}
int main() {
  for (int th : {128, 256}) {
    run<true, 4>("fp16 accumulate", th); run<true, 8>("fp16 accumulate", th);
    run<false, 4>("fp32 accumulate", th); run<false, 8>("fp32 accumulate", th);
  }
}
