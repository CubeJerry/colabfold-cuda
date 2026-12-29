// OFold Move-37 Pairformer BF16 In-Place Residual + Transpose-Free Pair-Bridge Fusion (-DLF_OFOLD_PAIRFUSE80=1).
//
// Targets pure [T, T, 512] BF16 pair-tensor HBM traffic across Pairformer, Confidence Pairformer, MSA pairUpdate,
// and denoiser conditioner pair transitions:
//   1. Warp-register C=512 LayerNorm (16 elems/lane, 128-bit coalesced uint4 loads/stores, 0 B SMEM).
//   2. Fused triMult epilogue (triOutGateAdd + next sub-block LN->half in-place, reusing x buffer with 0 B extra VRAM).
//   3. FP16-input 64x64 128B-coalesced bank-conflict-free triGatePerm16HalfK + uint2-coalesced triTransposeLnToHalf128VecK.
//   4. Fused triAttnStart residual-add + transpose + triAttnEnd LN->half (eliminates permK<bf16,bf16>, eliminates
//      triAttnEnd LN, and cuts peak N=1000 VRAM by ~1.0 GB by removing the transposed zt allocation).
//   5. Fused triAttn gate-sigmoid-to-half (FP16 gate & output projections) + vectorized addTransposed (and fused
//      addTransposed + maskLn into float h when P <= 262,144, i.e. T <= 512, eliminating maskRowsK + lnK<float,float>).
//   6. Fused pair MoE maskRows + LN (maskLnBf16ToFloat512K) and fused residual-add + dual LN->half epilogue
//      (producing pair_attention's bias page-by-page with 0 B full zn alloc + next block's triMultOut LN->half).
//
// Portability & safety:
//   - Compile-time opt-in via -DLF_OFOLD_PAIRFUSE80=1 (default 0).
//   - CUDA 12.8 clean: explicit __nv_bfloat16 / half / float template args on every <<<...>>> launch.
//   - sm_75..sm_120a clean (no unguarded sm_80-only PTX; uses portable cvtBf16x2).
//   - 100% CUDA Graph capture safe, compile-time gated only, job-safe, free-memory-independent dispatch.
#pragma once
#include "ofold_net.cuh"

// Wave-8 Move-37: Direct half* MoE bridge (MODE=3 triAttnEnd + masked half* LN; 0 off, 1 all sm_80+, 2 Ampere only).
#ifndef LF_OFOLD_HALF_MOE_BRIDGE
#define LF_OFOLD_HALF_MOE_BRIDGE 0
#endif

#ifndef LF_OFOLD_PAIRFUSE80_V3
#define LF_OFOLD_PAIRFUSE80_V3 1
#endif
#ifndef LF_OFOLD_PAIRFUSE80_V2
#define LF_OFOLD_PAIRFUSE80_V2 0
#endif
#if LF_OFOLD_PAIRFUSE80_V3 && !LF_OFOLD_PAIRFUSE80_V2
#undef LF_OFOLD_PAIRFUSE80_V2
#define LF_OFOLD_PAIRFUSE80_V2 1
#endif
#ifndef LF_OFOLD_PAIRFUSE80_I8
#define LF_OFOLD_PAIRFUSE80_I8 0
#endif
// Wave-8 Move-37: V3 bridge unlock for N >= 128 (0 off, 1 all sm_80+, 2 Ampere only).
#ifndef LF_OFOLD_PAIRFUSE80_V3_ALLN
#define LF_OFOLD_PAIRFUSE80_V3_ALLN 0
#endif
#ifndef LF_OFOLD_PAIRFUSE80
#define LF_OFOLD_PAIRFUSE80 (LF_OFOLD_PAIRFUSE80_V3 || LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8)
#endif

#if LF_OFOLD_PAIRFUSE80
#define PF80_HAS_LIN_I8 (LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3)
#include <algorithm>
#include <map>
#include <tuple>
#include <vector>
namespace ofo {
namespace pairfuse80 {

// ---------------------------------------------------------------- Pre-quantized INT8 GEMM bridge
// Works standalone today via lin80::tryLinI8PreQuant (when LF_OFOLD_LIN80_I8* is enabled).
inline bool canPreQuantI8(size_t rows, int in, int out) {
#if LF_OFOLD_PAIRFUSE80_I8 && PF80_HAS_LIN_I8
  return !EXACT && lin80::i8Eligible(rows, in, out);
#else
  (void)rows; (void)in; (void)out;
  return false;
#endif
}

template <class TOUT>
inline bool gemmPreQuantI8(const int8_t* x8, const float* xSc, const half* wH, TOUT* Y,
                           size_t rows, int in, int out, const float* bias = nullptr,
                           float beta = 0.f, int ldy = 0) {
#if LF_OFOLD_PAIRFUSE80_I8 && PF80_HAS_LIN_I8
  return lin80::tryLinI8PreQuant<TOUT>(x8, xSc, wH, Y, rows, in, out, bias, beta, ldy);
#else
  (void)x8; (void)xSc; (void)wH; (void)Y; (void)rows; (void)in; (void)out; (void)bias; (void)beta; (void)ldy;
  return false;
#endif
}

// ---------------------------------------------------------------- portable FP16-out & batched FP16 GEMM helpers
inline void gemmHalfOutRaw80(const half* X, const half* wH, half* Y, size_t rows, int in, int out,
                             int ldx = 0, int ldy = 0, int ldw = 0) {
  if (!rows || !out) return;
#if LF_OFOLD_LIN80 || PF80_HAS_LIN_I8
  lin80::gemmHalfOutRaw(X, wH, Y, rows, in, out, ldx, ldy, ldw);
  return;
#else
  const float one = 1.f, zero_ = 0.f;
  ldx = ldx ? ldx : in;
  ldy = ldy ? ldy : out;
  ldw = ldw ? ldw : in;
  const size_t step = (size_t)1 << 30;
  for (size_t r0 = 0; r0 < rows; r0 += step) {
    const int n = (int)std::min(step, rows - r0);
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, wH, CUDA_R_16F, ldw, X + r0 * ldx, CUDA_R_16F, ldx,
                    &zero_, Y + r0 * ldy, CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
#endif
}

inline void gemmHalfOut80(const half* X, const Wp& w, half* Y, size_t rows, int in, int out,
                          int ldx = 0, int ldy = 0, int ldw = 0) {
  gemmHalfOutRaw80(X, w.h, Y, rows, in, out, ldx, ldy, ldw);
}

inline void bgemm16_80(const half* A, const half* B, float* C, int m, int n, int k, int batch,
                       long long sA, long long sB, long long sC, bool transA, bool transB,
                       int lda, int ldb, int ldc) {
  if (!m || !n || !k || !batch) return;
  const float one = 1.f, zero_ = 0.f;
  CB(cublasGemmStridedBatchedEx(H, transB ? CUBLAS_OP_T : CUBLAS_OP_N, transA ? CUBLAS_OP_T : CUBLAS_OP_N,
                                n, m, k, &one, B, CUDA_R_16F, ldb, sB, A, CUDA_R_16F, lda, sA, &zero_,
                                C, CUDA_R_32F, ldc, sC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// ---------------------------------------------------------------- device unpack / pack helpers
__device__ __forceinline__ void unpackBf16x4(uint2 u, float& f0, float& f1, float& f2, float& f3) {
  f0 = __uint_as_float(u.x << 16);
  f1 = __uint_as_float(u.x & 0xffff0000u);
  f2 = __uint_as_float(u.y << 16);
  f3 = __uint_as_float(u.y & 0xffff0000u);
}

__device__ __forceinline__ uint2 packBf16x4(float f0, float f1, float f2, float f3) {
  uint2 u;
  u.x = cvtBf16x2(f1, f0);
  u.y = cvtBf16x2(f3, f2);
  return u;
}

__device__ __forceinline__ void unpackHalfx4(uint2 u, float& f0, float& f1, float& f2, float& f3) {
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

__device__ __forceinline__ uint2 packHalfx4(float f0, float f1, float f2, float f3) {
  const half2 a = __floats2half2_rn(f0, f1);
  const half2 b = __floats2half2_rn(f2, f3);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&a);
  u.y = *reinterpret_cast<const uint32_t*>(&b);
  return u;
}

__device__ __forceinline__ float warpSum32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

#if LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8
__device__ __forceinline__ uint32_t warpMaxU32(uint32_t v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ void unpackBf16x8(uint4 u, float* f) {
  f[0] = __uint_as_float(u.x << 16);
  f[1] = __uint_as_float(u.x & 0xffff0000u);
  f[2] = __uint_as_float(u.y << 16);
  f[3] = __uint_as_float(u.y & 0xffff0000u);
  f[4] = __uint_as_float(u.z << 16);
  f[5] = __uint_as_float(u.z & 0xffff0000u);
  f[6] = __uint_as_float(u.w << 16);
  f[7] = __uint_as_float(u.w & 0xffff0000u);
}

__device__ __forceinline__ uint4 packBf16x8(const float* f) {
  uint4 u;
  u.x = cvtBf16x2(f[1], f[0]);
  u.y = cvtBf16x2(f[3], f[2]);
  u.z = cvtBf16x2(f[5], f[4]);
  u.w = cvtBf16x2(f[7], f[6]);
  return u;
}

__device__ __forceinline__ void unpackHalfx8(uint4 u, float* f) {
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  const float2 c = __half22float2(*reinterpret_cast<const half2*>(&u.z));
  const float2 d = __half22float2(*reinterpret_cast<const half2*>(&u.w));
  f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
  f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}

__device__ __forceinline__ uint4 packHalfx8(const float* f) {
  const half2 a = __floats2half2_rn(f[0], f[1]);
  const half2 b = __floats2half2_rn(f[2], f[3]);
  const half2 c = __floats2half2_rn(f[4], f[5]);
  const half2 d = __floats2half2_rn(f[6], f[7]);
  uint4 u;
  u.x = *reinterpret_cast<const uint32_t*>(&a);
  u.y = *reinterpret_cast<const uint32_t*>(&b);
  u.z = *reinterpret_cast<const uint32_t*>(&c);
  u.w = *reinterpret_cast<const uint32_t*>(&d);
  return u;
}

__device__ __forceinline__ uint32_t q4s8FastPF(float a, float b, float c, float d, float s) {
  auto rb = [](float v) -> uint32_t { return __float_as_uint(v + 12582912.f) & 255u; };
  return rb(a * s) | (rb(b * s) << 8) | (rb(c * s) << 16) | (rb(d * s) << 24);
}

// Applies LN affine (y[i] = v[i] * inv (* w) (+ b)) using 128-bit float4 loads of w/b.
// Lane layout: k in {0, 1}, idx = k * 32 + lane -> 8 consecutive elements at c = idx * 8.
__device__ __forceinline__ void applyLnAffine512(float (&y)[16], const float (&v)[16], float inv,
                                                 const float* __restrict__ w, const float* __restrict__ b, int lane) {
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int c = (k * 32 + lane) * 8;
    float* yd = y + k * 8;
    const float* vs = v + k * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) yd[i] = vs[i] * inv;
    if (w) {
      if ((((uintptr_t)w) & 15u) == 0) {
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + c));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + c + 4));
        yd[0] *= w0.x; yd[1] *= w0.y; yd[2] *= w0.z; yd[3] *= w0.w;
        yd[4] *= w1.x; yd[5] *= w1.y; yd[6] *= w1.z; yd[7] *= w1.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) yd[i] *= __ldg(w + c + i);
      }
    }
    if (b) {
      if ((((uintptr_t)b) & 15u) == 0) {
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(b + c));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(b + c + 4));
        yd[0] += b0.x; yd[1] += b0.y; yd[2] += b0.z; yd[3] += b0.w;
        yd[4] += b1.x; yd[5] += b1.y; yd[6] += b1.z; yd[7] += b1.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) yd[i] += __ldg(b + c + i);
      }
    }
  }
}

// Quantizes 16 elements/lane (512 elements/warp) directly from registers -> (int8_t[512], float scale)
// with strict Rule-1 NaN/Inf propagation (uMax >= 0x7f800000u -> qNaN scale, zeros in int8).
__device__ __forceinline__ void quantReg512ToI8(const float (&y)[16], int8_t* __restrict__ dstRow,
                                                float* __restrict__ dstSc, size_t row, int lane) {
  uint32_t uMax = 0u;
#pragma unroll
  for (int i = 0; i < 16; ++i) uMax = max(uMax, __float_as_uint(y[i]) & 0x7fffffffu);
  uMax = warpMaxU32(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool tiny = (uMax <= 0x0d800000u);
  const bool ok = (!nonFin) && (!tiny);
  const float mx = __uint_as_float(uMax);
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (lane == 0) dstSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(dstRow);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    uint2 q = make_uint2(0u, 0u);
    if (ok) {
      const float* ys = y + k * 8;
      q.x = q4s8FastPF(ys[0], ys[1], ys[2], ys[3], qSc);
      q.y = q4s8FastPF(ys[4], ys[5], ys[6], ys[7], qSc);
    }
    dst8[k * 32 + lane] = q;
  }
}

// Fused H=4 triangle-attention bias projection directly from normalized register vector y[16].
// Writes either transposed/scaled biasTH[h, rowI, colJ] = half(dot * kLog2e) (with [T..Tpad) zero-pad)
// or row-major float biasF[linearRow, 0..3].
__device__ __forceinline__ void projectBiasH4FromReg512(const float (&y)[16], const half* __restrict__ biasW,
                                                        half* __restrict__ biasTH, float* __restrict__ biasF,
                                                        int rowI, int colJ, int T, int Tpad, size_t linearRow, int lane) {
  constexpr float kLog2e = 1.4426950408889634f;
  float dot[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const uint4* __restrict__ bw = reinterpret_cast<const uint4*>(biasW + (size_t)h * 512u);
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      float wf[8];
      unpackHalfx8(__ldg(bw + k * 32 + lane), wf);
      const float* ys = y + k * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc = fmaf(ys[i], wf[i], acc);
    }
    dot[h] = warpSum32(acc);
  }
  if (biasTH) {
    const size_t headStride = (size_t)T * (size_t)Tpad;
    if (lane == 0) {
      const size_t cell = (size_t)rowI * (size_t)Tpad + (size_t)colJ;
      biasTH[0u * headStride + cell] = __float2half_rn(dot[0] * kLog2e);
      biasTH[1u * headStride + cell] = __float2half_rn(dot[1] * kLog2e);
      biasTH[2u * headStride + cell] = __float2half_rn(dot[2] * kLog2e);
      biasTH[3u * headStride + cell] = __float2half_rn(dot[3] * kLog2e);
    }
    if (colJ == T - 1 && T < Tpad && lane < 4) {
      half* __restrict__ padDst = biasTH + (size_t)lane * headStride + (size_t)rowI * (size_t)Tpad;
      const half zH = __float2half_rn(0.f);
      for (int jj = T; jj < Tpad; ++jj) padDst[jj] = zH;
    }
  } else if (biasF && lane == 0) {
    *reinterpret_cast<float4*>(biasF + linearRow * 4u) = make_float4(dot[0], dot[1], dot[2], dot[3]);
  }
}

// Fused pair_attention bias projection (paH <= 16) directly from normalized register vector a[16].
// Processes 4 heads at a time to keep register pressure tiny (<= 4 extra accumulators, 0 B spills).
__device__ __forceinline__ void projectPaBiasFromReg512(const float (&a)[16], const half* __restrict__ paBiasW,
                                                        float* __restrict__ paBiasOut, size_t row, int paH, int lane) {
  float* __restrict__ dst = paBiasOut + row * (size_t)paH;
  for (int h0 = 0; h0 < paH; h0 += 4) {
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    const bool v1 = (h0 + 1 < paH);
    const bool v2 = (h0 + 2 < paH);
    const bool v3 = (h0 + 3 < paH);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx = k * 32 + lane;
      const float* as = a + k * 8;
      {
        float wf[8];
        unpackHalfx8(__ldg(reinterpret_cast<const uint4*>(paBiasW + (size_t)(h0 + 0) * 512u) + idx), wf);
#pragma unroll
        for (int i = 0; i < 8; ++i) d0 = fmaf(as[i], wf[i], d0);
      }
      if (v1) {
        float wf[8];
        unpackHalfx8(__ldg(reinterpret_cast<const uint4*>(paBiasW + (size_t)(h0 + 1) * 512u) + idx), wf);
#pragma unroll
        for (int i = 0; i < 8; ++i) d1 = fmaf(as[i], wf[i], d1);
      }
      if (v2) {
        float wf[8];
        unpackHalfx8(__ldg(reinterpret_cast<const uint4*>(paBiasW + (size_t)(h0 + 2) * 512u) + idx), wf);
#pragma unroll
        for (int i = 0; i < 8; ++i) d2 = fmaf(as[i], wf[i], d2);
      }
      if (v3) {
        float wf[8];
        unpackHalfx8(__ldg(reinterpret_cast<const uint4*>(paBiasW + (size_t)(h0 + 3) * 512u) + idx), wf);
#pragma unroll
        for (int i = 0; i < 8; ++i) d3 = fmaf(as[i], wf[i], d3);
      }
    }
    d0 = warpSum32(d0);
    if (v1) d1 = warpSum32(d1);
    if (v2) d2 = warpSum32(d2);
    if (v3) d3 = warpSum32(d3);
    if (lane == 0) {
      if (v3) {
        dst[h0 + 0] = d0; dst[h0 + 1] = d1; dst[h0 + 2] = d2; dst[h0 + 3] = d3;
      } else {
        dst[h0 + 0] = d0;
        if (v1) dst[h0 + 1] = d1;
        if (v2) dst[h0 + 2] = d2;
      }
    }
  }
}
#endif  // LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8

// ---------------------------------------------------------------- Kernel 1: Standalone C=512 BF16 -> Half LN
// 1 warp per row, 4 x uint2 (16 elements/lane = 512 elements/warp), 100% coalesced 256B loads/stores, 0 B SMEM.
__global__ void __launch_bounds__(128)
lnBf16ToHalf512K(const __nv_bfloat16* __restrict__ x, half* __restrict__ y, size_t rows,
                 const float* __restrict__ w, const float* __restrict__ b, float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = threadIdx.x & 31;
  const uint2* __restrict__ xr = reinterpret_cast<const uint2*>(x + r * 512u);
  uint2* __restrict__ yr = reinterpret_cast<uint2*>(y + r * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint2 u = xr[k * 32 + lane];
    unpackBf16x4(u, v[k * 4 + 0], v[k * 4 + 1], v[k * 4 + 2], v[k * 4 + 3]);
    s += (v[k * 4 + 0] + v[k * 4 + 1]) + (v[k * 4 + 2] + v[k * 4 + 3]);
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = (k * 32 + lane) * 4;
    float o0 = v[k * 4 + 0] * inv;
    float o1 = v[k * 4 + 1] * inv;
    float o2 = v[k * 4 + 2] * inv;
    float o3 = v[k * 4 + 3] * inv;
    if (w) { o0 *= w[c + 0]; o1 *= w[c + 1]; o2 *= w[c + 2]; o3 *= w[c + 3]; }
    if (b) { o0 += b[c + 0]; o1 += b[c + 1]; o2 += b[c + 2]; o3 += b[c + 3]; }
    yr[k * 32 + lane] = packHalfx4(o0, o1, o2, o3);
  }
}

// ---------------------------------------------------------------- Kernel 2: Fused triOutGateAdd + Next LN->Half (C=512)
// Updates z[r] = bf16(z[r] + o[r] * sigm(g[r])) AND computes LN(z_new[r]) -> half into xNext[r] (can alias x[r]!).
// Unpacks exact BF16-rounded z_new for LN so output matches unfused triOutGateAdd + lnK to <= 1 ULP of FP16.
__global__ void __launch_bounds__(128)
triOutGateAddLnToHalf512K(__nv_bfloat16* __restrict__ z, const half* __restrict__ o, const half* __restrict__ g,
                          half* __restrict__ xNext, size_t rows,
                          const float* __restrict__ wNext, const float* __restrict__ bNext, float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = threadIdx.x & 31;
  uint2* __restrict__ zr = reinterpret_cast<uint2*>(z + r * 512u);
  const uint2* __restrict__ orow = reinterpret_cast<const uint2*>(o + r * 512u);
  const uint2* __restrict__ grow = reinterpret_cast<const uint2*>(g + r * 512u);
  uint2* __restrict__ xr = reinterpret_cast<uint2*>(xNext + r * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = k * 32 + lane;
    float z0, z1, z2, z3, o0, o1, o2, o3, g0, g1, g2, g3;
    unpackBf16x4(zr[idx], z0, z1, z2, z3);
    unpackHalfx4(orow[idx], o0, o1, o2, o3);
    unpackHalfx4(grow[idx], g0, g1, g2, g3);
    z0 += o0 * sigm(g0);
    z1 += o1 * sigm(g1);
    z2 += o2 * sigm(g2);
    z3 += o3 * sigm(g3);
    const uint2 packed = packBf16x4(z0, z1, z2, z3);
    zr[idx] = packed;
    unpackBf16x4(packed, v[k * 4 + 0], v[k * 4 + 1], v[k * 4 + 2], v[k * 4 + 3]);
    s += (v[k * 4 + 0] + v[k * 4 + 1]) + (v[k * 4 + 2] + v[k * 4 + 3]);
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = (k * 32 + lane) * 4;
    float y0 = v[k * 4 + 0] * inv;
    float y1 = v[k * 4 + 1] * inv;
    float y2 = v[k * 4 + 2] * inv;
    float y3 = v[k * 4 + 3] * inv;
    if (wNext) { y0 *= wNext[c + 0]; y1 *= wNext[c + 1]; y2 *= wNext[c + 2]; y3 *= wNext[c + 3]; }
    if (bNext) { y0 += bNext[c + 0]; y1 += bNext[c + 1]; y2 += bNext[c + 2]; y3 += bNext[c + 3]; }
    xr[k * 32 + lane] = packHalfx4(y0, y1, y2, y3);
  }
}

// ---------------------------------------------------------------- Kernel 3: FP16-in 64x64 Coalesced triGatePerm16HalfK
// Fused gate + mask + 0-pad + bank-conflict-free SMEM transpose: [T, T, Hm] (half) -> [Hm, Tp, Tp] (half).
// 64 columns x 64 channels per CTA => 128-byte coalesced reads (32 x half2) AND 128-byte coalesced writes (32 x half2).
// SMEM = 64 * 65 * 2B + 256B = 8,576 B -> high occupancy on sm_80/sm_86/sm_75.
__global__ void __launch_bounds__(256)
triGatePerm16HalfK(half* __restrict__ dst, const half* __restrict__ a, const half* __restrict__ ag,
                   const float* __restrict__ mask2, int T, int Tp, int Hm) {
  __shared__ uint16_t smem[64][65];
  __shared__ float mTile[64];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int c0 = blockIdx.x * 64;
  const int r = blockIdx.y;
  const int h0 = blockIdx.z * 64;
  const size_t P_pad = (size_t)Tp * (size_t)Tp;

  if (tid < 64) {
    const int c = c0 + tid;
    mTile[tid] = (r < T && c < T) ? (mask2 ? mask2[(size_t)r * (size_t)T + (size_t)c] : 1.f) : 0.f;
  }
  __syncthreads();

  const int hPair = h0 + lane * 2;
  const bool rValid = (r < T);
  const bool hPairFull = (hPair + 1 < Hm);
  const bool hPairFirst = (hPair < Hm);

#pragma unroll
  for (int dc = warp; dc < 64; dc += 8) {
    const int c = c0 + dc;
    uint16_t u0 = 0u, u1 = 0u;
    if (rValid && c < T && hPairFirst) {
      const float m = mTile[dc];
      const size_t base = ((size_t)r * (size_t)T + (size_t)c) * (size_t)Hm + (size_t)hPair;
      if (hPairFull) {
        const uint32_t av = *reinterpret_cast<const uint32_t*>(a + base);
        const uint32_t gv = *reinterpret_cast<const uint32_t*>(ag + base);
        const float2 af = __half22float2(*reinterpret_cast<const half2*>(&av));
        const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gv));
        float v0 = af.x * sigm(gf.x);
        float v1 = af.y * sigm(gf.y);
        if (mask2) { v0 *= m; v1 *= m; }
        const half2 out2 = __floats2half2_rn(v0, v1);
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(&out2);
        u0 = (uint16_t)(packed & 0xffffu);
        u1 = (uint16_t)(packed >> 16);
      } else {
        float v0 = __half2float(a[base]) * sigm(__half2float(ag[base]));
        if (mask2) v0 *= m;
        u0 = __half_as_ushort(__float2half_rn(v0));
      }
    }
    smem[dc][lane * 2 + 0] = u0;
    smem[dc][lane * 2 + 1] = u1;
  }
  __syncthreads();

  const int cOut = c0 + lane * 2;
  if (cOut < Tp) {
#pragma unroll
    for (int dh = warp; dh < 64; dh += 8) {
      const int h = h0 + dh;
      if (h < Hm) {
        const uint32_t lo = (uint32_t)smem[lane * 2 + 0][dh];
        const uint32_t hi = (uint32_t)smem[lane * 2 + 1][dh];
        const uint32_t packed = lo | (hi << 16);
        // Tp is a multiple of 8, so cOut + 1 < Tp is guaranteed whenever cOut < Tp and 4-byte aligned.
        *reinterpret_cast<uint32_t*>(dst + (size_t)h * P_pad + (size_t)r * (size_t)Tp + (size_t)cOut) = packed;
      }
    }
  }
}

// ---------------------------------------------------------------- Kernel 4: Bank-conflict-free triTransposeLnToHalf128K
// [128, Tp, Tp] (float) -> [T, T, 128] (half) with LayerNorm, zero SMEM bank conflicts (smem[32][129]).
__global__ void __launch_bounds__(256)
triTransposeLnToHalf128K(const float* __restrict__ ag, half* __restrict__ out, int T, int Tp,
                         const float* __restrict__ nw, const float* __restrict__ nb, float eps) {
  __shared__ float smem[32][129];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j0 = blockIdx.x * 32;
  const int i = blockIdx.y;
  const size_t P_pad = (size_t)Tp * (size_t)Tp;
  const int j = j0 + lane;
  if (j < T) {
    const size_t base = (size_t)i * (size_t)Tp + (size_t)j;
#pragma unroll 4
    for (int h = warp; h < 128; h += 8) smem[lane][h] = ag[(size_t)h * P_pad + base];
  }
  __syncthreads();

  float wk[4], bk[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = lane + 32 * k;
    wk[k] = nw ? nw[c] : 1.f;
    bk[k] = nb ? nb[c] : 0.f;
  }
  for (int r = 0; r < 4; ++r) {
    const int jl = warp * 4 + r;
    const int jj = j0 + jl;
    if (jj >= T) continue;
    float v[4];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[k] = smem[jl][lane + 32 * k];
      s += v[k];
    }
    const float mu = warpSum32(s) * (1.f / 128.f);
    float var = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float d = v[k] - mu;
      v[k] = d;
      var += d * d;
    }
    const float inv = rsqrtf(warpSum32(var) * (1.f / 128.f) + eps);
    half* __restrict__ outRow = out + ((size_t)i * (size_t)T + (size_t)jj) * 128u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float t = v[k] * inv;
      if (nw) t *= wk[k];
      if (nb) t += bk[k];
      outRow[lane + 32 * k] = __float2half_rn(t);
    }
  }
}

// ---------------------------------------------------------------- Kernel 5: Fused triAttn mulSigToHalf (FP16 gate)
// Reads float4 o + uint2 gH (4 halfs) and writes uint2 oH (4 halfs): oH[i] = half(o[i] * sigm(half2f(gH[i]))).
__global__ void __launch_bounds__(256)
mulSigToHalfFromHalfGateVec4K(half* __restrict__ oH, const float* __restrict__ o, const half* __restrict__ gH, size_t n4) {
  const size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n4) return;
  const float4 ov = reinterpret_cast<const float4*>(o)[q];
  float g0, g1, g2, g3;
  unpackHalfx4(reinterpret_cast<const uint2*>(gH)[q], g0, g1, g2, g3);
  reinterpret_cast<uint2*>(oH)[q] = packHalfx4(ov.x * sigm(g0), ov.y * sigm(g1), ov.z * sigm(g2), ov.w * sigm(g3));
}

// ---------------------------------------------------------------- Kernel 6: Fused triAttnStart Add + Transpose + LN->Half
// Updates z[b0+da, j, :] = bf16(z[b0+da, j, :] + updH[da, j, :]) AND writes LN(z_new) -> xEnd[j, b0+da, :] (half).
// Every read and write is a 1024-byte contiguous row (4 x uint2 per lane across 32 lanes = 100% coalesced).
// Eliminates permK<bf16,bf16>, triAttnEnd's LN, and the 1.0 GB transposed zt buffer completely!
__global__ void __launch_bounds__(128)
addBf16HalfTransposeLnToHalf512K(__nv_bfloat16* __restrict__ z, const half* __restrict__ updH,
                                 half* __restrict__ xEnd, int b0, int nb, int T,
                                 const float* __restrict__ wEnd, const float* __restrict__ bEnd, float eps) {
  const size_t q = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const size_t total = (size_t)nb * (size_t)T;
  if (q >= total) return;
  const int lane = threadIdx.x & 31;
  const int da = (int)(q / (size_t)T);
  const int j = (int)(q - (size_t)da * (size_t)T);
  const int i = b0 + da;

  uint2* __restrict__ zr = reinterpret_cast<uint2*>(z + ((size_t)i * (size_t)T + (size_t)j) * 512u);
  const uint2* __restrict__ ur = reinterpret_cast<const uint2*>(updH + q * 512u);
  uint2* __restrict__ xer = reinterpret_cast<uint2*>(xEnd + ((size_t)j * (size_t)T + (size_t)i) * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = k * 32 + lane;
    float z0, z1, z2, z3, u0, u1, u2, u3;
    unpackBf16x4(zr[idx], z0, z1, z2, z3);
    unpackHalfx4(ur[idx], u0, u1, u2, u3);
    const uint2 packed = packBf16x4(z0 + u0, z1 + u1, z2 + u2, z3 + u3);
    zr[idx] = packed;
    unpackBf16x4(packed, v[k * 4 + 0], v[k * 4 + 1], v[k * 4 + 2], v[k * 4 + 3]);
    s += (v[k * 4 + 0] + v[k * 4 + 1]) + (v[k * 4 + 2] + v[k * 4 + 3]);
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int idx = 0; idx < 16; ++idx) {
    const float d = v[idx] - mu;
    v[idx] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = (k * 32 + lane) * 4;
    float y0 = v[k * 4 + 0] * inv;
    float y1 = v[k * 4 + 1] * inv;
    float y2 = v[k * 4 + 2] * inv;
    float y3 = v[k * 4 + 3] * inv;
    if (wEnd) { y0 *= wEnd[c + 0]; y1 *= wEnd[c + 1]; y2 *= wEnd[c + 2]; y3 *= wEnd[c + 3]; }
    if (bEnd) { y0 += bEnd[c + 0]; y1 += bEnd[c + 1]; y2 += bEnd[c + 2]; y3 += bEnd[c + 3]; }
    xer[k * 32 + lane] = packHalfx4(y0, y1, y2, y3);
  }
}

// ---------------------------------------------------------------- Kernel 7A: Vectorized addTransposed (BF16 += Half, C=512)
// z[b, a0+da, :] = bf16(z[b, a0+da, :] + updH[da, b, :]). 1 warp per row, 4 x uint2 coalesced loads/stores.
__global__ void __launch_bounds__(128)
addTransposedBf16HalfVec512K(__nv_bfloat16* __restrict__ z, const half* __restrict__ updH, int a0, int nb, int T) {
  const size_t q = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const size_t total = (size_t)nb * (size_t)T;
  if (q >= total) return;
  const int lane = threadIdx.x & 31;
  const int da = (int)(q / (size_t)T);
  const int b = (int)(q - (size_t)da * (size_t)T);
  const int a = a0 + da;

  uint2* __restrict__ zr = reinterpret_cast<uint2*>(z + ((size_t)b * (size_t)T + (size_t)a) * 512u);
  const uint2* __restrict__ ur = reinterpret_cast<const uint2*>(updH + q * 512u);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = k * 32 + lane;
    float z0, z1, z2, z3, u0, u1, u2, u3;
    unpackBf16x4(zr[idx], z0, z1, z2, z3);
    unpackHalfx4(ur[idx], u0, u1, u2, u3);
    zr[idx] = packBf16x4(z0 + u0, z1 + u1, z2 + u2, z3 + u3);
  }
}

// ---------------------------------------------------------------- Kernel 7B: Fused addTransposed + maskLn -> Float (C=512)
// Used when P <= 262,144 (T <= 512) for routed pair MoE: updates z[b, a] += updH[da, b] AND computes
// maskRows + LN(z_new) directly into float* h[b, a, :], eliminating maskRowsK<float,bf16> & lnK<float,float>!
__global__ void __launch_bounds__(128)
addTransposedMaskLnBf16ToFloat512K(__nv_bfloat16* __restrict__ z, const half* __restrict__ updH,
                                   float* __restrict__ hOut, const float* __restrict__ valid,
                                   int a0, int nb, int T,
                                   const float* __restrict__ nw, const float* __restrict__ nb_, float eps) {
  const size_t q = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const size_t total = (size_t)nb * (size_t)T;
  if (q >= total) return;
  const int lane = threadIdx.x & 31;
  const int da = (int)(q / (size_t)T);
  const int b = (int)(q - (size_t)da * (size_t)T);
  const int a = a0 + da;
  const size_t rowIdx = (size_t)b * (size_t)T + (size_t)a;

  uint2* __restrict__ zr = reinterpret_cast<uint2*>(z + rowIdx * 512u);
  const uint2* __restrict__ ur = reinterpret_cast<const uint2*>(updH + q * 512u);
  float4* __restrict__ hr = reinterpret_cast<float4*>(hOut + rowIdx * 512u);

  const bool masked = (valid != nullptr) && (valid[rowIdx] == 0.f);
  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = k * 32 + lane;
    float z0, z1, z2, z3, u0, u1, u2, u3;
    unpackBf16x4(zr[idx], z0, z1, z2, z3);
    unpackHalfx4(ur[idx], u0, u1, u2, u3);
    const uint2 packed = packBf16x4(z0 + u0, z1 + u1, z2 + u2, z3 + u3);
    zr[idx] = packed;
    if (!masked) {
      unpackBf16x4(packed, v[k * 4 + 0], v[k * 4 + 1], v[k * 4 + 2], v[k * 4 + 3]);
      s += (v[k * 4 + 0] + v[k * 4 + 1]) + (v[k * 4 + 2] + v[k * 4 + 3]);
    }
  }
  if (masked) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = (k * 32 + lane) * 4;
      hr[k * 32 + lane] = nb_ ? make_float4(nb_[c + 0], nb_[c + 1], nb_[c + 2], nb_[c + 3])
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    return;
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = (k * 32 + lane) * 4;
    float y0 = v[k * 4 + 0] * inv;
    float y1 = v[k * 4 + 1] * inv;
    float y2 = v[k * 4 + 2] * inv;
    float y3 = v[k * 4 + 3] * inv;
    if (nw) { y0 *= nw[c + 0]; y1 *= nw[c + 1]; y2 *= nw[c + 2]; y3 *= nw[c + 3]; }
    if (nb_) { y0 += nb_[c + 0]; y1 += nb_[c + 1]; y2 += nb_[c + 2]; y3 += nb_[c + 3]; }
    hr[k * 32 + lane] = make_float4(y0, y1, y2, y3);
  }
}

// ---------------------------------------------------------------- Kernel 8: Fused maskRows + LN (BF16 -> Float, C=512)
// Replaces maskRowsK<float, bf16> + lnK<float, float> in paged pair moeTransition (7 GB -> 3 GB HBM traffic!).
// On masked rows (valid[r] == 0.f), outputs nb_ ? nb_[c] : 0.f (exact match to maskRows -> 0 -> ln).
__global__ void __launch_bounds__(128)
maskLnBf16ToFloat512K(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, const float* __restrict__ valid,
                      size_t rows, const float* __restrict__ nw, const float* __restrict__ nb_, float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = threadIdx.x & 31;
  float4* __restrict__ yr = reinterpret_cast<float4*>(y + r * 512u);
  if (valid && valid[r] == 0.f) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = (k * 32 + lane) * 4;
      yr[k * 32 + lane] = nb_ ? make_float4(nb_[c + 0], nb_[c + 1], nb_[c + 2], nb_[c + 3])
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    return;
  }
  const uint2* __restrict__ xr = reinterpret_cast<const uint2*>(x + r * 512u);
  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    unpackBf16x4(xr[k * 32 + lane], v[k * 4 + 0], v[k * 4 + 1], v[k * 4 + 2], v[k * 4 + 3]);
    s += (v[k * 4 + 0] + v[k * 4 + 1]) + (v[k * 4 + 2] + v[k * 4 + 3]);
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = (k * 32 + lane) * 4;
    float y0 = v[k * 4 + 0] * inv;
    float y1 = v[k * 4 + 1] * inv;
    float y2 = v[k * 4 + 2] * inv;
    float y3 = v[k * 4 + 3] * inv;
    if (nw) { y0 *= nw[c + 0]; y1 *= nw[c + 1]; y2 *= nw[c + 2]; y3 *= nw[c + 3]; }
    if (nb_) { y0 += nb_[c + 0]; y1 += nb_[c + 1]; y2 += nb_[c + 2]; y3 += nb_[c + 3]; }
    yr[k * 32 + lane] = make_float4(y0, y1, y2, y3);
  }
}

// ---------------------------------------------------------------- Kernel 9: Fused Add + Dual LN->Half (C=512)
// Updates z[r] = bf16(z[r] + o[r]) AND computes up to 2 LayerNorm->half outputs from the same single (mu, inv):
//   - out1 (optional): pair_attention's pair_norm (written into reused page buffer znPage -> immediate bias GEMM!)
//   - out2 (optional): next Pairformer block's triMultOut input_norm (carried into block b+1!)
template <bool HAS_OUT2>
__global__ void __launch_bounds__(128)
addBf16FloatDualLnToHalf512K(__nv_bfloat16* __restrict__ z, const float* __restrict__ o, size_t rows,
                             half* __restrict__ out1, const float* __restrict__ w1, const float* __restrict__ b1,
                             half* __restrict__ out2, const float* __restrict__ w2, const float* __restrict__ b2,
                             float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = threadIdx.x & 31;
  uint2* __restrict__ zr = reinterpret_cast<uint2*>(z + r * 512u);
  const float4* __restrict__ orow = reinterpret_cast<const float4*>(o + r * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = k * 32 + lane;
    float z0, z1, z2, z3;
    unpackBf16x4(zr[idx], z0, z1, z2, z3);
    const float4 ov = orow[idx];
    const uint2 packed = packBf16x4(z0 + ov.x, z1 + ov.y, z2 + ov.z, z3 + ov.w);
    zr[idx] = packed;
    unpackBf16x4(packed, v[k * 4 + 0], v[k * 4 + 1], v[k * 4 + 2], v[k * 4 + 3]);
    s += (v[k * 4 + 0] + v[k * 4 + 1]) + (v[k * 4 + 2] + v[k * 4 + 3]);
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  uint2* __restrict__ y1r = reinterpret_cast<uint2*>(out1 + r * 512u);
  uint2* __restrict__ y2r = HAS_OUT2 ? reinterpret_cast<uint2*>(out2 + r * 512u) : nullptr;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = (k * 32 + lane) * 4;
    const float n0 = v[k * 4 + 0] * inv;
    const float n1 = v[k * 4 + 1] * inv;
    const float n2 = v[k * 4 + 2] * inv;
    const float n3 = v[k * 4 + 3] * inv;
    {
      float a0 = n0, a1 = n1, a2 = n2, a3 = n3;
      if (w1) { a0 *= w1[c + 0]; a1 *= w1[c + 1]; a2 *= w1[c + 2]; a3 *= w1[c + 3]; }
      if (b1) { a0 += b1[c + 0]; a1 += b1[c + 1]; a2 += b1[c + 2]; a3 += b1[c + 3]; }
      y1r[k * 32 + lane] = packHalfx4(a0, a1, a2, a3);
    }
    if constexpr (HAS_OUT2) {
      float c0 = n0, c1 = n1, c2 = n2, c3 = n3;
      if (w2) { c0 *= w2[c + 0]; c1 *= w2[c + 1]; c2 *= w2[c + 2]; c3 *= w2[c + 3]; }
      if (b2) { c0 += b2[c + 0]; c1 += b2[c + 1]; c2 += b2[c + 2]; c3 += b2[c + 3]; }
      y2r[k * 32 + lane] = packHalfx4(c0, c1, c2, c3);
    }
  }
}

// Dense SwiGLU helper: silu(g) * v -> half (used by confidence_pairformer_stack dense pair transitions)
__global__ void __launch_bounds__(256)
siluMulToHalfVec4K(half* __restrict__ out, const float* __restrict__ g, const float* __restrict__ v, size_t n4) {
  const size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n4) return;
  const float4 gf = reinterpret_cast<const float4*>(g)[q];
  const float4 vf = reinterpret_cast<const float4*>(v)[q];
  reinterpret_cast<uint2*>(out)[q] = packHalfx4(silu(gf.x) * vf.x, silu(gf.y) * vf.y,
                                                silu(gf.z) * vf.z, silu(gf.w) * vf.w);
}

// ================================================================ Wave-3 V2 & INT8 Fused Kernels
#if LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8

// V2 Kernel 1: 128-bit uint4 C=512 BF16 -> Half LN (0 B SMEM, float4 affine)
__global__ void __launch_bounds__(128)
lnBf16ToHalf512V2K(const __nv_bfloat16* __restrict__ x, half* __restrict__ y, size_t rows,
                   const float* __restrict__ w, const float* __restrict__ b, float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(x + r * 512u);
  uint4* __restrict__ yr = reinterpret_cast<uint4*>(y + r * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    unpackBf16x8(xr[k * 32 + lane], v + k * 8);
    const float* vs = v + k * 8;
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, w, b, lane);
#pragma unroll
  for (int k = 0; k < 2; ++k) yr[k * 32 + lane] = packHalfx8(yv + k * 8);
}

// V2 Kernel 2: 128-bit uint4 triOutGateAdd + Next LN->Half + optional fused H=4 triAttn bias projection!
template <bool FUSE_BIAS_H4>
__global__ void __launch_bounds__(128)
triOutGateAddLnToHalf512V2K(__nv_bfloat16* __restrict__ z, const half* __restrict__ o, const half* __restrict__ g,
                            half* __restrict__ xNext, size_t rows,
                            const float* __restrict__ wNext, const float* __restrict__ bNext, float eps,
                            const half* __restrict__ biasW, half* __restrict__ biasTH, float* __restrict__ biasF,
                            size_t rowBase, int T, int Tpad) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + r * 512u);
  const uint4* __restrict__ orow = reinterpret_cast<const uint4*>(o + r * 512u);
  const uint4* __restrict__ grow = reinterpret_cast<const uint4*>(g + r * 512u);
  uint4* __restrict__ xr = reinterpret_cast<uint4*>(xNext + r * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    float zv[8], ov[8], gv[8];
    unpackBf16x8(zr[idx], zv);
    unpackHalfx8(orow[idx], ov);
    unpackHalfx8(grow[idx], gv);
#pragma unroll
    for (int i = 0; i < 8; ++i) zv[i] += ov[i] * sigm(gv[i]);
    const uint4 packed = packBf16x8(zv);
    zr[idx] = packed;
    float* vs = v + k * 8;
    unpackBf16x8(packed, vs);
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, wNext, bNext, lane);
#pragma unroll
  for (int k = 0; k < 2; ++k) xr[k * 32 + lane] = packHalfx8(yv + k * 8);

  if constexpr (FUSE_BIAS_H4) {
    const size_t globalRow = rowBase + r;
    const int rowI = (int)(globalRow / (size_t)T);
    const int colJ = (int)(globalRow - (size_t)rowI * (size_t)T);
    projectBiasH4FromReg512(yv, biasW, biasTH, biasF, rowI, colJ, T, Tpad, globalRow, lane);
  }
}

// V2 Kernel 3: 128-bit uint4 triAttnStart Add + Transpose + triAttnEnd LN->Half + optional fused H=4 bias projection!
template <bool FUSE_BIAS_H4>
__global__ void __launch_bounds__(128)
addBf16HalfTransposeLnToHalf512V2K(__nv_bfloat16* __restrict__ z, const half* __restrict__ updH,
                                   half* __restrict__ xEnd, int b0, int nb, int T,
                                   const float* __restrict__ wEnd, const float* __restrict__ bEnd, float eps,
                                   const half* __restrict__ biasW, half* __restrict__ biasTH, float* __restrict__ biasF,
                                   int Tpad) {
  const size_t q = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const size_t total = (size_t)nb * (size_t)T;
  if (q >= total) return;
  const int lane = (int)(threadIdx.x & 31);
  const int da = (int)(q / (size_t)T);
  const int j = (int)(q - (size_t)da * (size_t)T);
  const int i = b0 + da;

  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + ((size_t)i * (size_t)T + (size_t)j) * 512u);
  const uint4* __restrict__ ur = reinterpret_cast<const uint4*>(updH + q * 512u);
  const size_t xEndRow = (size_t)j * (size_t)T + (size_t)i;
  uint4* __restrict__ xer = reinterpret_cast<uint4*>(xEnd + xEndRow * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    float zv[8], uv[8];
    unpackBf16x8(zr[idx], zv);
    unpackHalfx8(ur[idx], uv);
#pragma unroll
    for (int m = 0; m < 8; ++m) zv[m] += uv[m];
    const uint4 packed = packBf16x8(zv);
    zr[idx] = packed;
    float* vs = v + k * 8;
    unpackBf16x8(packed, vs);
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const float d = v[m] - mu;
    v[m] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, wEnd, bEnd, lane);
#pragma unroll
  for (int k = 0; k < 2; ++k) xer[k * 32 + lane] = packHalfx8(yv + k * 8);

  if constexpr (FUSE_BIAS_H4) {
    // xEnd is transposed [row=j, col=i], so ea biasTH is indexed [h, row=j, col=i]!
    projectBiasH4FromReg512(yv, biasW, biasTH, biasF, j, i, T, Tpad, xEndRow, lane);
  }
}

// V2 Kernel 4: Single-pass paged N=1000 bridge: z[rowIdx] += updT[a*T + b] AND maskLn(z_new) -> float h[localR]!
// Eliminates the 2-pass addTransposedBf16HalfVec512K + maskLnBf16ToFloat512K double-read of 1 GB z at T=1000.
// Linear coalesced 128-bit uint4 R+W on z, linear coalesced float4 W on h, coalesced per-warp uint4 R on updT.
__global__ void __launch_bounds__(128)
addTransposedMaskLnBf16Paged512K(__nv_bfloat16* __restrict__ z, const half* __restrict__ updT,
                                 float* __restrict__ hPage, const float* __restrict__ valid,
                                 size_t r0, size_t n, int T,
                                 const float* __restrict__ nw, const float* __restrict__ nb_, float eps) {
  const size_t localR = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (localR >= n) return;
  const int lane = (int)(threadIdx.x & 31);
  const size_t rowIdx = r0 + localR;
  const int b = (int)(rowIdx / (size_t)T);
  const int a = (int)(rowIdx - (size_t)b * (size_t)T);

  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + rowIdx * 512u);
  const uint4* __restrict__ ur = reinterpret_cast<const uint4*>(updT + ((size_t)a * (size_t)T + (size_t)b) * 512u);
  float4* __restrict__ hr = reinterpret_cast<float4*>(hPage + localR * 512u);

  const bool masked = (valid != nullptr) && (valid[rowIdx] == 0.f);
  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    float zv[8], uv[8];
    unpackBf16x8(zr[idx], zv);
    unpackHalfx8(ur[idx], uv);
#pragma unroll
    for (int m = 0; m < 8; ++m) zv[m] += uv[m];
    const uint4 packed = packBf16x8(zv);
    zr[idx] = packed;
    if (!masked) {
      float* vs = v + k * 8;
      unpackBf16x8(packed, vs);
      s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
    }
  }
  if (masked) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int c = (k * 32 + lane) * 8;
      const int fIdx = (k * 32 + lane) * 2;
      if (nb_) {
        if ((((uintptr_t)nb_) & 15u) == 0) {
          hr[fIdx + 0] = __ldg(reinterpret_cast<const float4*>(nb_ + c));
          hr[fIdx + 1] = __ldg(reinterpret_cast<const float4*>(nb_ + c + 4));
        } else {
          hr[fIdx + 0] = make_float4(nb_[c + 0], nb_[c + 1], nb_[c + 2], nb_[c + 3]);
          hr[fIdx + 1] = make_float4(nb_[c + 4], nb_[c + 5], nb_[c + 6], nb_[c + 7]);
        }
      } else {
        hr[fIdx + 0] = make_float4(0.f, 0.f, 0.f, 0.f);
        hr[fIdx + 1] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    return;
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const float d = v[m] - mu;
    v[m] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, nw, nb_, lane);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int fIdx = (k * 32 + lane) * 2;
    const float* ys = yv + k * 8;
    hr[fIdx + 0] = make_float4(ys[0], ys[1], ys[2], ys[3]);
    hr[fIdx + 1] = make_float4(ys[4], ys[5], ys[6], ys[7]);
  }
}

#if LF_OFOLD_HALF_MOE_BRIDGE
// Wave-8 Half-MoE Bridge: single-pass paged z[rowIdx] += updT[a*T + b] + masked LN -> half* hPageH (C=512).
// Cuts hPage write traffic in HALF (4 B -> 2 B) for direct moeSwigluHalf consumption!
__global__ void __launch_bounds__(128)
addTransposedMaskLnBf16ToHalfPaged512K(__nv_bfloat16* __restrict__ z, const half* __restrict__ updT,
                                       half* __restrict__ hPageH, const float* __restrict__ valid,
                                       size_t r0, size_t n, int T,
                                       const float* __restrict__ nw, const float* __restrict__ nb_, float eps) {
  const size_t localR = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (localR >= n) return;
  const int lane = (int)(threadIdx.x & 31);
  const size_t rowIdx = r0 + localR;
  const int b = (int)(rowIdx / (size_t)T);
  const int a = (int)(rowIdx - (size_t)b * (size_t)T);

  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + rowIdx * 512u);
  const uint4* __restrict__ ur = reinterpret_cast<const uint4*>(updT + ((size_t)a * (size_t)T + (size_t)b) * 512u);
  uint4* __restrict__ hr = reinterpret_cast<uint4*>(hPageH + localR * 512u);

  const bool masked = (valid != nullptr) && (valid[rowIdx] == 0.f);
  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    float zv[8], uv[8];
    unpackBf16x8(zr[idx], zv);
    unpackHalfx8(ur[idx], uv);
#pragma unroll
    for (int m = 0; m < 8; ++m) zv[m] += uv[m];
    const uint4 packed = packBf16x8(zv);
    zr[idx] = packed;
    if (!masked) {
      float* vs = v + k * 8;
      unpackBf16x8(packed, vs);
      s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
    }
  }
  if (masked) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int c = (k * 32 + lane) * 8;
      float bv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (nb_) {
#pragma unroll
        for (int m = 0; m < 8; ++m) bv[m] = __ldg(nb_ + c + m);
      }
      hr[k * 32 + lane] = packHalfx8(bv);
    }
    return;
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const float d = v[m] - mu;
    v[m] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, nw, nb_, lane);
#pragma unroll
  for (int k = 0; k < 2; ++k) hr[k * 32 + lane] = packHalfx8(yv + k * 8);
}

// Wave-8 Half-MoE Bridge: standalone masked BF16 -> Half LN (C=512).
__global__ void __launch_bounds__(128)
maskLnBf16ToHalf512K(const __nv_bfloat16* __restrict__ x, half* __restrict__ yH, const float* __restrict__ valid,
                     size_t rows, const float* __restrict__ nw, const float* __restrict__ nb_, float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  uint4* __restrict__ yr = reinterpret_cast<uint4*>(yH + r * 512u);
  if (valid && valid[r] == 0.f) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int c = (k * 32 + lane) * 8;
      float bv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (nb_) {
#pragma unroll
        for (int m = 0; m < 8; ++m) bv[m] = __ldg(nb_ + c + m);
      }
      yr[k * 32 + lane] = packHalfx8(bv);
    }
    return;
  }
  const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(x + r * 512u);
  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    unpackBf16x8(xr[k * 32 + lane], v + k * 8);
    const float* vs = v + k * 8;
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const float d = v[m] - mu;
    v[m] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, nw, nb_, lane);
#pragma unroll
  for (int k = 0; k < 2; ++k) yr[k * 32 + lane] = packHalfx8(yv + k * 8);
}
#endif

// V2 Kernel 5: Single-pass paged dense-transition bridge: z[rowIdx] += updT[a*T + b] AND LN(z_new) -> half hDenseH!
__global__ void __launch_bounds__(128)
addTransposedLnBf16ToHalfPaged512K(__nv_bfloat16* __restrict__ z, const half* __restrict__ updT,
                                   half* __restrict__ hDenseH, size_t r0, size_t n, int T,
                                   const float* __restrict__ nw, const float* __restrict__ nb_, float eps) {
  const size_t localR = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (localR >= n) return;
  const int lane = (int)(threadIdx.x & 31);
  const size_t rowIdx = r0 + localR;
  const int b = (int)(rowIdx / (size_t)T);
  const int a = (int)(rowIdx - (size_t)b * (size_t)T);

  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + rowIdx * 512u);
  const uint4* __restrict__ ur = reinterpret_cast<const uint4*>(updT + ((size_t)a * (size_t)T + (size_t)b) * 512u);
  uint4* __restrict__ hr = reinterpret_cast<uint4*>(hDenseH + localR * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    float zv[8], uv[8];
    unpackBf16x8(zr[idx], zv);
    unpackHalfx8(ur[idx], uv);
#pragma unroll
    for (int m = 0; m < 8; ++m) zv[m] += uv[m];
    const uint4 packed = packBf16x8(zv);
    zr[idx] = packed;
    float* vs = v + k * 8;
    unpackBf16x8(packed, vs);
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const float d = v[m] - mu;
    v[m] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, nw, nb_, lane);
#pragma unroll
  for (int k = 0; k < 2; ++k) hr[k * 32 + lane] = packHalfx8(yv + k * 8);
}

// V2 Kernel 6: 128-bit uint4 Add + Dual LN->Half + optional fused pair_attention bias projection (eliminates znPage + GEMM!)
template <bool HAS_OUT1, bool HAS_OUT2, bool FUSE_PA_BIAS>
__global__ void __launch_bounds__(128)
addBf16FloatDualLnToHalf512V2K(__nv_bfloat16* __restrict__ z, const float* __restrict__ o, size_t rows,
                               half* __restrict__ out1, const float* __restrict__ w1, const float* __restrict__ b1,
                               half* __restrict__ out2, const float* __restrict__ w2, const float* __restrict__ b2,
                               float eps, const half* __restrict__ paBiasW, float* __restrict__ paBiasOut, int paH) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + r * 512u);
  const float4* __restrict__ orow = reinterpret_cast<const float4*>(o + r * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    const int fIdx = idx * 2;
    float zv[8];
    unpackBf16x8(zr[idx], zv);
    const float4 o0 = orow[fIdx + 0];
    const float4 o1 = orow[fIdx + 1];
    zv[0] += o0.x; zv[1] += o0.y; zv[2] += o0.z; zv[3] += o0.w;
    zv[4] += o1.x; zv[5] += o1.y; zv[6] += o1.z; zv[7] += o1.w;
    const uint4 packed = packBf16x8(zv);
    zr[idx] = packed;
    float* vs = v + k * 8;
    unpackBf16x8(packed, vs);
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  if constexpr (HAS_OUT2) {
    float c[16];
    applyLnAffine512(c, v, inv, w2, b2, lane);
    uint4* __restrict__ y2r = reinterpret_cast<uint4*>(out2 + r * 512u);
#pragma unroll
    for (int k = 0; k < 2; ++k) y2r[k * 32 + lane] = packHalfx8(c + k * 8);
  }
  if constexpr (HAS_OUT1) {
    applyLnAffine512(v, v, inv, w1, b1, lane);
    if constexpr (FUSE_PA_BIAS) {
      projectPaBiasFromReg512(v, paBiasW, paBiasOut, r, paH, lane);
    } else {
      uint4* __restrict__ y1r = reinterpret_cast<uint4*>(out1 + r * 512u);
#pragma unroll
      for (int k = 0; k < 2; ++k) y1r[k * 32 + lane] = packHalfx8(v + k * 8);
    }
  }
}

#endif  // LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8

// ================================================================ Wave-3 Fused LN -> INT8 + Scale Kernels (-DLF_OFOLD_PAIRFUSE80_I8=1)
#if LF_OFOLD_PAIRFUSE80_I8

// I8 Kernel 1: Standalone C=512 BF16 -> (int8_t* xI8, float* xSc) with Rule-1 NaN/Inf & tail padding
__global__ void __launch_bounds__(128)
lnBf16ToI8_512K(const __nv_bfloat16* __restrict__ x, int8_t* __restrict__ xI8, float* __restrict__ xSc,
                size_t rows, size_t padRows,
                const float* __restrict__ w, const float* __restrict__ b, float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= padRows) return;
  const int lane = (int)(threadIdx.x & 31);
  int8_t* __restrict__ dstRow = xI8 + r * 512u;
  if (r >= rows) {
    if (lane == 0) xSc[r] = 0.f;
    uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(dstRow);
    dst8[lane] = make_uint2(0u, 0u);
    dst8[32 + lane] = make_uint2(0u, 0u);
    return;
  }
  const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(x + r * 512u);
  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    unpackBf16x8(xr[k * 32 + lane], v + k * 8);
    const float* vs = v + k * 8;
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, w, b, lane);
  quantReg512ToI8(yv, dstRow, xSc, r, lane);
}

// I8 Kernel 2: Fused triOutGateAdd + LN -> (int8_t* xNextI8, float* xNextSc) + optional fused H=4 bias projection!
// Overwrites (xI8, xSc) in-place (1 B/elem write instead of 2 B/elem, ZERO quantRowI8K round-trip!).
template <bool FUSE_BIAS_H4>
__global__ void __launch_bounds__(128)
triOutGateAddLnToI8_512K(__nv_bfloat16* __restrict__ z, const half* __restrict__ o, const half* __restrict__ g,
                         int8_t* __restrict__ xNextI8, float* __restrict__ xNextSc, size_t rows, size_t padRows,
                         const float* __restrict__ wNext, const float* __restrict__ bNext, float eps,
                         const half* __restrict__ biasW, half* __restrict__ biasTH, float* __restrict__ biasF,
                         size_t rowBase, int T, int Tpad) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= padRows) return;
  const int lane = (int)(threadIdx.x & 31);
  int8_t* __restrict__ dstRow = xNextI8 + r * 512u;
  if (r >= rows) {
    if (lane == 0) xNextSc[r] = 0.f;
    uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(dstRow);
    dst8[lane] = make_uint2(0u, 0u);
    dst8[32 + lane] = make_uint2(0u, 0u);
    return;
  }
  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + r * 512u);
  const uint4* __restrict__ orow = reinterpret_cast<const uint4*>(o + r * 512u);
  const uint4* __restrict__ grow = reinterpret_cast<const uint4*>(g + r * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    float zv[8], ov[8], gv[8];
    unpackBf16x8(zr[idx], zv);
    unpackHalfx8(orow[idx], ov);
    unpackHalfx8(grow[idx], gv);
#pragma unroll
    for (int i = 0; i < 8; ++i) zv[i] += ov[i] * sigm(gv[i]);
    const uint4 packed = packBf16x8(zv);
    zr[idx] = packed;
    float* vs = v + k * 8;
    unpackBf16x8(packed, vs);
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, wNext, bNext, lane);
  quantReg512ToI8(yv, dstRow, xNextSc, r, lane);

  if constexpr (FUSE_BIAS_H4) {
    const size_t globalRow = rowBase + r;
    const int rowI = (int)(globalRow / (size_t)T);
    const int colJ = (int)(globalRow - (size_t)rowI * (size_t)T);
    projectBiasH4FromReg512(yv, biasW, biasTH, biasF, rowI, colJ, T, Tpad, globalRow, lane);
  }
}

// I8 Kernel 3: Fused triAttnStart Add + Transpose + LN -> (int8_t* xEndI8, float* xEndSc) + optional fused H=4 bias!
template <bool FUSE_BIAS_H4>
__global__ void __launch_bounds__(128)
addBf16HalfTransposeLnToI8_512K(__nv_bfloat16* __restrict__ z, const half* __restrict__ updH,
                                int8_t* __restrict__ xEndI8, float* __restrict__ xEndSc,
                                int b0, int nb, int T, size_t padP,
                                const float* __restrict__ wEnd, const float* __restrict__ bEnd, float eps,
                                const half* __restrict__ biasW, half* __restrict__ biasTH, float* __restrict__ biasF,
                                int Tpad) {
  const size_t q = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const size_t total = (size_t)nb * (size_t)T;
  if (q >= total) return;
  const int lane = (int)(threadIdx.x & 31);
  const int da = (int)(q / (size_t)T);
  const int j = (int)(q - (size_t)da * (size_t)T);
  const int i = b0 + da;

  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + ((size_t)i * (size_t)T + (size_t)j) * 512u);
  const uint4* __restrict__ ur = reinterpret_cast<const uint4*>(updH + q * 512u);
  const size_t xEndRow = (size_t)j * (size_t)T + (size_t)i;

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    float zv[8], uv[8];
    unpackBf16x8(zr[idx], zv);
    unpackHalfx8(ur[idx], uv);
#pragma unroll
    for (int m = 0; m < 8; ++m) zv[m] += uv[m];
    const uint4 packed = packBf16x8(zv);
    zr[idx] = packed;
    float* vs = v + k * 8;
    unpackBf16x8(packed, vs);
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const float d = v[m] - mu;
    v[m] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, wEnd, bEnd, lane);
  quantReg512ToI8(yv, xEndI8 + xEndRow * 512u, xEndSc, xEndRow, lane);

  if constexpr (FUSE_BIAS_H4) {
    projectBiasH4FromReg512(yv, biasW, biasTH, biasF, j, i, T, Tpad, xEndRow, lane);
  }
  // Single-warp zero-pad of [P, padP) tail rows for cublasLt INT8 compatibility on odd T.
  const size_t P = (size_t)T * (size_t)T;
  if (i == T - 1 && j == T - 1 && padP > P) {
    for (size_t pr = P; pr < padP; ++pr) {
      if (lane == 0) xEndSc[pr] = 0.f;
      uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(xEndI8 + pr * 512u);
      dst8[lane] = make_uint2(0u, 0u);
      dst8[32 + lane] = make_uint2(0u, 0u);
    }
  }
}

// I8 Kernel 4: Fused Add + Dual LN (pair_attention bias / znPage + next block LN -> INT8 + scale)!
template <bool HAS_OUT1, bool HAS_OUT2, bool FUSE_PA_BIAS>
__global__ void __launch_bounds__(128)
addBf16FloatDualLnToI8_512K(__nv_bfloat16* __restrict__ z, const float* __restrict__ o, size_t rows, size_t padRows,
                            half* __restrict__ out1, const float* __restrict__ w1, const float* __restrict__ b1,
                            int8_t* __restrict__ out2I8, float* __restrict__ out2Sc,
                            const float* __restrict__ w2, const float* __restrict__ b2,
                            float eps, const half* __restrict__ paBiasW, float* __restrict__ paBiasOut, int paH) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= padRows) return;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) {
    if constexpr (HAS_OUT2) {
      if (lane == 0) out2Sc[r] = 0.f;
      uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(out2I8 + r * 512u);
      dst8[lane] = make_uint2(0u, 0u);
      dst8[32 + lane] = make_uint2(0u, 0u);
    }
    return;
  }
  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + r * 512u);
  const float4* __restrict__ orow = reinterpret_cast<const float4*>(o + r * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    const int fIdx = idx * 2;
    float zv[8];
    unpackBf16x8(zr[idx], zv);
    const float4 o0 = orow[fIdx + 0];
    const float4 o1 = orow[fIdx + 1];
    zv[0] += o0.x; zv[1] += o0.y; zv[2] += o0.z; zv[3] += o0.w;
    zv[4] += o1.x; zv[5] += o1.y; zv[6] += o1.z; zv[7] += o1.w;
    const uint4 packed = packBf16x8(zv);
    zr[idx] = packed;
    float* vs = v + k * 8;
    unpackBf16x8(packed, vs);
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = v[i] - mu;
    v[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  if constexpr (HAS_OUT2) {
    float c[16];
    applyLnAffine512(c, v, inv, w2, b2, lane);
    quantReg512ToI8(c, out2I8 + r * 512u, out2Sc, r, lane);
  }
  if constexpr (HAS_OUT1) {
    applyLnAffine512(v, v, inv, w1, b1, lane);
    if constexpr (FUSE_PA_BIAS) {
      projectPaBiasFromReg512(v, paBiasW, paBiasOut, r, paH, lane);
    } else {
      uint4* __restrict__ y1r = reinterpret_cast<uint4*>(out1 + r * 512u);
#pragma unroll
      for (int k = 0; k < 2; ++k) y1r[k * 32 + lane] = packHalfx8(v + k * 8);
    }
  }
}

// I8 Kernel 5: Single-pass paged dense-transition bridge -> (int8_t* hDenseI8, float* hDenseSc)
__global__ void __launch_bounds__(128)
addTransposedLnBf16ToI8Paged512K(__nv_bfloat16* __restrict__ z, const half* __restrict__ updT,
                                 int8_t* __restrict__ hDenseI8, float* __restrict__ hDenseSc,
                                 size_t r0, size_t n, size_t padN, int T,
                                 const float* __restrict__ nw, const float* __restrict__ nb_, float eps) {
  const size_t localR = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (localR >= padN) return;
  const int lane = (int)(threadIdx.x & 31);
  if (localR >= n) {
    if (lane == 0) hDenseSc[localR] = 0.f;
    uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(hDenseI8 + localR * 512u);
    dst8[lane] = make_uint2(0u, 0u);
    dst8[32 + lane] = make_uint2(0u, 0u);
    return;
  }
  const size_t rowIdx = r0 + localR;
  const int b = (int)(rowIdx / (size_t)T);
  const int a = (int)(rowIdx - (size_t)b * (size_t)T);

  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + rowIdx * 512u);
  const uint4* __restrict__ ur = reinterpret_cast<const uint4*>(updT + ((size_t)a * (size_t)T + (size_t)b) * 512u);

  float v[16];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    float zv[8], uv[8];
    unpackBf16x8(zr[idx], zv);
    unpackHalfx8(ur[idx], uv);
#pragma unroll
    for (int m = 0; m < 8; ++m) zv[m] += uv[m];
    const uint4 packed = packBf16x8(zv);
    zr[idx] = packed;
    float* vs = v + k * 8;
    unpackBf16x8(packed, vs);
    s += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
  }
  const float mu = warpSum32(s) * (1.f / 512.f);
  float var = 0.f;
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const float d = v[m] - mu;
    v[m] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
  float yv[16];
  applyLnAffine512(yv, v, inv, nw, nb_, lane);
  quantReg512ToI8(yv, hDenseI8 + localR * 512u, hDenseSc, localR, lane);
}

#endif  // LF_OFOLD_PAIRFUSE80_I8

// ================================================================ Wave-4 V3 Zero-Roundtrip Mega-Fusion Kernels (-DLF_OFOLD_PAIRFUSE80_V3=1)
#if LF_OFOLD_PAIRFUSE80_V3

__device__ __forceinline__ uint32_t pf80_su32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ int pf80_sw32(int row, int sub16) {
  return (row << 5) + ((sub16 ^ ((row >> 2) & 1)) << 4);
}
__device__ __forceinline__ uint32_t pf80_packH2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pf80_q4s8Perm(float a, float b, float c, float d, float s) {
  const uint32_t b0 = __float_as_uint(a * s + 12582912.f);
  const uint32_t b1 = __float_as_uint(b * s + 12582912.f);
  const uint32_t b2 = __float_as_uint(c * s + 12582912.f);
  const uint32_t b3 = __float_as_uint(d * s + 12582912.f);
  const uint32_t p01 = __byte_perm(b0, b1, 0x0040);
  const uint32_t p23 = __byte_perm(b2, b3, 0x0040);
  return __byte_perm(p01, p23, 0x5410);
}
__device__ __forceinline__ void pf80_quantReg512ToI8(const float (&y)[16], int8_t* __restrict__ dstRow,
                                                     float* __restrict__ dstSc, size_t row, int lane) {
  uint32_t uMax = 0u;
#pragma unroll
  for (int i = 0; i < 16; ++i) uMax = max(uMax, __float_as_uint(y[i]) & 0x7fffffffu);
  uMax = warpMaxU32(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool tiny = (uMax <= 0x0d800000u);
  const bool ok = (!nonFin) && (!tiny);
  const float mx = __uint_as_float(uMax);
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (lane == 0) dstSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(dstRow);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    uint2 q = make_uint2(0u, 0u);
    if (ok) {
      const float* ys = y + k * 8;
      q.x = pf80_q4s8Perm(ys[0], ys[1], ys[2], ys[3], qSc);
      q.y = pf80_q4s8Perm(ys[4], ys[5], ys[6], ys[7], qSc);
    }
    dst8[k * 32 + lane] = q;
  }
}
__device__ __forceinline__ void pf80_preloadAffine512(float (&wv)[16], float (&bv)[16],
                                                      const float* __restrict__ w, const float* __restrict__ b,
                                                      int lane) {
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int c = (k * 32 + lane) * 8;
    if (w) {
      if ((((uintptr_t)w) & 15u) == 0) {
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + c));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + c + 4));
        wv[k * 8 + 0] = w0.x; wv[k * 8 + 1] = w0.y; wv[k * 8 + 2] = w0.z; wv[k * 8 + 3] = w0.w;
        wv[k * 8 + 4] = w1.x; wv[k * 8 + 5] = w1.y; wv[k * 8 + 6] = w1.z; wv[k * 8 + 7] = w1.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[k * 8 + i] = __ldg(w + c + i);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) wv[k * 8 + i] = 1.f;
    }
    if (b) {
      if ((((uintptr_t)b) & 15u) == 0) {
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(b + c));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(b + c + 4));
        bv[k * 8 + 0] = b0.x; bv[k * 8 + 1] = b0.y; bv[k * 8 + 2] = b0.z; bv[k * 8 + 3] = b0.w;
        bv[k * 8 + 4] = b1.x; bv[k * 8 + 5] = b1.y; bv[k * 8 + 6] = b1.z; bv[k * 8 + 7] = b1.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) bv[k * 8 + i] = __ldg(b + c + i);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) bv[k * 8 + i] = 0.f;
    }
  }
}

__device__ __forceinline__ int pf80_sw64(int r, int c16) { return (r << 6) | ((c16 ^ (r & 3)) << 4); }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ float pf80_fastSigm(float x) { return __frcp_rn(1.f + __expf(-x)); }
__device__ __forceinline__ void pf80_cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void pf80_cp16_ca(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void pf80_cp16_sz(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void pf80_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void pf80_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void pf80_ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void pf80_mmaF16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void pf80_cp16(uint32_t, const void*) { __trap(); }
__device__ __forceinline__ void pf80_cp16_ca(uint32_t, const void*) { __trap(); }
__device__ __forceinline__ void pf80_cp16_sz(uint32_t, const void*, int) { __trap(); }
__device__ __forceinline__ void pf80_cp_commit() {}
template <int N> __device__ __forceinline__ void pf80_cp_wait() {}
__device__ __forceinline__ void pf80_ldsm4(uint32_t (&r)[4], uint32_t) { r[0] = r[1] = r[2] = r[3] = 0u; __trap(); }
__device__ __forceinline__ void pf80_mmaF16(float (&c)[4], const uint32_t (&)[4], uint32_t, uint32_t) { c[0] = 0.f; __trap(); }
#endif

// V3 Mega-Fusion #1: Fused K=128 -> N=512 TriMult output_projection (HMMA.16816, BM=128, BK=32, 8 warps)
// + gate-sigmoid-residual + LayerNorm -> (int8_t/float OR half) + optional H=4 triAttn bias projection!
// Eliminates the 1 GB [T^2, 512] half output_projection write AND read completely.
// SMEM = 48.0 KB exact (32 KB sA + 16 KB union(sB[2], sOutH2[64])) -> 2 CTAs/SM (16 warps/SM) on sm_80 & sm_86,
// 128 KB CTA z working set stays 100% L2-resident on A100 (40 MB) & A30 (24 MB) with 4x better W reuse!
template <bool OUT_I8, bool FUSE_BIAS_H4>
__global__ void __launch_bounds__(256, 2)
triOutProjGateAddLn512K(const half* __restrict__ ah, const half* __restrict__ wOut,
                        __nv_bfloat16* __restrict__ z, const half* __restrict__ g,
                        half* __restrict__ xNextH, int8_t* __restrict__ xNextI8, float* __restrict__ xNextSc,
                        size_t rows, size_t padRows,
                        const float* __restrict__ wNext, const float* __restrict__ bNext, float eps,
                        const half* __restrict__ biasW, half* __restrict__ biasTH, float* __restrict__ biasF,
                        size_t rowBase, int T, int Tpad) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) uint8_t sA[4][128 * 64];
  __shared__ __align__(16) union {
    uint8_t sB[2][128 * 64];
    uint32_t sOutH2[64][64];
  } uStage;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp & 3;   // 0..3 (32 rows each -> 128 rows/CTA, MI=2)
  const int wn = warp >> 2;  // 0..1 (64 cols each -> 128 cols/chunk, NJ=8)
  const size_t m0 = (size_t)blockIdx.x * 128u;

  if (m0 < rows) {
    // Load A[m0..m0+127, 0..127] once into sA[4][128*64] (16 lanes x 16B = 256B coalesced per row).
    const int ac16 = tid & 15;
    const int ar0 = tid >> 4;  // 0..15 (16 rows/step x 8 steps = 128 rows)
    const int akTile = ac16 >> 2;
    const int aSub = ac16 & 3;
    const uint32_t sABase = pf80_su32(sA[akTile]);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int lr = ar0 + p * 16;
      const size_t gr = m0 + (size_t)lr;
      const bool valid = (gr < rows);
      pf80_cp16_sz(sABase + (uint32_t)pf80_sw64(lr, aSub),
                   ah + (valid ? gr : 0u) * 128u + (size_t)(ac16 << 3), valid ? 16 : 0);
    }

    // B loader: 4 lanes/row (64B coalesced) x 64 rows/step x 2 steps = 128 rows; cache-all (L1+L2) for shared W.
    const int bc16 = tid & 3;
    const int br0 = tid >> 2;  // 0..63
    const uint32_t bSwOff = (uint32_t)pf80_sw64(br0, bc16);
    const uint32_t sB0Base = pf80_su32(uStage.sB[0]);
    const uint32_t sB1Base = pf80_su32(uStage.sB[1]);

    auto loadB = [&](uint32_t dstBase, int n0, int kTile) {
      const size_t kOff = (size_t)(kTile * 32 + (bc16 << 3));
      pf80_cp16_ca(dstBase + bSwOff, wOut + (size_t)(n0 + br0) * 128u + kOff);
      pf80_cp16_ca(dstBase + bSwOff + 4096u, wOut + (size_t)(n0 + br0 + 64) * 128u + kOff);
    };

    loadB(sB0Base, 0, 0);
    pf80_cp_commit();
    pf80_cp_wait<0>();
    __syncthreads();

    const int aRowBase = wm * 32 + (lane & 15);
    const int aC16 = lane >> 4;
    const uint32_t aOff0 = (uint32_t)pf80_sw64(aRowBase, aC16);
    const uint32_t aOff1 = (uint32_t)pf80_sw64(aRowBase, 2 + aC16);
    const int bRowBase = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
    const int bC16 = (lane >> 3) & 1;
    const uint32_t bOff0 = (uint32_t)pf80_sw64(bRowBase, bC16);
    const uint32_t bOff1 = (uint32_t)pf80_sw64(bRowBase, 2 + bC16);
    const int gLane = lane >> 2;
    const int tig = lane & 3;
    const int epiLr0 = wm * 16 + gLane;
    const int epiLr1 = epiLr0 + 8;
    const int epiXor = (epiLr0 & 7) << 2;

    for (int ch = 0; ch < 4; ++ch) {
      const int n0 = ch * 128;
      if (ch > 0) {
        loadB(sB0Base, n0, 0);
        pf80_cp_commit();
        pf80_cp_wait<0>();
        __syncthreads();
      }

      float acc[2][8][4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t curB = (k & 1) ? sB1Base : sB0Base;
        if (k + 1 < 4) {
          loadB((k & 1) ? sB0Base : sB1Base, n0, k + 1);
          pf80_cp_commit();
        }
        const uint32_t curA = pf80_su32(sA[k]);
        uint32_t a0[2][4], a1[2][4], b[2][4];
        pf80_ldsm4(a0[0], curA + aOff0);
        pf80_ldsm4(a0[1], curA + aOff0 + 1024u);
        pf80_ldsm4(b[0], curB + bOff0);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          if (jj + 1 < 4) {
            pf80_ldsm4(b[(jj + 1) & 1], curB + bOff0 + (uint32_t)((jj + 1) * 1024));
          } else {
            pf80_ldsm4(a1[0], curA + aOff1);
            pf80_ldsm4(a1[1], curA + aOff1 + 1024u);
            pf80_ldsm4(b[(jj + 1) & 1], curB + bOff1);
          }
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            pf80_mmaF16(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
            pf80_mmaF16(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
          }
        }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          if (jj + 1 < 4) pf80_ldsm4(b[(jj + 1) & 1], curB + bOff1 + (uint32_t)((jj + 1) * 1024));
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            pf80_mmaF16(acc[i][2 * jj], a1[i], b[jj & 1][0], b[jj & 1][1]);
            pf80_mmaF16(acc[i][2 * jj + 1], a1[i], b[jj & 1][2], b[jj & 1][3]);
          }
        }
        if (k + 1 < 4) {
          pf80_cp_wait<0>();
          __syncthreads();
        }
      }
      __syncthreads();

      // Bank-conflict-free epilogue in 2 half-batches of 64 rows via 16 KB uStage.sOutH2 (aliases sB).
      const size_t colIdx8 = (size_t)(ch * 16 + ac16);
#pragma unroll
      for (int bt = 0; bt < 2; ++bt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int swCol2 = (wn * 32 + j * 4 + tig) ^ epiXor;
          uStage.sOutH2[epiLr0][swCol2] = pf80_packH2(acc[bt][j][0], acc[bt][j][1]);
          uStage.sOutH2[epiLr1][swCol2] = pf80_packH2(acc[bt][j][2], acc[bt][j][3]);
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int lr = ar0 + p * 16;
          const int actualRow = (lr >> 4) * 32 + bt * 16 + (lr & 15);
          const size_t gr = m0 + (size_t)actualRow;
          if (gr < rows) {
            const int swCol2 = (ac16 * 4) ^ ((lr & 7) << 2);
            const uint4 oU = *reinterpret_cast<const uint4*>(&uStage.sOutH2[lr][swCol2]);
            uint4* __restrict__ zPtr = reinterpret_cast<uint4*>(z + gr * 512u) + colIdx8;
            const uint4 zU = *zPtr;
            const uint4 gU = reinterpret_cast<const uint4*>(g + gr * 512u)[colIdx8];
            float zv[8], ov[8], gv[8];
            unpackBf16x8(zU, zv);
            unpackHalfx8(oU, ov);
            unpackHalfx8(gU, gv);
#pragma unroll
            for (int m = 0; m < 8; ++m) zv[m] += ov[m] * pf80_fastSigm(gv[m]);
            *zPtr = packBf16x8(zv);
          }
        }
        __syncthreads();
      }
    }
  }

  // Phase 2: Warp-register LN + Quant/Half + H=4 bias reading z directly from L2 cache (128 KB CTA footprint).
  float wnReg[16], bnReg[16];
  pf80_preloadAffine512(wnReg, bnReg, wNext, bNext, lane);
  for (int s = 0; s < 16; ++s) {
    const size_t r = m0 + (size_t)(warp + s * 8);
    if constexpr (OUT_I8) {
      if (r >= padRows) break;
      if (r >= rows) {
        if (lane == 0) xNextSc[r] = 0.f;
        uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(xNextI8 + r * 512u);
        dst8[lane] = make_uint2(0u, 0u);
        dst8[32 + lane] = make_uint2(0u, 0u);
        continue;
      }
    } else {
      if (r >= rows) break;
    }
    // The CTA updated z before the barrier. Use a regular load for these rows.
    uint4* zr = reinterpret_cast<uint4*>(z + r * 512u);
    float v[16];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      unpackBf16x8(zr[k * 32 + lane], v + k * 8);
      const float* vs = v + k * 8;
      sum += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
    }
    const float mu = warpSum32(sum) * (1.f / 512.f);
    float var = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float d = v[i] - mu;
      v[i] = d;
      var += d * d;
    }
    const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = fmaf(v[i] * inv, wnReg[i], bnReg[i]);

    if constexpr (OUT_I8) {
      pf80_quantReg512ToI8(v, xNextI8 + r * 512u, xNextSc, r, lane);
    } else {
      uint4* __restrict__ xr = reinterpret_cast<uint4*>(xNextH + r * 512u);
#pragma unroll
      for (int k = 0; k < 2; ++k) xr[k * 32 + lane] = packHalfx8(v + k * 8);
    }
    if constexpr (FUSE_BIAS_H4) {
      const size_t globalRow = rowBase + r;
      const int rowI = (int)(globalRow / (size_t)T);
      const int colJ = (int)(globalRow - (size_t)rowI * (size_t)T);
      projectBiasH4FromReg512(v, biasW, biasTH, biasF, rowI, colJ, T, Tpad, globalRow, lane);
    }
  }
#else
  (void)ah; (void)wOut; (void)z; (void)g; (void)xNextH; (void)xNextI8; (void)xNextSc;
  (void)rows; (void)padRows; (void)wNext; (void)bNext; (void)eps;
  (void)biasW; (void)biasTH; (void)biasF; (void)rowBase; (void)T; (void)Tpad;
  __trap();
#endif
}

// V3 Mega-Fusion #2: Fused K=128 -> N=512 triAttnStart output_projection (HMMA.16816, BM=128, BK=32, 8 warps)
// + residual add into z + transpose + triAttnEnd LayerNorm -> (xEndI8/xEndSc OR xEndH) + optional H=4 eaBias!
// Eliminates the 1 GB updH write + read and updH buffer completely. 48.0 KB SMEM -> 2 CTAs/SM (16 warps/SM).
template <bool OUT_I8, bool FUSE_BIAS_H4>
__global__ void __launch_bounds__(256, 2)
triAttnStartOutProjAddTransposeLn512K(const half* __restrict__ oH, const half* __restrict__ wOut,
                                      __nv_bfloat16* __restrict__ z,
                                      half* __restrict__ xEndH, int8_t* __restrict__ xEndI8, float* __restrict__ xEndSc,
                                      int b0, int nb, int T, size_t padP,
                                      const float* __restrict__ wEnd, const float* __restrict__ bEnd, float eps,
                                      const half* __restrict__ biasW, half* __restrict__ biasTH, float* __restrict__ biasF,
                                      int Tpad) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) uint8_t sA[4][128 * 64];
  __shared__ __align__(16) union {
    uint8_t sB[2][128 * 64];
    uint32_t sOutH2[64][64];
  } uStage;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp & 3;
  const int wn = warp >> 2;
  const size_t total = (size_t)nb * (size_t)T;
  const size_t m0 = (size_t)blockIdx.x * 128u;
  const size_t zRowBase = (size_t)b0 * (size_t)T;

  const int ac16 = tid & 15;
  const int ar0 = tid >> 4;
  const int akTile = ac16 >> 2;
  const int aSub = ac16 & 3;
  const uint32_t sABase = pf80_su32(sA[akTile]);
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int lr = ar0 + p * 16;
    const size_t q = m0 + (size_t)lr;
    const bool valid = (q < total);
    pf80_cp16_sz(sABase + (uint32_t)pf80_sw64(lr, aSub),
                 oH + (valid ? q : 0u) * 128u + (size_t)(ac16 << 3), valid ? 16 : 0);
  }

  const int bc16 = tid & 3;
  const int br0 = tid >> 2;
  const uint32_t bSwOff = (uint32_t)pf80_sw64(br0, bc16);
  const uint32_t sB0Base = pf80_su32(uStage.sB[0]);
  const uint32_t sB1Base = pf80_su32(uStage.sB[1]);

  auto loadB = [&](uint32_t dstBase, int n0, int kTile) {
    const size_t kOff = (size_t)(kTile * 32 + (bc16 << 3));
    pf80_cp16_ca(dstBase + bSwOff, wOut + (size_t)(n0 + br0) * 128u + kOff);
    pf80_cp16_ca(dstBase + bSwOff + 4096u, wOut + (size_t)(n0 + br0 + 64) * 128u + kOff);
  };

  loadB(sB0Base, 0, 0);
  pf80_cp_commit();
  pf80_cp_wait<0>();
  __syncthreads();

  const int aRowBase = wm * 32 + (lane & 15);
  const int aC16 = lane >> 4;
  const uint32_t aOff0 = (uint32_t)pf80_sw64(aRowBase, aC16);
  const uint32_t aOff1 = (uint32_t)pf80_sw64(aRowBase, 2 + aC16);
  const int bRowBase = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bC16 = (lane >> 3) & 1;
  const uint32_t bOff0 = (uint32_t)pf80_sw64(bRowBase, bC16);
  const uint32_t bOff1 = (uint32_t)pf80_sw64(bRowBase, 2 + bC16);
  const int gLane = lane >> 2;
  const int tig = lane & 3;
  const int epiLr0 = wm * 16 + gLane;
  const int epiLr1 = epiLr0 + 8;
  const int epiXor = (epiLr0 & 7) << 2;

  for (int ch = 0; ch < 4; ++ch) {
    const int n0 = ch * 128;
    if (ch > 0) {
      loadB(sB0Base, n0, 0);
      pf80_cp_commit();
      pf80_cp_wait<0>();
      __syncthreads();
    }

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t curB = (k & 1) ? sB1Base : sB0Base;
      if (k + 1 < 4) {
        loadB((k & 1) ? sB0Base : sB1Base, n0, k + 1);
        pf80_cp_commit();
      }
      const uint32_t curA = pf80_su32(sA[k]);
      uint32_t a0[2][4], a1[2][4], b[2][4];
      pf80_ldsm4(a0[0], curA + aOff0);
      pf80_ldsm4(a0[1], curA + aOff0 + 1024u);
      pf80_ldsm4(b[0], curB + bOff0);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        if (jj + 1 < 4) {
          pf80_ldsm4(b[(jj + 1) & 1], curB + bOff0 + (uint32_t)((jj + 1) * 1024));
        } else {
          pf80_ldsm4(a1[0], curA + aOff1);
          pf80_ldsm4(a1[1], curA + aOff1 + 1024u);
          pf80_ldsm4(b[(jj + 1) & 1], curB + bOff1);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          pf80_mmaF16(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
          pf80_mmaF16(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
        }
      }
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        if (jj + 1 < 4) pf80_ldsm4(b[(jj + 1) & 1], curB + bOff1 + (uint32_t)((jj + 1) * 1024));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          pf80_mmaF16(acc[i][2 * jj], a1[i], b[jj & 1][0], b[jj & 1][1]);
          pf80_mmaF16(acc[i][2 * jj + 1], a1[i], b[jj & 1][2], b[jj & 1][3]);
        }
      }
      if (k + 1 < 4) {
        pf80_cp_wait<0>();
        __syncthreads();
      }
    }
    __syncthreads();

    const size_t colIdx8 = (size_t)(ch * 16 + ac16);
#pragma unroll
    for (int bt = 0; bt < 2; ++bt) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int swCol2 = (wn * 32 + j * 4 + tig) ^ epiXor;
        uStage.sOutH2[epiLr0][swCol2] = pf80_packH2(acc[bt][j][0], acc[bt][j][1]);
        uStage.sOutH2[epiLr1][swCol2] = pf80_packH2(acc[bt][j][2], acc[bt][j][3]);
      }
      __syncthreads();
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int lr = ar0 + p * 16;
        const int actualRow = (lr >> 4) * 32 + bt * 16 + (lr & 15);
        const size_t q = m0 + (size_t)actualRow;
        if (q < total) {
          const int swCol2 = (ac16 * 4) ^ ((lr & 7) << 2);
          const uint4 oU = *reinterpret_cast<const uint4*>(&uStage.sOutH2[lr][swCol2]);
          uint4* __restrict__ zPtr = reinterpret_cast<uint4*>(z + (zRowBase + q) * 512u) + colIdx8;
          float zv[8], ov[8];
          unpackBf16x8(*zPtr, zv);
          unpackHalfx8(oU, ov);
#pragma unroll
          for (int m = 0; m < 8; ++m) zv[m] += ov[m];
          *zPtr = packBf16x8(zv);
        }
      }
      __syncthreads();
    }
  }

  // Phase 2: Transpose-write LN(z_new) to xEnd[j, i] + optional eaBiasTH[h, j, i] reading z from L2!
  float wnReg[16], bnReg[16];
  pf80_preloadAffine512(wnReg, bnReg, wEnd, bEnd, lane);
  for (int s = 0; s < 16; ++s) {
    const size_t q = m0 + (size_t)(warp + s * 8);
    if (q >= total) break;
    const int da = (int)(q / (size_t)T);
    const int j = (int)(q - (size_t)da * (size_t)T);
    const int i = b0 + da;
    const size_t xEndRow = (size_t)j * (size_t)T + (size_t)i;

    // The CTA updated z before the barrier. Use a regular load for these rows.
    uint4* zr = reinterpret_cast<uint4*>(z + (zRowBase + q) * 512u);
    float v[16];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      unpackBf16x8(zr[k * 32 + lane], v + k * 8);
      const float* vs = v + k * 8;
      sum += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
    }
    const float mu = warpSum32(sum) * (1.f / 512.f);
    float var = 0.f;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const float d = v[m] - mu;
      v[m] = d;
      var += d * d;
    }
    const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
#pragma unroll
    for (int m = 0; m < 16; ++m) v[m] = fmaf(v[m] * inv, wnReg[m], bnReg[m]);

    if constexpr (OUT_I8) {
      pf80_quantReg512ToI8(v, xEndI8 + xEndRow * 512u, xEndSc, xEndRow, lane);
    } else {
      uint4* __restrict__ xer = reinterpret_cast<uint4*>(xEndH + xEndRow * 512u);
#pragma unroll
      for (int k = 0; k < 2; ++k) xer[k * 32 + lane] = packHalfx8(v + k * 8);
    }
    if constexpr (FUSE_BIAS_H4) {
      projectBiasH4FromReg512(v, biasW, biasTH, biasF, j, i, T, Tpad, xEndRow, lane);
    }
    if constexpr (OUT_I8) {
      const size_t P = (size_t)T * (size_t)T;
      if (i == T - 1 && j == T - 1 && padP > P) {
        for (size_t pr = P; pr < padP; ++pr) {
          if (lane == 0) xEndSc[pr] = 0.f;
          uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(xEndI8 + pr * 512u);
          dst8[lane] = make_uint2(0u, 0u);
          dst8[32 + lane] = make_uint2(0u, 0u);
        }
      }
    }
  }
#else
  (void)oH; (void)wOut; (void)z; (void)xEndH; (void)xEndI8; (void)xEndSc;
  (void)b0; (void)nb; (void)T; (void)padP; (void)wEnd; (void)bEnd; (void)eps;
  (void)biasW; (void)biasTH; (void)biasF; (void)Tpad;
  __trap();
#endif
}

// V3 Mega-Fusion #3: Fused transposed triAttnEnd K=128 -> N=512 output_projection (HMMA.16816, BM=128, BK=32, 8 warps)
// + residual add + transition LayerNorm (MODE 0=masked F32 hPage, MODE 1=dense Half hDenseH, MODE 2=dense INT8)!
// Reads compact oHAll [T, T, 128] (256 MB vs 1 GB updAll -> -768 MB peak VRAM + -2 GB HBM traffic per block!).
// 48.0 KB SMEM -> 2 CTAs/SM (16 warps/SM) on sm_80 & sm_86.
template <int MODE>
__global__ void __launch_bounds__(256, 2)
triAttnEndOutProjTransposedBridge512K(const half* __restrict__ oHAll, const half* __restrict__ wOut,
                                      __nv_bfloat16* __restrict__ z,
                                      float* __restrict__ hPage, half* __restrict__ hDenseH,
                                      int8_t* __restrict__ hDenseI8, float* __restrict__ hDenseSc,
                                      const float* __restrict__ valid,
                                      size_t r0, size_t n, size_t padN, int T,
                                      const float* __restrict__ nw, const float* __restrict__ nb_, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) uint8_t sA[4][128 * 64];
  __shared__ __align__(16) union {
    uint8_t sB[2][128 * 64];
    uint32_t sOutH2[64][64];
  } uStage;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp & 3;
  const int wn = warp >> 2;
  const size_t m0 = (size_t)blockIdx.x * 128u;

  if (m0 < n) {
    // Transposed load of compact 256B rows from oHAll[a*T + b, 0..127] (16 lanes x 16B = 100% coalesced per row!).
    const int ac16 = tid & 15;
    const int ar0 = tid >> 4;
    const int akTile = ac16 >> 2;
    const int aSub = ac16 & 3;
    const uint32_t sABase = pf80_su32(sA[akTile]);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int lr = ar0 + p * 16;
      const size_t localR = m0 + (size_t)lr;
      const bool validR = (localR < n);
      size_t srcRow = 0u;
      if (validR) {
        const size_t rowIdx = r0 + localR;
        const int b = (int)(rowIdx / (size_t)T);
        const int a = (int)(rowIdx - (size_t)b * (size_t)T);
        srcRow = (size_t)a * (size_t)T + (size_t)b;
      }
      pf80_cp16_sz(sABase + (uint32_t)pf80_sw64(lr, aSub),
                   oHAll + srcRow * 128u + (size_t)(ac16 << 3), validR ? 16 : 0);
    }

    const int bc16 = tid & 3;
    const int br0 = tid >> 2;
    const uint32_t bSwOff = (uint32_t)pf80_sw64(br0, bc16);
    const uint32_t sB0Base = pf80_su32(uStage.sB[0]);
    const uint32_t sB1Base = pf80_su32(uStage.sB[1]);

    auto loadB = [&](uint32_t dstBase, int n0, int kTile) {
      const size_t kOff = (size_t)(kTile * 32 + (bc16 << 3));
      pf80_cp16_ca(dstBase + bSwOff, wOut + (size_t)(n0 + br0) * 128u + kOff);
      pf80_cp16_ca(dstBase + bSwOff + 4096u, wOut + (size_t)(n0 + br0 + 64) * 128u + kOff);
    };

    loadB(sB0Base, 0, 0);
    pf80_cp_commit();
    pf80_cp_wait<0>();
    __syncthreads();

    const int aRowBase = wm * 32 + (lane & 15);
    const int aC16 = lane >> 4;
    const uint32_t aOff0 = (uint32_t)pf80_sw64(aRowBase, aC16);
    const uint32_t aOff1 = (uint32_t)pf80_sw64(aRowBase, 2 + aC16);
    const int bRowBase = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
    const int bC16 = (lane >> 3) & 1;
    const uint32_t bOff0 = (uint32_t)pf80_sw64(bRowBase, bC16);
    const uint32_t bOff1 = (uint32_t)pf80_sw64(bRowBase, 2 + bC16);
    const int gLane = lane >> 2;
    const int tig = lane & 3;
    const int epiLr0 = wm * 16 + gLane;
    const int epiLr1 = epiLr0 + 8;
    const int epiXor = (epiLr0 & 7) << 2;

    for (int ch = 0; ch < 4; ++ch) {
      const int n0 = ch * 128;
      if (ch > 0) {
        loadB(sB0Base, n0, 0);
        pf80_cp_commit();
        pf80_cp_wait<0>();
        __syncthreads();
      }

      float acc[2][8][4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t curB = (k & 1) ? sB1Base : sB0Base;
        if (k + 1 < 4) {
          loadB((k & 1) ? sB0Base : sB1Base, n0, k + 1);
          pf80_cp_commit();
        }
        const uint32_t curA = pf80_su32(sA[k]);
        uint32_t a0[2][4], a1[2][4], b[2][4];
        pf80_ldsm4(a0[0], curA + aOff0);
        pf80_ldsm4(a0[1], curA + aOff0 + 1024u);
        pf80_ldsm4(b[0], curB + bOff0);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          if (jj + 1 < 4) {
            pf80_ldsm4(b[(jj + 1) & 1], curB + bOff0 + (uint32_t)((jj + 1) * 1024));
          } else {
            pf80_ldsm4(a1[0], curA + aOff1);
            pf80_ldsm4(a1[1], curA + aOff1 + 1024u);
            pf80_ldsm4(b[(jj + 1) & 1], curB + bOff1);
          }
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            pf80_mmaF16(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
            pf80_mmaF16(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
          }
        }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          if (jj + 1 < 4) pf80_ldsm4(b[(jj + 1) & 1], curB + bOff1 + (uint32_t)((jj + 1) * 1024));
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            pf80_mmaF16(acc[i][2 * jj], a1[i], b[jj & 1][0], b[jj & 1][1]);
            pf80_mmaF16(acc[i][2 * jj + 1], a1[i], b[jj & 1][2], b[jj & 1][3]);
          }
        }
        if (k + 1 < 4) {
          pf80_cp_wait<0>();
          __syncthreads();
        }
      }
      __syncthreads();

      const size_t colIdx8 = (size_t)(ch * 16 + ac16);
#pragma unroll
      for (int bt = 0; bt < 2; ++bt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int swCol2 = (wn * 32 + j * 4 + tig) ^ epiXor;
          uStage.sOutH2[epiLr0][swCol2] = pf80_packH2(acc[bt][j][0], acc[bt][j][1]);
          uStage.sOutH2[epiLr1][swCol2] = pf80_packH2(acc[bt][j][2], acc[bt][j][3]);
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int lr = ar0 + p * 16;
          const int actualRow = (lr >> 4) * 32 + bt * 16 + (lr & 15);
          const size_t localR = m0 + (size_t)actualRow;
          if (localR < n) {
            const size_t rowIdx = r0 + localR;
            const int swCol2 = (ac16 * 4) ^ ((lr & 7) << 2);
            const uint4 oU = *reinterpret_cast<const uint4*>(&uStage.sOutH2[lr][swCol2]);
            uint4* __restrict__ zPtr = reinterpret_cast<uint4*>(z + rowIdx * 512u) + colIdx8;
            float zv[8], ov[8];
            unpackBf16x8(*zPtr, zv);
            unpackHalfx8(oU, ov);
#pragma unroll
            for (int m = 0; m < 8; ++m) zv[m] += ov[m];
            *zPtr = packBf16x8(zv);
          }
        }
        __syncthreads();
      }
    }
  }

  // Phase 2: Transition LayerNorm reading z from L2 cache (MODE 0=masked F32, 1=dense Half, 2=dense I8, 3=masked Half).
  float wnReg[16], bnReg[16];
  pf80_preloadAffine512(wnReg, bnReg, nw, nb_, lane);
  for (int s = 0; s < 16; ++s) {
    const size_t localR = m0 + (size_t)(warp + s * 8);
    if constexpr (MODE == 2) {
      if (localR >= padN) break;
      if (localR >= n) {
        if (lane == 0) hDenseSc[localR] = 0.f;
        uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(hDenseI8 + localR * 512u);
        dst8[lane] = make_uint2(0u, 0u);
        dst8[32 + lane] = make_uint2(0u, 0u);
        continue;
      }
    } else {
      if (localR >= n) break;
    }
    const size_t rowIdx = r0 + localR;
    if constexpr (MODE == 0 || MODE == 3) {
      if (valid != nullptr && valid[rowIdx] == 0.f) {
        if constexpr (MODE == 0) {
          float4* __restrict__ hr = reinterpret_cast<float4*>(hPage + localR * 512u);
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int fIdx = (k * 32 + lane) * 2;
            hr[fIdx + 0] = make_float4(bnReg[k * 8 + 0], bnReg[k * 8 + 1], bnReg[k * 8 + 2], bnReg[k * 8 + 3]);
            hr[fIdx + 1] = make_float4(bnReg[k * 8 + 4], bnReg[k * 8 + 5], bnReg[k * 8 + 6], bnReg[k * 8 + 7]);
          }
        } else {
          uint4* __restrict__ hr = reinterpret_cast<uint4*>(hDenseH + localR * 512u);
#pragma unroll
          for (int k = 0; k < 2; ++k) hr[k * 32 + lane] = packHalfx8(bnReg + k * 8);
        }
        continue;
      }
    }
    // The CTA updated z before the barrier. Use a regular load for these rows.
    uint4* zr = reinterpret_cast<uint4*>(z + rowIdx * 512u);
    float v[16];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      unpackBf16x8(zr[k * 32 + lane], v + k * 8);
      const float* vs = v + k * 8;
      sum += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
    }
    const float mu = warpSum32(sum) * (1.f / 512.f);
    float var = 0.f;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const float d = v[m] - mu;
      v[m] = d;
      var += d * d;
    }
    const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);
#pragma unroll
    for (int m = 0; m < 16; ++m) v[m] = fmaf(v[m] * inv, wnReg[m], bnReg[m]);

    if constexpr (MODE == 0) {
      float4* __restrict__ hr = reinterpret_cast<float4*>(hPage + localR * 512u);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int fIdx = (k * 32 + lane) * 2;
        const float* ys = v + k * 8;
        hr[fIdx + 0] = make_float4(ys[0], ys[1], ys[2], ys[3]);
        hr[fIdx + 1] = make_float4(ys[4], ys[5], ys[6], ys[7]);
      }
    } else if constexpr (MODE == 1 || MODE == 3) {
      uint4* __restrict__ hr = reinterpret_cast<uint4*>(hDenseH + localR * 512u);
#pragma unroll
      for (int k = 0; k < 2; ++k) hr[k * 32 + lane] = packHalfx8(v + k * 8);
    } else {
      pf80_quantReg512ToI8(v, hDenseI8 + localR * 512u, hDenseSc, localR, lane);
    }
  }
#else
  (void)oHAll; (void)wOut; (void)z; (void)hPage; (void)hDenseH; (void)hDenseI8; (void)hDenseSc;
  (void)valid; (void)r0; (void)n; (void)padN; (void)T; (void)nw; (void)nb_; (void)eps;
  __trap();
#endif
}

// V3 Kernel #4: Tensor-Core HMMA.16816 fused Add + Dual LN + pair_attention bias (paH <= 16)!
// Replaces 16-head scalar H2F2 + FFMA + SHFL (~500 inst/row) in projectPaBiasFromReg512 with 4-warp split-K
// mma.sync.m16n8k16 (~1 HMMA/warp-row, exact FP32 acc), lifting addBf16FloatDualLn to HBM bandwidth SOL!
// SMEM = 22.0 KB (16 KB sA + 2 KB sB + 4 KB sRed) -> 6+ CTAs/SM on sm_80 and 4+ CTAs/SM on sm_86.
template <bool OUT2_I8, bool HAS_OUT2>
__global__ void __launch_bounds__(128, 4)
addBf16FloatDualLnTc512K(__nv_bfloat16* __restrict__ z, const float* __restrict__ o, size_t rows, size_t padRows,
                         const float* __restrict__ w1, const float* __restrict__ b1,
                         half* __restrict__ out2H, int8_t* __restrict__ out2I8, float* __restrict__ out2Sc,
                         const float* __restrict__ w2, const float* __restrict__ b2,
                         float eps, const half* __restrict__ paBiasW, float* __restrict__ paBiasOut, int paH) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) uint8_t sA[32][16 * 32];  // 16,384 B: 32 K-tiles x (16 rows x 16 half swizzled)
  __shared__ __align__(16) uint8_t sB[4][16 * 32];   //  2,048 B: per-warp 16x16 half weight tile
  __shared__ __align__(16) float sRed[4][16][16];    //  4,096 B: split-K partial sum reduction

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t m0 = (size_t)blockIdx.x * 16u;

  // Phase 1: Each warp processes 4 rows -> update z, write out2 (I8 or Half), pack LN1 -> sA[32][16*32].
  for (int s = 0; s < 4; ++s) {
    const int lr = warp + s * 4;
    const size_t r = m0 + (size_t)lr;
    if (r >= rows) {
      if constexpr (OUT2_I8 && HAS_OUT2) {
        if (r < padRows) {
          if (lane == 0) out2Sc[r] = 0.f;
          uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(out2I8 + r * 512u);
          dst8[lane] = make_uint2(0u, 0u);
          dst8[32 + lane] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int c16 = k * 32 + lane;
        *reinterpret_cast<uint4*>(sA[c16 >> 1] + pf80_sw32(lr, c16 & 1)) = make_uint4(0u, 0u, 0u, 0u);
      }
      continue;
    }

    uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + r * 512u);
    const float4* __restrict__ orow = reinterpret_cast<const float4*>(o + r * 512u);
    float v[16];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx = k * 32 + lane;
      const int fIdx = idx * 2;
      float zv[8];
      unpackBf16x8(zr[idx], zv);
      const float4 o0 = orow[fIdx + 0];
      const float4 o1 = orow[fIdx + 1];
      zv[0] += o0.x; zv[1] += o0.y; zv[2] += o0.z; zv[3] += o0.w;
      zv[4] += o1.x; zv[5] += o1.y; zv[6] += o1.z; zv[7] += o1.w;
      const uint4 packed = packBf16x8(zv);
      zr[idx] = packed;
      float* vs = v + k * 8;
      unpackBf16x8(packed, vs);
      sum += ((vs[0] + vs[1]) + (vs[2] + vs[3])) + ((vs[4] + vs[5]) + (vs[6] + vs[7]));
    }
    const float mu = warpSum32(sum) * (1.f / 512.f);
    float var = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float d = v[i] - mu;
      v[i] = d;
      var += d * d;
    }
    const float inv = rsqrtf(warpSum32(var) * (1.f / 512.f) + eps);

    if constexpr (HAS_OUT2) {
      float c[16];
      applyLnAffine512(c, v, inv, w2, b2, lane);
      if constexpr (OUT2_I8) {
        pf80_quantReg512ToI8(c, out2I8 + r * 512u, out2Sc, r, lane);
      } else {
        uint4* __restrict__ y2r = reinterpret_cast<uint4*>(out2H + r * 512u);
#pragma unroll
        for (int k = 0; k < 2; ++k) y2r[k * 32 + lane] = packHalfx8(c + k * 8);
      }
    }
    applyLnAffine512(v, v, inv, w1, b1, lane);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int c16 = k * 32 + lane;
      *reinterpret_cast<uint4*>(sA[c16 >> 1] + pf80_sw32(lr, c16 & 1)) = packHalfx8(v + k * 8);
    }
  }
  __syncthreads();

  // Phase 2: 4-warp split-K HMMA.16816 (16 rows x 16 heads x K=512 -> 8 K-tiles/warp, zero CTA barriers!).
  if (m0 < rows) {
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const int hRow = lane >> 1;   // 0..15
    const int wSub = lane & 1;    // 0..1
    const uint32_t sBW = pf80_su32(sB[warp]);
    const uint32_t wStoreOff = (uint32_t)pf80_sw32(hRow, wSub);
    const uint32_t aSwOff = (uint32_t)pf80_sw32(lane & 15, lane >> 4);
    const uint32_t bSwOff = (uint32_t)pf80_sw32((lane & 7) + ((lane >> 4) << 3), (lane >> 3) & 1);
    const bool hValid = (hRow < paH);
    const half* __restrict__ wRowPtr = hValid ? (paBiasW + (size_t)hRow * 512u) : nullptr;
    const bool twoN = (paH > 8);

#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const int kTile = warp * 8 + kt;
      const uint4 wU = hValid ? __ldg(reinterpret_cast<const uint4*>(wRowPtr + (size_t)(kTile * 16 + (wSub << 3))))
                              : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sB[warp] + wStoreOff) = wU;
      __syncwarp();
      uint32_t aF[4], bF[4];
      pf80_ldsm4(aF, pf80_su32(sA[kTile]) + aSwOff);
      pf80_ldsm4(bF, sBW + bSwOff);
      pf80_mmaF16(acc0, aF, bF[0], bF[1]);
      if (twoN) pf80_mmaF16(acc1, aF, bF[2], bF[3]);
      __syncwarp();
    }
    const int gLane = lane >> 2;
    const int tig = lane & 3;
    sRed[warp][gLane][tig * 2 + 0] = acc0[0];
    sRed[warp][gLane][tig * 2 + 1] = acc0[1];
    sRed[warp][gLane + 8][tig * 2 + 0] = acc0[2];
    sRed[warp][gLane + 8][tig * 2 + 1] = acc0[3];
    if (twoN) {
      sRed[warp][gLane][8 + tig * 2 + 0] = acc1[0];
      sRed[warp][gLane][8 + tig * 2 + 1] = acc1[1];
      sRed[warp][gLane + 8][8 + tig * 2 + 0] = acc1[2];
      sRed[warp][gLane + 8][8 + tig * 2 + 1] = acc1[3];
    }
  }
  __syncthreads();

  if (m0 < rows) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = p * 128 + tid;
      const int lr = idx >> 4;
      const int h = idx & 15;
      const size_t r = m0 + (size_t)lr;
      if (r < rows && h < paH) {
        paBiasOut[r * (size_t)paH + (size_t)h] =
            (sRed[0][lr][h] + sRed[1][lr][h]) + (sRed[2][lr][h] + sRed[3][lr][h]);
      }
    }
  }
#else
  (void)z; (void)o; (void)rows; (void)padRows; (void)w1; (void)b1; (void)out2H; (void)out2I8; (void)out2Sc;
  (void)w2; (void)b2; (void)eps; (void)paBiasW; (void)paBiasOut; (void)paH;
  __trap();
#endif
}

// Runtime loaded-code sm_80+ probe (8119b522 portability rule: T4-only binaries on A100 safely fall back to Wave-3).
inline bool ready80() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static LF_TLS int s_ready[64] = {};  // 0=unchecked, 1=ready, -1=unavailable
  if (s_ready[dev] != 0) return s_ready[dev] > 0;
  if (capturingNow()) return false;
  int maj = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj < 8) {
    s_ready[dev] = -1;
    return false;
  }
  cudaFuncAttributes attr{};
  cudaError_t err = cudaFuncGetAttributes(&attr, &triOutProjGateAddLn512K<false, false>);
  if (err != cudaSuccess) {
    cudaGetLastError();
    s_ready[dev] = -1;
    return false;
  }
  s_ready[dev] = (attr.ptxVersion >= 80) ? 1 : -1;
  return s_ready[dev] > 0;
}

#endif  // LF_OFOLD_PAIRFUSE80_V3

// ---------------------------------------------------------------- host launch wrappers
inline void launchLnBf16ToHalf512(const __nv_bfloat16* x, half* y, size_t rows,
                                  const float* w, const float* b, float eps = 1e-5f) {
  if (!rows) return;
#if LF_OFOLD_PAIRFUSE80_V2
  if ((((uintptr_t)x | (uintptr_t)y) & 15u) == 0 &&
      (!w || (((uintptr_t)w) & 15u) == 0) && (!b || (((uintptr_t)b) & 15u) == 0)) {
    lnBf16ToHalf512V2K<<<blocks(rows * 32u, 128), 128, 0, STREAM>>>(x, y, rows, w, b, eps);
    return;
  }
#endif
  lnBf16ToHalf512K<<<blocks(rows * 32u, 128), 128, 0, STREAM>>>(x, y, rows, w, b, eps);
}

#if LF_OFOLD_PAIRFUSE80_I8
inline void launchLnBf16ToI8_512(const __nv_bfloat16* x, int8_t* xI8, float* xSc, size_t rows, size_t padRows,
                                 const float* w, const float* b, float eps = 1e-5f) {
  if (!padRows) return;
  lnBf16ToI8_512K<<<blocks(padRows * 32u, 128), 128, 0, STREAM>>>(x, xI8, xSc, rows, padRows, w, b, eps);
}
#endif

template <class TI, class TO>
inline bool tryLnBf16ToHalf512(const TI* x, TO* y, size_t rows, int C,
                               const float* w = nullptr, const float* b = nullptr, float eps = 1e-5f) {
  if constexpr (std::is_same_v<TI, __nv_bfloat16> && std::is_same_v<TO, half>) {
    if (!EXACT && C == 512 && (((uintptr_t)x | (uintptr_t)y) & 7u) == 0) {
      launchLnBf16ToHalf512(x, y, rows, w, b, eps);
      return true;
    }
  }
  return false;
}

inline void launchTriGatePerm16Half(half* dst, const half* a, const half* ag, const float* mask2, int T, int Tp, int Hm) {
  if (!T || !Hm) return;
  dim3 grid((Tp + 63) / 64, Tp, (Hm + 63) / 64);
  triGatePerm16HalfK<<<grid, 256, 0, STREAM>>>(dst, a, ag, mask2, T, Tp, Hm);
}

inline void launchTriTransposeLnToHalf(const float* ag, half* out, int T, int Tp, int Hm,
                                       const float* nw, const float* nb, float eps = 1e-5f) {
  if (!T || !Hm) return;
  if (Hm == 128) {
    triTransposeLnToHalf128K<<<dim3((T + 31) / 32, T), 256, 0, STREAM>>>(ag, out, T, Tp, nw, nb, eps);
  } else {
    const size_t P = (size_t)T * (size_t)T;
    float* tmpOut = tmpf(P * (size_t)Hm);
    perm(tmpOut, ag, T, T, Hm, Tp, 1, (long long)Tp * (long long)Tp);
    ln(tmpOut, out, P, Hm, nw, nb, 0, 0, eps);
    fr(tmpOut);
  }
}

// ---------------------------------------------------------------- Fused TriMult (BF16 pair, C=512)
// Takes precomputed half* x (LN(z) for this triMult); fuses epilogue triOutGateAdd + next LN->half IN-PLACE into x!
// When LF_OFOLD_PAIRFUSE80_V2=1, uses 128-bit uint4 kernels and optionally fuses next H=4 triAttn bias_projection!
inline bool canTriMultFused80(const L& p) {
  return !EXACT && p("left_projection/weight").h && p("left_gate_projection/weight").h &&
         p("right_projection/weight").h && p("right_gate_projection/weight").h &&
         p("output_projection/weight").h && p("gate_projection/weight").h;
}

inline void triMultFused80(const L& p, __nv_bfloat16* z, half* x, int T, const float* mask2, bool outgoing,
                           const float* nextLnW, const float* nextLnB,
                           const half* nextBiasW = nullptr, half* nextBiasTH = nullptr, float* nextBiasF = nullptr,
                           int nextBiasTpad = 0) {
  constexpr int C = 512;
  const size_t P = (size_t)T * (size_t)T;
  const int Hm = p.dim("left_projection/weight", 0);
  const int Tp = (T + 7) & ~7;
  const size_t P_pad = (size_t)Tp * (size_t)Tp;

  half* lh = tmp<half>(P_pad * (size_t)Hm);
  half* rh = tmp<half>(P_pad * (size_t)Hm);
#if LF_OFOLD_LIN80
  const half* wLR4 = lin80::getConcat4Half(p("left_projection/weight").h, Hm, p("left_gate_projection/weight").h, Hm,
                                           p("right_projection/weight").h, Hm, p("right_gate_projection/weight").h, Hm, C);
  if (wLR4) {
    const int rowsPerPage = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)128 << 20) / ((size_t)T * (size_t)(4 * Hm))));
    half* lr4 = tmp<half>((size_t)rowsPerPage * (size_t)T * (size_t)(4 * Hm));
    for (int r0 = 0; r0 < T; r0 += rowsPerPage) {
      const int nr = std::min(rowsPerPage, T - r0);
      lin80::gemmHalfOutRaw(x + (size_t)r0 * (size_t)T * (size_t)C, wLR4, lr4, (size_t)nr * (size_t)T, C, 4 * Hm);
      const int nrGrid = (r0 + nr == T) ? (Tp - r0) : nr;
      dim3 grid((Tp + 31) / 32, nrGrid, (Hm + 31) / 32);
      lin80::triGatePerm16LRK<<<grid, dim3(32, 8), 0, STREAM>>>(lh, rh, lr4, mask2, r0, nr, T, Tp, Hm);
    }
    fr(lr4);
  } else
#endif
  {
    half* aH = tmp<half>(P * (size_t)Hm);
    half* agH = tmp<half>(P * (size_t)Hm);
    gemmHalfOut80(x, p("left_projection/weight"), aH, P, C, Hm);
    gemmHalfOut80(x, p("left_gate_projection/weight"), agH, P, C, Hm);
    launchTriGatePerm16Half(lh, aH, agH, mask2, T, Tp, Hm);
    gemmHalfOut80(x, p("right_projection/weight"), aH, P, C, Hm);
    gemmHalfOut80(x, p("right_gate_projection/weight"), agH, P, C, Hm);
    launchTriGatePerm16Half(rh, aH, agH, mask2, T, Tp, Hm);
    fr(aH); fr(agH);
  }

  float* u = tmpf(P_pad * (size_t)Hm);
  bgemm16_80(lh, rh, u, Tp, Tp, Tp, Hm, (long long)P_pad, (long long)P_pad, (long long)P_pad,
             !outgoing, outgoing, Tp, Tp, Tp);
  fr(lh); fr(rh);

  half* ah = tmp<half>(P * (size_t)Hm);
  launchTriTransposeLnToHalf(u, ah, T, Tp, Hm, p("output_norm/weight"), p("output_norm/bias"));
  fr(u);

  const size_t page = std::max<size_t>(1, std::min<size_t>(P, ((size_t)128 << 20) / (size_t)C));
  const half* wOutH = p("output_projection/weight").h;
#if LF_OFOLD_PAIRFUSE80_V3
  const size_t kV3MinP_1 = (LF_OFOLD_PAIRFUSE80_V3_ALLN && ofo::useW6OnDevice(LF_OFOLD_PAIRFUSE80_V3_ALLN)) ? 16384u : 98304u;
  const bool fuseOutProj = (Hm == 128 && P >= kV3MinP_1 && ready80() && wOutH != nullptr &&
                            (((uintptr_t)wOutH | (uintptr_t)z | (uintptr_t)ah | (uintptr_t)x) & 15u) == 0);
#else
  const bool fuseOutProj = false;
#endif
  half* o = fuseOutProj ? nullptr : tmp<half>(std::min(P, page) * (size_t)C);
  half* g = tmp<half>(std::min(P, page) * (size_t)C);
  const bool fuseBias = (nextBiasW != nullptr && (nextBiasTH != nullptr || nextBiasF != nullptr));
  for (size_t r0 = 0; r0 < P; r0 += page) {
    const size_t n = std::min(page, P - r0);
    gemmHalfOut80(x + r0 * (size_t)C, p("gate_projection/weight"), g, n, C, C);
#if LF_OFOLD_PAIRFUSE80_V3
    if (fuseOutProj) {
      if (fuseBias) {
        triOutProjGateAddLn512K<false, true><<<blocks(n, 128), 256, 0, STREAM>>>(
            ah + r0 * (size_t)Hm, wOutH, z + r0 * (size_t)C, g, x + r0 * (size_t)C, nullptr, nullptr,
            n, n, nextLnW, nextLnB, 1e-5f, nextBiasW, nextBiasTH, nextBiasF, r0, T, nextBiasTpad);
      } else {
        triOutProjGateAddLn512K<false, false><<<blocks(n, 128), 256, 0, STREAM>>>(
            ah + r0 * (size_t)Hm, wOutH, z + r0 * (size_t)C, g, x + r0 * (size_t)C, nullptr, nullptr,
            n, n, nextLnW, nextLnB, 1e-5f, nullptr, nullptr, nullptr, 0, T, 0);
      }
      continue;
    }
#endif
    gemmHalfOut80(ah + r0 * (size_t)Hm, p("output_projection/weight"), o, n, Hm, C);
    // x[r0..r0+n] was just consumed by gate_projection and is never read again: overwrite in-place with next LN(z_new)!
#if LF_OFOLD_PAIRFUSE80_V2
    if (fuseBias) {
      triOutGateAddLnToHalf512V2K<true><<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
          z + r0 * (size_t)C, o, g, x + r0 * (size_t)C, n, nextLnW, nextLnB, 1e-5f,
          nextBiasW, nextBiasTH, nextBiasF, r0, T, nextBiasTpad);
    } else {
      triOutGateAddLnToHalf512V2K<false><<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
          z + r0 * (size_t)C, o, g, x + r0 * (size_t)C, n, nextLnW, nextLnB, 1e-5f,
          nullptr, nullptr, nullptr, 0, T, 0);
    }
#else
    (void)fuseBias; (void)nextBiasW; (void)nextBiasTH; (void)nextBiasF; (void)nextBiasTpad;
    triOutGateAddLnToHalf512K<<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
        z + r0 * (size_t)C, o, g, x + r0 * (size_t)C, n, nextLnW, nextLnB, 1e-5f);
#endif
  }
  (void)wOutH;
  fr(ah); fr(g); fr(o);
}

#if LF_OFOLD_PAIRFUSE80_I8 && PF80_HAS_LIN_I8
// Pre-quantized INT8 TriMult: consumes (xI8, xSc) directly with ZERO quantRowI8K for BOTH wLR4 and gate_projection,
// and overwrites (xI8, xSc) in-place with next sub-block's LN -> INT8 + optional fused H=4 triAttn bias!
inline void triMultFused80I8(const L& p, __nv_bfloat16* z, int8_t* xI8, float* xSc, int T, size_t padP,
                             const float* mask2, bool outgoing,
                             const float* nextLnW, const float* nextLnB,
                             const half* nextBiasW = nullptr, half* nextBiasTH = nullptr, float* nextBiasF = nullptr,
                             int nextBiasTpad = 0) {
  constexpr int C = 512;
  const size_t P = (size_t)T * (size_t)T;
  const int Hm = p.dim("left_projection/weight", 0);
  const int Tp = (T + 7) & ~7;
  const size_t P_pad = (size_t)Tp * (size_t)Tp;

  const half* wLR4 = lin80::getConcat4Half(p("left_projection/weight").h, Hm, p("left_gate_projection/weight").h, Hm,
                                           p("right_projection/weight").h, Hm, p("right_gate_projection/weight").h, Hm, C);
  const int maxRows = (int)std::max<size_t>(1, ((size_t)128 << 20) / ((size_t)T * (size_t)(4 * Hm)));
  half* ah = nullptr;
#if LF_OFOLD_TRIMULT80_I8
  if (!EXACT && T >= 128 && Hm == 128 && lin80::ready80() && (outgoing || maxRows >= 256)) {
    const int rowsPerPage = outgoing ? std::min(T, maxRows) : std::min(T, (maxRows / 256) * 256);
    const int Kp = (T + 63) & ~63;
    const int nChunks = outgoing ? 1 : ((Kp + 255) >> 8);
    int8_t* aI8 = tmp<int8_t>((size_t)Hm * (size_t)T * (size_t)Kp);
    int8_t* bI8 = tmp<int8_t>((size_t)Hm * (size_t)T * (size_t)Kp);
    float* aSc = tmpf((size_t)nChunks * (size_t)Hm * (size_t)T);
    float* bSc = tmpf((size_t)nChunks * (size_t)Hm * (size_t)T);
    half* lr4 = tmp<half>((size_t)rowsPerPage * (size_t)T * (size_t)(4 * Hm));
    for (int r0 = 0; r0 < T;) {
      int nr = std::min(rowsPerPage, T - r0);
      if (outgoing && T - r0 > rowsPerPage && (size_t)(T - r0 - rowsPerPage) * (size_t)T < 128u) nr = (T - r0) / 2;
      const size_t nRows = (size_t)nr * (size_t)T;
      if (!gemmPreQuantI8<half>(xI8 + (size_t)r0 * (size_t)T * (size_t)C, xSc + (size_t)r0 * (size_t)T,
                                wLR4, lr4, nRows, C, 4 * Hm)) {
        lfFailJob("ofold: gemmPreQuantI8 failed in triMultFused80I8 wLR4");
      }
      lin80::triGatePermI8LR(aI8, aSc, bI8, bSc, lr4, mask2, r0, nr, T, Kp, Hm, outgoing, outgoing ? 0 : (r0 >> 8));
      r0 += nr;
    }
    fr(lr4);
    __nv_bfloat16* ub = tmp<__nv_bfloat16>(P_pad * (size_t)Hm);
    lin80::triContractI8<__nv_bfloat16>(aI8, aSc, bI8, bSc, ub, T, Kp, Hm, Tp, (long long)P_pad, outgoing ? 0 : 256);
    fr(aI8); fr(bI8); fr(aSc); fr(bSc);
    ah = tmp<half>(P * (size_t)Hm);
    lin80::triTransposeLnToHalf_128<__nv_bfloat16>(ub, ah, T, Tp, p("output_norm/weight"), p("output_norm/bias"));
    fr(ub);
  } else
#endif
  {
    half* lh = tmp<half>(P_pad * (size_t)Hm);
    half* rh = tmp<half>(P_pad * (size_t)Hm);
    const int rowsPerPage = std::min(T, maxRows);
    half* lr4 = tmp<half>((size_t)rowsPerPage * (size_t)T * (size_t)(4 * Hm));
    for (int r0 = 0; r0 < T;) {
      int nr = std::min(rowsPerPage, T - r0);
      if (T - r0 > rowsPerPage && (size_t)(T - r0 - rowsPerPage) * (size_t)T < 128u) nr = (T - r0) / 2;
      const size_t nRows = (size_t)nr * (size_t)T;
      if (!gemmPreQuantI8<half>(xI8 + (size_t)r0 * (size_t)T * (size_t)C, xSc + (size_t)r0 * (size_t)T,
                                wLR4, lr4, nRows, C, 4 * Hm)) {
        lfFailJob("ofold: gemmPreQuantI8 failed in triMultFused80I8 wLR4");
      }
      const int nrGrid = (r0 + nr == T) ? (Tp - r0) : nr;
      dim3 grid((Tp + 31) / 32, nrGrid, (Hm + 31) / 32);
      lin80::triGatePerm16LRK<<<grid, dim3(32, 8), 0, STREAM>>>(lh, rh, lr4, mask2, r0, nr, T, Tp, Hm);
      r0 += nr;
    }
    fr(lr4);

    float* u = tmpf(P_pad * (size_t)Hm);
    bgemm16_80(lh, rh, u, Tp, Tp, Tp, Hm, (long long)P_pad, (long long)P_pad, (long long)P_pad,
               !outgoing, outgoing, Tp, Tp, Tp);
    fr(lh); fr(rh);

    ah = tmp<half>(P * (size_t)Hm);
    launchTriTransposeLnToHalf(u, ah, T, Tp, Hm, p("output_norm/weight"), p("output_norm/bias"));
    fr(u);
  }

  const size_t page = std::max<size_t>(256, std::min<size_t>(P, ((size_t)128 << 20) / (size_t)C));
  const half* wOutH = p("output_projection/weight").h;
#if LF_OFOLD_PAIRFUSE80_V3
  const size_t kV3MinP_2 = (LF_OFOLD_PAIRFUSE80_V3_ALLN && ofo::useW6OnDevice(LF_OFOLD_PAIRFUSE80_V3_ALLN)) ? 16384u : 98304u;
  const bool fuseOutProj = (Hm == 128 && P >= kV3MinP_2 && ready80() && wOutH != nullptr &&
                            (((uintptr_t)wOutH | (uintptr_t)z | (uintptr_t)ah) & 15u) == 0);
#else
  const bool fuseOutProj = false;
#endif
  half* o = fuseOutProj ? nullptr : tmp<half>(std::min(P, page) * (size_t)C);
  half* g = tmp<half>(std::min(P, page) * (size_t)C);
  const half* wGateH = p("gate_projection/weight").h;
  const bool fuseBias = (nextBiasW != nullptr && (nextBiasTH != nullptr || nextBiasF != nullptr));
  for (size_t r0 = 0; r0 < P;) {
    const size_t rem = P - r0;
    size_t n = std::min(page, rem);
    if (rem > page && rem - page < 128u) n = rem / 2;
    const size_t padN = (r0 + n == P && padP > P) ? (n + (padP - P)) : n;
    if (!gemmPreQuantI8<half>(xI8 + r0 * (size_t)C, xSc + r0, wGateH, g, n, C, C)) {
      lfFailJob("ofold: gemmPreQuantI8 failed in triMultFused80I8 gate");
    }
#if LF_OFOLD_PAIRFUSE80_V3
    if (fuseOutProj) {
      if (fuseBias) {
        triOutProjGateAddLn512K<true, true><<<blocks(padN, 128), 256, 0, STREAM>>>(
            ah + r0 * (size_t)Hm, wOutH, z + r0 * (size_t)C, g, nullptr, xI8 + r0 * (size_t)C, xSc + r0,
            n, padN, nextLnW, nextLnB, 1e-5f, nextBiasW, nextBiasTH, nextBiasF, r0, T, nextBiasTpad);
      } else {
        triOutProjGateAddLn512K<true, false><<<blocks(padN, 128), 256, 0, STREAM>>>(
            ah + r0 * (size_t)Hm, wOutH, z + r0 * (size_t)C, g, nullptr, xI8 + r0 * (size_t)C, xSc + r0,
            n, padN, nextLnW, nextLnB, 1e-5f, nullptr, nullptr, nullptr, 0, T, 0);
      }
      r0 += n;
      continue;
    }
#endif
    gemmHalfOut80(ah + r0 * (size_t)Hm, p("output_projection/weight"), o, n, Hm, C);
    if (fuseBias) {
      triOutGateAddLnToI8_512K<true><<<blocks(padN * 32u, 128), 128, 0, STREAM>>>(
          z + r0 * (size_t)C, o, g, xI8 + r0 * (size_t)C, xSc + r0, n, padN,
          nextLnW, nextLnB, 1e-5f, nextBiasW, nextBiasTH, nextBiasF, r0, T, nextBiasTpad);
    } else {
      triOutGateAddLnToI8_512K<false><<<blocks(padN * 32u, 128), 128, 0, STREAM>>>(
          z + r0 * (size_t)C, o, g, xI8 + r0 * (size_t)C, xSc + r0, n, padN,
          nextLnW, nextLnB, 1e-5f, nullptr, nullptr, nullptr, 0, T, 0);
    }
    r0 += n;
  }
  (void)wOutH;
  fr(ah); fr(g); fr(o);
}
#endif

// ---------------------------------------------------------------- Fused TriAttn MHA (FP16 gate + FP16 output)
inline bool canTriAttnFused80(const L& p) {
  const L a = p.sub("attention/projection");
  return !EXACT && p("bias_projection/weight").h &&
         a("query_projection/weight").h && a("key_projection/weight").h &&
         a("value_projection/weight").h && a("gate_projection/weight").h &&
         a("output_projection/weight").h &&
         (a.dim("query_projection/weight", 0) & 3) == 0;
}

#if LF_OFOLD_PAIRFUSE80_I8 && PF80_HAS_LIN_I8 && LF_OFOLD_FLASH80_V2
inline bool mhaHalf80ToHalfPreQuantI8(const L& a, const int8_t* x8, const float* xSc,
                                      int B, int Lq, int Lk, int C, int H,
                                      ofoldFlash80::AttnP16 ap16, half* updH) {
  if (EXACT || !ofoldFlash80::readyV2()) return false;
  const Wp qw = a("query_projection/weight"), kw = a("key_projection/weight"),
           vw = a("value_projection/weight"), gw = a("gate_projection/weight"),
           ow = a("output_projection/weight");
  if (!qw.h || !kw.h || !vw.h || !gw.h || !ow.h) return false;
  const int inner = a.dim("query_projection/weight", 0), D = inner / H, Cout = a.dim("output_projection/weight", 0);
  if (Lq != Lk || !ofoldFlash80::canLaunch16(B, Lq, Lk, H, D, inner, inner, inner, inner, inner)) return false;
  const size_t nqRows = (size_t)B * (size_t)Lq;
  if (!canPreQuantI8(nqRows, C, 4 * inner)) return false;
  const half* wQKVg = lin80::getConcat4Half(qw.h, inner, kw.h, inner, vw.h, inner, gw.h, inner, C);
  if (!wQKVg) return false;
  half* qkvgH = tmp<half>(nqRows * (size_t)(4 * inner));
  if (!gemmPreQuantI8<half>(x8, xSc, wQKVg, qkvgH, nqRows, C, 4 * inner)) {
    fr(qkvgH);
    return false;
  }
  half* oH = tmp<half>(nqRows * (size_t)inner);
  ap16.qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
  ap16.q = qkvgH; ap16.k = qkvgH + inner; ap16.v = qkvgH + 2 * inner; ap16.g = qkvgH + 3 * inner;
  ap16.ldq = ap16.ldk = ap16.ldv = ap16.ldg = 4 * inner;
  ap16.oH = oH; ap16.oF = nullptr;
  ap16.B = B; ap16.Lq = Lq; ap16.Lk = Lk; ap16.H = H; ap16.D = D; ap16.ldo = inner;
  const bool ok = ofoldFlash80::tryLaunch16(ap16);
  if (ok) gemmHalfOut80(oH, ow, updH, nqRows, inner, Cout);
  fr(qkvgH); fr(oH);
  return ok;
}
#if LF_OFOLD_PAIRFUSE80_V3
inline bool mhaHalf80AttnOnlyPreQuantI8(const L& a, const int8_t* x8, const float* xSc,
                                        int B, int Lq, int Lk, int C, int H,
                                        ofoldFlash80::AttnP16 ap16, half* oH) {
  if (EXACT || !ofoldFlash80::readyV2()) return false;
  const Wp qw = a("query_projection/weight"), kw = a("key_projection/weight"),
           vw = a("value_projection/weight"), gw = a("gate_projection/weight");
  if (!qw.h || !kw.h || !vw.h || !gw.h) return false;
  const int inner = a.dim("query_projection/weight", 0), D = inner / H;
  if (Lq != Lk || !ofoldFlash80::canLaunch16(B, Lq, Lk, H, D, inner, inner, inner, inner, inner)) return false;
  const size_t nqRows = (size_t)B * (size_t)Lq;
  if (!canPreQuantI8(nqRows, C, 4 * inner)) return false;
  const half* wQKVg = lin80::getConcat4Half(qw.h, inner, kw.h, inner, vw.h, inner, gw.h, inner, C);
  if (!wQKVg) return false;
  half* qkvgH = tmp<half>(nqRows * (size_t)(4 * inner));
  if (!gemmPreQuantI8<half>(x8, xSc, wQKVg, qkvgH, nqRows, C, 4 * inner)) {
    fr(qkvgH);
    return false;
  }
  ap16.qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
  ap16.q = qkvgH; ap16.k = qkvgH + inner; ap16.v = qkvgH + 2 * inner; ap16.g = qkvgH + 3 * inner;
  ap16.ldq = ap16.ldk = ap16.ldv = ap16.ldg = 4 * inner;
  ap16.oH = oH; ap16.oF = nullptr;
  ap16.B = B; ap16.Lq = Lq; ap16.Lk = Lk; ap16.H = H; ap16.D = D; ap16.ldo = inner;
  const bool ok = ofoldFlash80::tryLaunch16(ap16);
  fr(qkvgH);
  return ok;
}
#endif
#endif

#if LF_OFOLD_FLASH80_V2
inline bool mhaHalf80AttnOnly(const L& a, const half* xH, int B, int Lq, int Lk, int C, int H,
                              ofoldFlash80::AttnP16 ap16, half* oH) {
  if (EXACT || !ofoldFlash80::readyV2()) return false;
  const Wp qw = a("query_projection/weight"), kw = a("key_projection/weight"),
           vw = a("value_projection/weight"), gw = a("gate_projection/weight");
  if (!qw.h || !kw.h || !vw.h || !gw.h) return false;
  const int inner = a.dim("query_projection/weight", 0), D = inner / H;
  if (Lq != Lk || !ofoldFlash80::canLaunch16(B, Lq, Lk, H, D, inner, inner, inner, inner, inner)) return false;
  const size_t nqRows = (size_t)B * (size_t)Lq;
  ap16.qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
  ap16.oH = oH; ap16.oF = nullptr;
  ap16.B = B; ap16.Lq = Lq; ap16.Lk = Lk; ap16.H = H; ap16.D = D; ap16.ldo = inner;
#if LF_OFOLD_LIN80
  if (const half* wQKVg = lin80::getConcat4Half(qw.h, inner, kw.h, inner, vw.h, inner, gw.h, inner, C)) {
    half* qkvgH = tmp<half>(nqRows * (size_t)(4 * inner));
    lin80::gemmHalfOutRaw(xH, wQKVg, qkvgH, nqRows, C, 4 * inner);
    ap16.q = qkvgH; ap16.k = qkvgH + inner; ap16.v = qkvgH + 2 * inner; ap16.g = qkvgH + 3 * inner;
    ap16.ldq = ap16.ldk = ap16.ldv = ap16.ldg = 4 * inner;
    const bool ok = ofoldFlash80::tryLaunch16(ap16);
    fr(qkvgH);
    return ok;
  }
#endif
  const size_t qn = nqRows * (size_t)inner;
  half* qH = tmp<half>(qn); half* kH = tmp<half>(qn); half* vH = tmp<half>(qn); half* gH = tmp<half>(qn);
  gemmHalfOut80(xH, qw, qH, nqRows, C, inner);
  gemmHalfOut80(xH, kw, kH, nqRows, C, inner);
  gemmHalfOut80(xH, vw, vH, nqRows, C, inner);
  gemmHalfOut80(xH, gw, gH, nqRows, C, inner);
  ap16.q = qH; ap16.k = kH; ap16.v = vH; ap16.g = gH;
  ap16.ldq = ap16.ldk = ap16.ldv = ap16.ldg = inner;
  const bool ok = ofoldFlash80::tryLaunch16(ap16);
  fr(qH); fr(kH); fr(vH); fr(gH);
  return ok;
}

// All triangle calls here use the same tensor for Q, K and V. For
// triAttnEnd the update may reuse x, so project only after all its reads.
inline bool mhaTriSelfHalf80(const L& a, const half* x, int B, int T, int C, int H,
                             ofoldFlash80::AttnP16 ap16, half* upd) {
  const Wp ow = a("output_projection/weight");
  const int inner = a.dim("query_projection/weight", 0);
  if (!ow.h || a.dim("output_projection/weight", 0) != C) return false;
  const size_t rows = (size_t)B * T;
  half* attn = tmp<half>(rows * inner);
  const bool ok = mhaHalf80AttnOnly(a, x, B, T, T, C, H, ap16, attn);
  if (ok) gemmHalfOut80(attn, ow, upd, rows, inner, C);
  fr(attn);
  return ok;
}
#endif

inline void mhaTriAttnHalfOut80(const L& a, const half* xb, int B, int Lq, int Lk, int C, int H,
                                AttnP ap, half* updH) {
  const int inner = a.dim("query_projection/weight", 0);
  const int D = inner / H;
  const size_t qn = (size_t)B * (size_t)Lq * (size_t)inner;
  float* q = tmpf(qn);
  float* k = tmpf((size_t)B * (size_t)Lk * (size_t)inner);
  float* v = tmpf((size_t)B * (size_t)Lk * (size_t)inner);
  half* gH = tmp<half>(qn);
  float* o = tmpf(qn);
  lin(xb, a("query_projection/weight"), q, (size_t)B * (size_t)Lq, C, inner, a.opt("query_projection/bias"));
  lin(xb, a("key_projection/weight"), k, (size_t)B * (size_t)Lk, C, inner);
  lin(xb, a("value_projection/weight"), v, (size_t)B * (size_t)Lk, C, inner);
  gemmHalfOut80(xb, a("gate_projection/weight"), gH, (size_t)B * (size_t)Lq, C, inner);
  ap.q = q; ap.k = k; ap.v = v; ap.o = o;
  ap.B = B; ap.Lq = Lq; ap.Lk = Lk; ap.H = H; ap.D = D;
  ap.ldq = ap.ldk = ap.ldv = ap.ldo = inner;
  attention(ap);
  half* oH = tmp<half>(qn);
  mulSigToHalfFromHalfGateVec4K<<<blocks(qn >> 2, 256), 256, 0, STREAM>>>(oH, o, gH, qn >> 2);
  gemmHalfOut80(oH, a("output_projection/weight"), updH, (size_t)B * (size_t)Lq, inner, C);
  fr(oH); fr(q); fr(k); fr(v); fr(gH); fr(o);
}

// ---------------------------------------------------------------- Fused Pair Transition (Routed MoE or Dense SwiGLU)
// Supports:
//   - optional precomputed float* preH (Wave-2 T <= 512 path)
//   - optional transposed triAttnEnd update half* updTransposed (Wave-3 V2 single-pass paged bridge for ALL T, incl. N=1000!)
//   - optional pair_attention bias fusion (in-register dot product for paH <= 16, eliminating znPage + GEMM!)
//   - optional next block triMultOut LN output (half* nextXOut OR pre-quantized int8_t* nextXI8 + float* nextXSc!)
inline void pairTransitionFused80(const L& p, __nv_bfloat16* z, size_t P, const int* groups, const float* valid,
                                  float* preH,
                                  const L* paBiasL, float* paBiasOut, int paH,
                                  half* nextXOut, const float* nextLnW, const float* nextLnB,
                                  const half* updTransposed = nullptr, int T = 0,
                                  int8_t* nextXI8 = nullptr, float* nextXSc = nullptr, size_t padP = 0,
                                  const half* oHTransposed = nullptr, const half* oHOutW = nullptr) {
  constexpr int C = 512;
  const size_t maxPageRows = ((updTransposed != nullptr || oHTransposed != nullptr) && P > 262144u)
                                 ? (((size_t)64 << 20) / (size_t)C)
                                 : (((size_t)128 << 20) / (size_t)C);
  const size_t page = std::max<size_t>(65536, std::min<size_t>(P, maxPageRows));
  const bool dense = !p.has("feed_forward/router/weight");
  const float* paLnW = paBiasL ? (const float*)(*paBiasL)("pair_norm/weight") : nullptr;
  const float* paLnB = paBiasL ? (const float*)(*paBiasL)("pair_norm/bias") : nullptr;
  const Wp paBiasW = paBiasL ? (*paBiasL)("bias_projection/weight") : Wp();
#if LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8
  const bool fusePaBias = (paBiasL != nullptr && paBiasW.h != nullptr && paH > 0 && paH <= 16 &&
                           (((uintptr_t)paBiasW.h) & 15u) == 0);
#else
  const bool fusePaBias = false;
#endif
#if LF_OFOLD_PAIRFUSE80_V3
  const bool useTcPaBias = (fusePaBias && ready80());
  const bool useFusedOutEnd = (oHTransposed != nullptr && oHOutW != nullptr && ready80() &&
                               (((uintptr_t)oHTransposed | (uintptr_t)oHOutW | (uintptr_t)z) & 15u) == 0);
#else
  const bool useTcPaBias = false;
  const bool useFusedOutEnd = false;
  (void)oHTransposed; (void)oHOutW;
#endif

#if LF_OFOLD_HALF_MOE_BRIDGE
  const bool useHalfMoe = (!EXACT && !dense && !preH && ofo::useW6OnDevice(LF_OFOLD_HALF_MOE_BRIDGE));
#else
  constexpr bool useHalfMoe = false;
#endif
  float* h = preH ? preH : ((dense || useHalfMoe) ? nullptr : tmpf(std::min(P, page) * (size_t)C));
  half* hDenseH = (dense || useHalfMoe) ? tmp<half>(std::min(P, page) * (size_t)C) : nullptr;
  float* o = tmpf(std::min(P, page) * (size_t)C);
  // Reuse h (or hDenseH) as znPage when fusing pair_attention bias via fallback GEMM: 0 B extra allocation!
  half* znPage = (paBiasL && !fusePaBias) ? (h ? reinterpret_cast<half*>(h) : hDenseH) : nullptr;

  for (size_t r0 = 0; r0 < P;) {
    const size_t rem = P - r0;
    size_t n = std::min(page, rem);
    if (useFusedOutEnd && rem > page && rem - page < 98304u) n = ((rem / 2u) + 127u) & ~size_t(127u);
    __nv_bfloat16* zp = z + r0 * (size_t)C;
    if (dense) {
      const L ff = p.sub("feed_forward");
      const int Hd = ff.dim("gate_projection/weight", 0);
      const bool halfW = !EXACT && ff("gate_projection/weight").h && ff("value_projection/weight").h &&
                         ff("output_projection/weight").h && (Hd & 3) == 0;
#if LF_OFOLD_PAIRFUSE80_I8 && PF80_HAS_LIN_I8
      const half* wGV = halfW ? lin80::getConcat2Half(ff("gate_projection/weight").h, Hd,
                                                      ff("value_projection/weight").h, Hd, C)
                              : nullptr;
      if (wGV && canPreQuantI8(n, C, 2 * Hd)) {
        const size_t padN = (n + 15u) & ~size_t(15u);
        int8_t* hI8 = tmp<int8_t>(padN * (size_t)C);
        float* hSc = tmpf(padN);
#if LF_OFOLD_PAIRFUSE80_V3
        if (useFusedOutEnd) {
          triAttnEndOutProjTransposedBridge512K<2><<<blocks(padN, 128), 256, 0, STREAM>>>(
              oHTransposed, oHOutW, z, nullptr, nullptr, hI8, hSc, nullptr,
              r0, n, padN, T, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        } else
#endif
        if (updTransposed) {
          addTransposedLnBf16ToI8Paged512K<<<blocks(padN * 32u, 128), 128, 0, STREAM>>>(
              z, updTransposed, hI8, hSc, r0, n, padN, T, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        } else {
          launchLnBf16ToI8_512(zp, hI8, hSc, n, padN, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        }
        const size_t spage = std::max<size_t>(1024, std::min<size_t>(n, ((size_t)128 << 20) / (size_t)Hd));
        half* gvH = tmp<half>(std::min(n, spage) * (size_t)(2 * Hd));
        half* sH = tmp<half>(std::min(n, spage) * (size_t)Hd);
        const Wp wO = ff("output_projection/weight");
        for (size_t s0 = 0; s0 < n;) {
          const size_t rem = n - s0;
          size_t sn = std::min(spage, rem);
          if (rem > spage && rem - spage < 128u) sn = rem / 2;
          if (!gemmPreQuantI8<half>(hI8 + s0 * (size_t)C, hSc + s0, wGV, gvH, sn, C, 2 * Hd)) {
            lfFailJob("ofold: gemmPreQuantI8 failed in dense pairTransitionFused80");
          }
          lin80::swigluHalfSplit(gvH, sH, sn, Hd);
          lin(sH, wO, o + s0 * (size_t)C, sn, Hd, C, nullptr, 0.f);
          s0 += sn;
        }
        fr(gvH); fr(sH); fr(hI8); fr(hSc);
      } else
#endif
      {
#if LF_OFOLD_PAIRFUSE80_V3
        if (useFusedOutEnd) {
          triAttnEndOutProjTransposedBridge512K<1><<<blocks(n, 128), 256, 0, STREAM>>>(
              oHTransposed, oHOutW, z, nullptr, hDenseH, nullptr, nullptr, nullptr,
              r0, n, n, T, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        } else
#endif
#if LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8
        if (updTransposed) {
          addTransposedLnBf16ToHalfPaged512K<<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
              z, updTransposed, hDenseH, r0, n, T, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        } else
#endif
        {
          launchLnBf16ToHalf512(zp, hDenseH, n, p("input_norm/weight"), p.opt("input_norm/bias"));
        }
        if (halfW) {
#if LF_OFOLD_LIN80
          swigluDenseH(ff, hDenseH, o, n, C, 0.f);
#else
          const size_t spage = std::max<size_t>(1024, std::min<size_t>(n, ((size_t)128 << 20) / (size_t)Hd));
          float* sg = tmpf(std::min(n, spage) * (size_t)Hd);
          float* sv = tmpf(std::min(n, spage) * (size_t)Hd);
          half* sh = tmp<half>(std::min(n, spage) * (size_t)Hd);
          for (size_t s0 = 0; s0 < n; s0 += spage) {
            const size_t sn = std::min(spage, n - s0);
            lin(hDenseH + s0 * (size_t)C, ff("gate_projection/weight"), sg, sn, C, Hd);
            lin(hDenseH + s0 * (size_t)C, ff("value_projection/weight"), sv, sn, C, Hd);
            siluMulToHalfVec4K<<<blocks((sn * (size_t)Hd) >> 2, 256), 256, 0, STREAM>>>(sh, sg, sv, (sn * (size_t)Hd) >> 2);
            lin(sh, ff("output_projection/weight"), o + s0 * (size_t)C, sn, Hd, C, nullptr, 0.f);
          }
          fr(sg); fr(sv); fr(sh);
#endif
        } else {
          float* hf = tmpf(n * (size_t)C);
          ln(zp, hf, n, C, p("input_norm/weight"), p.opt("input_norm/bias"));
          swigluDense(ff, hf, o, n, C, 0.f);
          fr(hf);
        }
      }
    } else {
#if LF_OFOLD_HALF_MOE_BRIDGE
      if (useHalfMoe) {
#if LF_OFOLD_PAIRFUSE80_V3
        if (useFusedOutEnd) {
          triAttnEndOutProjTransposedBridge512K<3><<<blocks(n, 128), 256, 0, STREAM>>>(
              oHTransposed, oHOutW, z, nullptr, hDenseH, nullptr, nullptr, valid,
              r0, n, n, T, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        } else
#endif
#if LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8
        if (updTransposed) {
          addTransposedMaskLnBf16ToHalfPaged512K<<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
              z, updTransposed, hDenseH, valid, r0, n, T, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        } else
#endif
        {
          maskLnBf16ToHalf512K<<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
              zp, hDenseH, valid + r0, n, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        }
        moeSwigluHalf(p.sub("feed_forward"), hDenseH, o, n, C, groups + r0, valid + r0);
      } else
#endif
      {
#if LF_OFOLD_PAIRFUSE80_V3
        if (useFusedOutEnd) {
          triAttnEndOutProjTransposedBridge512K<0><<<blocks(n, 128), 256, 0, STREAM>>>(
              oHTransposed, oHOutW, z, h, nullptr, nullptr, nullptr, valid,
              r0, n, n, T, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        } else
#endif
#if LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8
        if (updTransposed) {
          addTransposedMaskLnBf16Paged512K<<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
              z, updTransposed, h, valid, r0, n, T, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        } else
#endif
        if (!preH) {
          maskLnBf16ToFloat512K<<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
              zp, h, valid + r0, n, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
        }
        moeSwiglu(p.sub("feed_forward"), h, o, n, C, groups + r0, valid + r0);
      }
    }

#if LF_OFOLD_PAIRFUSE80_I8
    if (nextXI8) {
      const size_t padN = (r0 + n == P && padP > P) ? (n + (padP - P)) : n;
      if (paBiasL && fusePaBias) {
#if LF_OFOLD_PAIRFUSE80_V3
        if (useTcPaBias && ((((uintptr_t)zp | (uintptr_t)o) & 15u) == 0)) {
          addBf16FloatDualLnTc512K<true, true><<<blocks(padN, 16), 128, 0, STREAM>>>(
              zp, o, n, padN, paLnW, paLnB, nullptr,
              nextXI8 + r0 * (size_t)C, nextXSc + r0, nextLnW, nextLnB, 1e-5f,
              paBiasW.h, paBiasOut + r0 * (size_t)paH, paH);
        } else
#endif
        {
          addBf16FloatDualLnToI8_512K<true, true, true><<<blocks(padN * 32u, 128), 128, 0, STREAM>>>(
              zp, o, n, padN, nullptr, paLnW, paLnB,
              nextXI8 + r0 * (size_t)C, nextXSc + r0, nextLnW, nextLnB, 1e-5f,
              paBiasW.h, paBiasOut + r0 * (size_t)paH, paH);
        }
      } else if (paBiasL) {
        addBf16FloatDualLnToI8_512K<true, true, false><<<blocks(padN * 32u, 128), 128, 0, STREAM>>>(
            zp, o, n, padN, znPage, paLnW, paLnB,
            nextXI8 + r0 * (size_t)C, nextXSc + r0, nextLnW, nextLnB, 1e-5f,
            nullptr, nullptr, 0);
        lin(znPage, paBiasW, paBiasOut + r0 * (size_t)paH, n, C, paH);
      } else {
        addBf16FloatDualLnToI8_512K<false, true, false><<<blocks(padN * 32u, 128), 128, 0, STREAM>>>(
            zp, o, n, padN, nullptr, nullptr, nullptr,
            nextXI8 + r0 * (size_t)C, nextXSc + r0, nextLnW, nextLnB, 1e-5f,
            nullptr, nullptr, 0);
      }
      r0 += n;
      continue;
    }
#else
    (void)nextXI8; (void)nextXSc; (void)padP;
#endif

#if LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8
    if (paBiasL && nextXOut) {
      if (fusePaBias) {
#if LF_OFOLD_PAIRFUSE80_V3
        if (useTcPaBias && ((((uintptr_t)zp | (uintptr_t)o | (uintptr_t)nextXOut) & 15u) == 0)) {
          addBf16FloatDualLnTc512K<false, true><<<blocks(n, 16), 128, 0, STREAM>>>(
              zp, o, n, n, paLnW, paLnB, nextXOut + r0 * (size_t)C, nullptr, nullptr, nextLnW, nextLnB, 1e-5f,
              paBiasW.h, paBiasOut + r0 * (size_t)paH, paH);
        } else
#endif
        {
          addBf16FloatDualLnToHalf512V2K<true, true, true><<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
              zp, o, n, nullptr, paLnW, paLnB, nextXOut + r0 * (size_t)C, nextLnW, nextLnB, 1e-5f,
              paBiasW.h, paBiasOut + r0 * (size_t)paH, paH);
        }
      } else {
        addBf16FloatDualLnToHalf512V2K<true, true, false><<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
            zp, o, n, znPage, paLnW, paLnB, nextXOut + r0 * (size_t)C, nextLnW, nextLnB, 1e-5f,
            nullptr, nullptr, 0);
        lin(znPage, paBiasW, paBiasOut + r0 * (size_t)paH, n, C, paH);
      }
    } else if (paBiasL) {
      if (fusePaBias) {
#if LF_OFOLD_PAIRFUSE80_V3
        if (useTcPaBias && ((((uintptr_t)zp | (uintptr_t)o) & 15u) == 0)) {
          addBf16FloatDualLnTc512K<false, false><<<blocks(n, 16), 128, 0, STREAM>>>(
              zp, o, n, n, paLnW, paLnB, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-5f,
              paBiasW.h, paBiasOut + r0 * (size_t)paH, paH);
        } else
#endif
        {
          addBf16FloatDualLnToHalf512V2K<true, false, true><<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
              zp, o, n, nullptr, paLnW, paLnB, nullptr, nullptr, nullptr, 1e-5f,
              paBiasW.h, paBiasOut + r0 * (size_t)paH, paH);
        }
      } else {
        addBf16FloatDualLnToHalf512V2K<true, false, false><<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
            zp, o, n, znPage, paLnW, paLnB, nullptr, nullptr, nullptr, 1e-5f,
            nullptr, nullptr, 0);
        lin(znPage, paBiasW, paBiasOut + r0 * (size_t)paH, n, C, paH);
      }
    } else if (nextXOut) {
      addBf16FloatDualLnToHalf512V2K<false, true, false><<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
          zp, o, n, nullptr, nullptr, nullptr, nextXOut + r0 * (size_t)C, nextLnW, nextLnB, 1e-5f,
          nullptr, nullptr, 0);
    } else {
      add(zp, o, n * (size_t)C);
    }
#else
    if (paBiasL && nextXOut) {
      addBf16FloatDualLnToHalf512K<true><<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
          zp, o, n, znPage, paLnW, paLnB, nextXOut + r0 * (size_t)C, nextLnW, nextLnB, 1e-5f);
      lin(znPage, paBiasW, paBiasOut + r0 * (size_t)paH, n, C, paH);
    } else if (paBiasL) {
      addBf16FloatDualLnToHalf512K<false><<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
          zp, o, n, znPage, paLnW, paLnB, nullptr, nullptr, nullptr, 1e-5f);
      lin(znPage, paBiasW, paBiasOut + r0 * (size_t)paH, n, C, paH);
    } else if (nextXOut) {
      addBf16FloatDualLnToHalf512K<false><<<blocks(n * 32u, 128), 128, 0, STREAM>>>(
          zp, o, n, nextXOut + r0 * (size_t)C, nextLnW, nextLnB, nullptr, nullptr, nullptr, 1e-5f);
    } else {
      add(zp, o, n * (size_t)C);
    }
#endif
    r0 += n;
  }

  (void)useTcPaBias; (void)useFusedOutEnd;
  if (!preH) fr(h);
  fr(hDenseH);
  fr(o);
}

// ---------------------------------------------------------------- Fused PairUpdate Core
// Runs triMultOut -> triMultIn -> triAttnStart -> triAttnEnd -> transition on BF16 z [T, T, 512].
// xInOut: optional precomputed LN(z) for triMultOut (freed inside).
// Optional pair_attention bias fusion + optional next block's triMultOut LN output (nextXOut).
inline bool canPairUpdateFused80(const L& p, int C) {
  return !EXACT && C == 512 &&
         canTriMultFused80(p.sub("triangle_multiplication_outgoing")) &&
         canTriMultFused80(p.sub("triangle_multiplication_incoming")) &&
         canTriAttnFused80(p.sub("triangle_attention_starting_node")) &&
         canTriAttnFused80(p.sub("triangle_attention_ending_node"));
}

inline bool canUsePairI8(const L& p, int T) {
#if LF_OFOLD_PAIRFUSE80_I8 && PF80_HAS_LIN_I8 && LF_OFOLD_FLASH80_V2
  const size_t P = (size_t)T * (size_t)T;
  if (EXACT || P < 128u || !ofoldFlash80::readyV2()) return false;
  const L tmo = p.sub("triangle_multiplication_outgoing");
  const L tmi = p.sub("triangle_multiplication_incoming");
  const L sa = p.sub("triangle_attention_starting_node");
  const L ea = p.sub("triangle_attention_ending_node");
  const int HmO = tmo.dim("left_projection/weight", 0);
  const int HmI = tmi.dim("left_projection/weight", 0);
  const int H = sa.dim("bias_projection/weight", 0);
  const L saAp = sa.sub("attention/projection");
  const L eaAp = ea.sub("attention/projection");
  const int innerSa = saAp.dim("query_projection/weight", 0);
  const int innerEa = eaAp.dim("query_projection/weight", 0);
  if (H != 4 || 4 * HmO < 256 || 4 * HmI < 256 || 4 * innerSa < 256 || 4 * innerEa < 256) return false;
  if ((HmO & 15) != 0 || (HmI & 15) != 0) return false;
  if (!sa("bias_projection/weight").h || !ea("bias_projection/weight").h) return false;
  if (!ofoldFlash80::canLaunch16(1, T, T, H, innerSa / H, innerSa, innerSa, innerSa, innerSa, innerSa)) return false;
  if (!ofoldFlash80::canLaunch16(1, T, T, H, innerEa / H, innerEa, innerEa, innerEa, innerEa, innerEa)) return false;
  const int rowsAt = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)64 << 20) / ((size_t)T * 512u)));
  const int lastNb = T - ((T - 1) / rowsAt) * rowsAt;
  if ((size_t)lastNb * (size_t)T < 128u) return false;
  if (!lin80::getConcat4Half(tmo("left_projection/weight").h, HmO, tmo("left_gate_projection/weight").h, HmO,
                             tmo("right_projection/weight").h, HmO, tmo("right_gate_projection/weight").h, HmO, 512)) return false;
  if (!lin80::getConcat4Half(tmi("left_projection/weight").h, HmI, tmi("left_gate_projection/weight").h, HmI,
                             tmi("right_projection/weight").h, HmI, tmi("right_gate_projection/weight").h, HmI, 512)) return false;
  if (!lin80::getConcat4Half(saAp("query_projection/weight").h, innerSa, saAp("key_projection/weight").h, innerSa,
                             saAp("value_projection/weight").h, innerSa, saAp("gate_projection/weight").h, innerSa, 512)) return false;
  if (!lin80::getConcat4Half(eaAp("query_projection/weight").h, innerEa, eaAp("key_projection/weight").h, innerEa,
                             eaAp("value_projection/weight").h, innerEa, eaAp("gate_projection/weight").h, innerEa, 512)) return false;
  return true;
#else
  (void)p; (void)T;
  return false;
#endif
}

#if LF_OFOLD_PAIRFUSE80_I8 && PF80_HAS_LIN_I8 && LF_OFOLD_FLASH80_V2
// Full pre-quantized INT8 PairUpdate core: keeps (xI8, xSc) end-to-end across triMultOut -> triMultIn ->
// triAttnStart -> triAttnEnd -> next block, eliminating 6 full [T*T, 512] quantRowI8K passes + both H=4
// bias_projection GEMMs + single-pass paged N=1000 bridge + fused pair_attention bias!
inline void pairUpdateCore80I8(const L& p, __nv_bfloat16* z, int T, const float* mask2, const float* mask2T,
                               const int* groups, const float* valid,
                               int8_t* xPreI8, float* xPreSc,
                               const L* paBiasL, float*& paBiasOut, int paH,
                               bool wantNextX, int8_t*& nextXI8, float*& nextXSc,
                               const float* nextLnW, const float* nextLnB) {
  constexpr int C = 512;
  const size_t P = (size_t)T * (size_t)T;
  const size_t padP = (P + 15u) & ~size_t(15u);
  const int Tpad = (T + 7) & ~7;
  const L tmo = p.sub("triangle_multiplication_outgoing");
  const L tmi = p.sub("triangle_multiplication_incoming");
  const L sa = p.sub("triangle_attention_starting_node");
  const L ea = p.sub("triangle_attention_ending_node");
  const L tr = p.sub("transition");
  constexpr int H = 4;

  int8_t* xI8 = xPreI8 ? xPreI8 : tmp<int8_t>(padP * (size_t)C);
  float* xSc = xPreSc ? xPreSc : tmpf(padP);
  if (!xPreI8) launchLnBf16ToI8_512(z, xI8, xSc, P, padP, tmo("input_norm/weight"), tmo("input_norm/bias"));

  // 1. triMultOut: consumes (xI8, xSc), overwrites in-place with triMultIn's LN -> INT8
  triMultFused80I8(tmo, z, xI8, xSc, T, padP, mask2, true, tmi("input_norm/weight"), tmi("input_norm/bias"));

  // 2. triMultIn: consumes (xI8, xSc), overwrites in-place with triAttnStart's LN -> INT8 AND fuses saBiasTH!
  half* saBiasTH = tmp<half>((size_t)H * (size_t)T * (size_t)Tpad);
  triMultFused80I8(tmi, z, xI8, xSc, T, padP, mask2, false, sa("pair_norm/weight"), sa("pair_norm/bias"),
                   sa("bias_projection/weight").h, saBiasTH, nullptr, Tpad);

  // 3. triAttnStart: consumes (xI8, xSc) + fused saBiasTH; writes transposed (xEndI8, xEndSc) AND fuses eaBiasTH!
  const int rowsAt = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)64 << 20) / ((size_t)T * (size_t)C)));
  int8_t* xEndI8 = tmp<int8_t>(padP * (size_t)C);
  float* xEndSc = tmpf(padP);
  half* eaBiasTH = tmp<half>((size_t)H * (size_t)T * (size_t)Tpad);
  {
    const L saAp = sa.sub("attention/projection");
    const float* eaLnW = ea("pair_norm/weight");
    const float* eaLnB = ea("pair_norm/bias");
    const half* eaBiasW = ea("bias_projection/weight").h;
#if LF_OFOLD_PAIRFUSE80_V3
    const int innerSa = saAp.dim("query_projection/weight", 0);
    const half* saOutW = saAp("output_projection/weight").h;
    const size_t kV3MinP_3 = (LF_OFOLD_PAIRFUSE80_V3_ALLN && ofo::useW6OnDevice(LF_OFOLD_PAIRFUSE80_V3_ALLN)) ? 16384u : 98304u;
    if (innerSa == 128 && P >= kV3MinP_3 && ready80() && saOutW != nullptr &&
        (((uintptr_t)saOutW | (uintptr_t)z) & 15u) == 0) {
      const int rowsAtMax = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)84 << 20) / ((size_t)T * (size_t)C)));
      const int nSlices = (T + rowsAtMax - 1) / rowsAtMax;
      const int rowsAtV3 = (T + nSlices - 1) / nSlices;
      half* oH = tmp<half>((size_t)rowsAtV3 * (size_t)T * 128u);
      for (int b0 = 0; b0 < T; b0 += rowsAtV3) {
        const int nb = std::min(rowsAtV3, T - b0);
        ofoldFlash80::AttnP16 ap16{};
        ap16.biasH = saBiasTH; ap16.bP = 1; ap16.bB = 0; ap16.bH = (long long)T * Tpad; ap16.bQ = Tpad;
        ap16.mask = mask2 ? mask2 + (size_t)b0 * (size_t)T : nullptr;
        ap16.mP = nb; ap16.mB = T;
        if (!mhaHalf80AttnOnlyPreQuantI8(saAp, xI8 + (size_t)b0 * (size_t)T * (size_t)C, xSc + (size_t)b0 * (size_t)T,
                                         nb, T, T, C, H, ap16, oH)) {
          lfFailJob("ofold: mhaHalf80AttnOnlyPreQuantI8 failed in pairUpdateCore80I8 triAttnStart");
        }
        triAttnStartOutProjAddTransposeLn512K<true, true><<<blocks((size_t)nb * (size_t)T, 128), 256, 0, STREAM>>>(
            oH, saOutW, z, nullptr, xEndI8, xEndSc, b0, nb, T, padP,
            eaLnW, eaLnB, 1e-5f, eaBiasW, eaBiasTH, nullptr, Tpad);
      }
      fr(oH);
    } else
#endif
    {
      half* updH = tmp<half>((size_t)rowsAt * (size_t)T * (size_t)C);
      for (int b0 = 0; b0 < T; b0 += rowsAt) {
        const int nb = std::min(rowsAt, T - b0);
        ofoldFlash80::AttnP16 ap16{};
        ap16.biasH = saBiasTH; ap16.bP = 1; ap16.bB = 0; ap16.bH = (long long)T * Tpad; ap16.bQ = Tpad;
        ap16.mask = mask2 ? mask2 + (size_t)b0 * (size_t)T : nullptr;
        ap16.mP = nb; ap16.mB = T;
        if (!mhaHalf80ToHalfPreQuantI8(saAp, xI8 + (size_t)b0 * (size_t)T * (size_t)C, xSc + (size_t)b0 * (size_t)T,
                                       nb, T, T, C, H, ap16, updH)) {
          lfFailJob("ofold: mhaHalf80ToHalfPreQuantI8 failed in pairUpdateCore80I8 triAttnStart");
        }
        addBf16HalfTransposeLnToI8_512K<true><<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
            z, updH, xEndI8, xEndSc, b0, nb, T, padP, eaLnW, eaLnB, 1e-5f, eaBiasW, eaBiasTH, nullptr, Tpad);
      }
      fr(updH);
    }
  }
  fr(saBiasTH);
  fr(xI8);
  fr(xSc);

  // 4. triAttnEnd:
  //   - V3=1 (innerEa == 128): writes compact oHAll [T, T, 128] (256 MB vs 1 GB -> -768 MB VRAM!),
  //     then pairTransitionFused80 fuses K=128->512 output_projection + transposed residual add + transition LN!
  //   - Fallback: writes updAll [T, T, 512] half.
  const L eaAp = ea.sub("attention/projection");
#if LF_OFOLD_PAIRFUSE80_V3
  const int innerEa = eaAp.dim("query_projection/weight", 0);
  const half* eaOutW = eaAp("output_projection/weight").h;
  const size_t kV3MinP_4 = (LF_OFOLD_PAIRFUSE80_V3_ALLN && ofo::useW6OnDevice(LF_OFOLD_PAIRFUSE80_V3_ALLN)) ? 16384u : 98304u;
  const bool fuseEaOut = (innerEa == 128 && P >= kV3MinP_4 && ready80() && eaOutW != nullptr &&
                          (((uintptr_t)eaOutW | (uintptr_t)z) & 15u) == 0);
#else
  const half* eaOutW = nullptr;
  const bool fuseEaOut = false;
#endif
  half* oHAll = fuseEaOut ? tmp<half>(P * 128u) : nullptr;
  half* updAll = fuseEaOut ? nullptr : tmp<half>(P * (size_t)C);
  {
    for (int b0 = 0; b0 < T; b0 += rowsAt) {
      const int nb = std::min(rowsAt, T - b0);
      ofoldFlash80::AttnP16 ap16{};
      ap16.biasH = eaBiasTH; ap16.bP = 1; ap16.bB = 0; ap16.bH = (long long)T * Tpad; ap16.bQ = Tpad;
      ap16.mask = mask2T ? mask2T + (size_t)b0 * (size_t)T : nullptr;
      ap16.mP = nb; ap16.mB = T;
#if LF_OFOLD_PAIRFUSE80_V3
      if (fuseEaOut) {
        half* oHSlice = oHAll + (size_t)b0 * (size_t)T * 128u;
        if (!mhaHalf80AttnOnlyPreQuantI8(eaAp, xEndI8 + (size_t)b0 * (size_t)T * (size_t)C, xEndSc + (size_t)b0 * (size_t)T,
                                         nb, T, T, C, H, ap16, oHSlice)) {
          lfFailJob("ofold: mhaHalf80AttnOnlyPreQuantI8 failed in pairUpdateCore80I8 triAttnEnd");
        }
        continue;
      }
#endif
      half* updSlice = updAll + (size_t)b0 * (size_t)T * (size_t)C;
      if (!mhaHalf80ToHalfPreQuantI8(eaAp, xEndI8 + (size_t)b0 * (size_t)T * (size_t)C, xEndSc + (size_t)b0 * (size_t)T,
                                     nb, T, T, C, H, ap16, updSlice)) {
        lfFailJob("ofold: mhaHalf80ToHalfPreQuantI8 failed in pairUpdateCore80I8 triAttnEnd");
      }
    }
  }
  fr(eaBiasTH);
  fr(xEndI8);
  fr(xEndSc);

  if (paBiasL) paBiasOut = tmpf(P * (size_t)paH);
  if (wantNextX) {
    nextXI8 = tmp<int8_t>(padP * (size_t)C);
    nextXSc = tmpf(padP);
  }

  // 5. Single-pass paged pair transition (fuses triAttnEnd out_proj + addTransposed + maskLn + TC paBias + next block LN->I8!)
  pairTransitionFused80(tr, z, P, groups, valid, nullptr, paBiasL, paBiasOut, paH,
                        nullptr, nextLnW, nextLnB, updAll, T, nextXI8, nextXSc, padP, oHAll, eaOutW);
  fr(updAll);
  fr(oHAll);
}
#endif

inline void pairUpdateCore80(const L& p, __nv_bfloat16* z, int T, const float* mask2, const float* mask2T,
                             const int* groups, const float* valid, half* xPre,
                             const L* paBiasL, float*& paBiasOut, int paH,
                             bool wantNextX, half*& nextXOut, const float* nextLnW, const float* nextLnB) {
  constexpr int C = 512;
  const size_t P = (size_t)T * (size_t)T;
  const L tmo = p.sub("triangle_multiplication_outgoing");
  const L tmi = p.sub("triangle_multiplication_incoming");
  const L sa = p.sub("triangle_attention_starting_node");
  const L ea = p.sub("triangle_attention_ending_node");
  const L tr = p.sub("transition");
  const int H = sa.dim("bias_projection/weight", 0);

  half* x = xPre ? xPre : tmp<half>(P * (size_t)C);
  if (!xPre) launchLnBf16ToHalf512(z, x, P, tmo("input_norm/weight"), tmo("input_norm/bias"));

  // 1. triMultOut: consumes x, overwrites x in-place with triMultIn's LN(z_new)
  triMultFused80(tmo, z, x, T, mask2, true, tmi("input_norm/weight"), tmi("input_norm/bias"));

  // Determine whether Flash80 V2 + fused H=4 bias projection is active for triAttnStart / triAttnEnd.
  const L saAp = sa.sub("attention/projection");
  const L eaAp = ea.sub("attention/projection");
  bool saUseV2 = false, eaUseV2 = false;
  const int Tpad = (T + 7) & ~7;
#if LF_OFOLD_FLASH80_V2
  {
    const int innerSa = saAp.dim("query_projection/weight", 0);
    const int innerEa = eaAp.dim("query_projection/weight", 0);
    saUseV2 = ofoldFlash80::canLaunch16(1, T, T, H, innerSa / H, innerSa, innerSa, innerSa, innerSa, innerSa);
    eaUseV2 = ofoldFlash80::canLaunch16(1, T, T, H, innerEa / H, innerEa, innerEa, innerEa, innerEa, innerEa);
  }
#endif
#if LF_OFOLD_PAIRFUSE80_V2
  const bool fuseSaBias = (H == 4 && sa("bias_projection/weight").h != nullptr &&
                           (((uintptr_t)sa("bias_projection/weight").h) & 15u) == 0);
  const bool fuseEaBias = (H == 4 && ea("bias_projection/weight").h != nullptr &&
                           (((uintptr_t)ea("bias_projection/weight").h) & 15u) == 0);
#else
  const bool fuseSaBias = false;
  const bool fuseEaBias = false;
#endif

  // 2. triMultIn: consumes x, overwrites x in-place with triAttnStart's LN(z_new) (+ optional fused saBias!)
  half* saBiasTH = (fuseSaBias && saUseV2) ? tmp<half>((size_t)H * (size_t)T * (size_t)Tpad) : nullptr;
  float* saBiasF = (fuseSaBias && !saUseV2) ? tmpf(P * (size_t)H) : nullptr;
  triMultFused80(tmi, z, x, T, mask2, false, sa("pair_norm/weight"), sa("pair_norm/bias"),
                 fuseSaBias ? sa("bias_projection/weight").h : nullptr, saBiasTH, saBiasF, Tpad);

  // 3. triAttnStart: consumes x, fuses residual-add + transpose + triAttnEnd's LN(z_new) -> xEnd[j, i, :] (+ optional fused eaBias!)
  const int rowsAt = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)64 << 20) / ((size_t)T * (size_t)C)));
  half* xEnd = tmp<half>(P * (size_t)C);
  half* eaBiasTH = (fuseEaBias && eaUseV2) ? tmp<half>((size_t)H * (size_t)T * (size_t)Tpad) : nullptr;
  float* eaBiasF = (fuseEaBias && !eaUseV2) ? tmpf(P * (size_t)H) : nullptr;
  {
    const float* eaLnW = ea("pair_norm/weight");
    const float* eaLnB = ea("pair_norm/bias");
    const half* eaBiasW = fuseEaBias ? ea("bias_projection/weight").h : nullptr;
    bool ranV2 = false;
#if LF_OFOLD_FLASH80_V2
    if (saUseV2) {
      half* biasTH = saBiasTH;
      if (!biasTH) {
        half* biasRaw = tmp<half>(P * (size_t)H);
        gemmHalfOut80(x, sa("bias_projection/weight"), biasRaw, P, C, H);
        biasTH = tmp<half>((size_t)H * (size_t)T * (size_t)Tpad);
        ofoldFlash80::biasTransposeScale(biasTH, biasRaw, 1, T, T, H, Tpad);
        fr(biasRaw);
      }
#if LF_OFOLD_PAIRFUSE80_V3
      const int innerSa = saAp.dim("query_projection/weight", 0);
      const half* saOutW = saAp("output_projection/weight").h;
      const size_t kV3MinP_5 = (LF_OFOLD_PAIRFUSE80_V3_ALLN && ofo::useW6OnDevice(LF_OFOLD_PAIRFUSE80_V3_ALLN)) ? 16384u : 98304u;
      if (innerSa == 128 && P >= kV3MinP_5 && ready80() && saOutW != nullptr &&
          (((uintptr_t)saOutW | (uintptr_t)z | (uintptr_t)xEnd) & 15u) == 0) {
        const int rowsAtMax = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)84 << 20) / ((size_t)T * (size_t)C)));
        const int nSlices = (T + rowsAtMax - 1) / rowsAtMax;
        const int rowsAtV3 = (T + nSlices - 1) / nSlices;
        half* oH = tmp<half>((size_t)rowsAtV3 * (size_t)T * 128u);
        for (int b0 = 0; b0 < T; b0 += rowsAtV3) {
          const int nb = std::min(rowsAtV3, T - b0);
          ofoldFlash80::AttnP16 ap16{};
          ap16.biasH = biasTH; ap16.bP = 1; ap16.bB = 0; ap16.bH = (long long)T * Tpad; ap16.bQ = Tpad;
          ap16.mask = mask2 ? mask2 + (size_t)b0 * (size_t)T : nullptr;
          ap16.mP = nb; ap16.mB = T;
          const half* xb = x + (size_t)b0 * (size_t)T * (size_t)C;
          if (!mhaHalf80AttnOnly(saAp, xb, nb, T, T, C, H, ap16, oH)) {
            lfFailJob("ofold: mhaHalf80AttnOnly launch failed in pairUpdateCore80 triAttnStart");
          }
          if (fuseEaBias) {
            triAttnStartOutProjAddTransposeLn512K<false, true><<<blocks((size_t)nb * (size_t)T, 128), 256, 0, STREAM>>>(
                oH, saOutW, z, xEnd, nullptr, nullptr, b0, nb, T, P,
                eaLnW, eaLnB, 1e-5f, eaBiasW, eaBiasTH, eaBiasF, Tpad);
          } else {
            triAttnStartOutProjAddTransposeLn512K<false, false><<<blocks((size_t)nb * (size_t)T, 128), 256, 0, STREAM>>>(
                oH, saOutW, z, xEnd, nullptr, nullptr, b0, nb, T, P,
                eaLnW, eaLnB, 1e-5f, nullptr, nullptr, nullptr, 0);
          }
        }
        fr(oH);
      } else
#endif
      {
        half* updH = tmp<half>((size_t)rowsAt * (size_t)T * (size_t)C);
        for (int b0 = 0; b0 < T; b0 += rowsAt) {
          const int nb = std::min(rowsAt, T - b0);
          ofoldFlash80::AttnP16 ap16{};
          ap16.biasH = biasTH; ap16.bP = 1; ap16.bB = 0; ap16.bH = (long long)T * Tpad; ap16.bQ = Tpad;
          ap16.mask = mask2 ? mask2 + (size_t)b0 * (size_t)T : nullptr;
          ap16.mP = nb; ap16.mB = T;
          const half* xb = x + (size_t)b0 * (size_t)T * (size_t)C;
          if (!mhaTriSelfHalf80(saAp, xb, nb, T, C, H, ap16, updH)) {
            lfFailJob("ofold: mhaTriSelfHalf80 launch failed in pairUpdateCore80 triAttnStart");
          }
#if LF_OFOLD_PAIRFUSE80_V2
          if (fuseEaBias) {
            addBf16HalfTransposeLnToHalf512V2K<true><<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
                z, updH, xEnd, b0, nb, T, eaLnW, eaLnB, 1e-5f, eaBiasW, eaBiasTH, eaBiasF, Tpad);
          } else {
            addBf16HalfTransposeLnToHalf512V2K<false><<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
                z, updH, xEnd, b0, nb, T, eaLnW, eaLnB, 1e-5f, nullptr, nullptr, nullptr, 0);
          }
#else
          (void)eaBiasW;
          addBf16HalfTransposeLnToHalf512K<<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
              z, updH, xEnd, b0, nb, T, eaLnW, eaLnB, 1e-5f);
#endif
        }
        fr(updH);
      }
      if (!saBiasTH) fr(biasTH);
      ranV2 = true;
    }
#endif
    if (!ranV2) {
      float* bias = saBiasF;
      if (!bias) {
        bias = tmpf(P * (size_t)H);
        lin(x, sa("bias_projection/weight"), bias, P, C, H);
      }
      half* updH = tmp<half>((size_t)rowsAt * (size_t)T * (size_t)C);
      for (int b0 = 0; b0 < T; b0 += rowsAt) {
        const int nb = std::min(rowsAt, T - b0);
        AttnP ap = noBias();
        ap.bias = bias; ap.bP = 1; ap.bB = 0; ap.bH = 1; ap.bQ = (long long)T * H; ap.bK = H;
        ap.mask = mask2 ? mask2 + (size_t)b0 * (size_t)T : nullptr;
        ap.mP = nb; ap.mB = T; ap.mQ = 0; ap.mK = 1;
        mhaTriAttnHalfOut80(saAp, x + (size_t)b0 * (size_t)T * (size_t)C,
                            nb, T, T, C, H, ap, updH);
#if LF_OFOLD_PAIRFUSE80_V2
        if (fuseEaBias) {
          addBf16HalfTransposeLnToHalf512V2K<true><<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
              z, updH, xEnd, b0, nb, T, eaLnW, eaLnB, 1e-5f, eaBiasW, eaBiasTH, eaBiasF, Tpad);
        } else {
          addBf16HalfTransposeLnToHalf512V2K<false><<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
              z, updH, xEnd, b0, nb, T, eaLnW, eaLnB, 1e-5f, nullptr, nullptr, nullptr, 0);
        }
#else
        (void)eaBiasW;
        addBf16HalfTransposeLnToHalf512K<<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
            z, updH, xEnd, b0, nb, T, eaLnW, eaLnB, 1e-5f);
#endif
      }
      fr(updH);
      if (!saBiasF) fr(bias);
    }
  }
  fr(saBiasTH);
  fr(saBiasF);
  fr(x);  // Free x BEFORE triAttnEnd so peak VRAM never exceeds Wave-1!

  // 4. triAttnEnd:
  //   - V2=1: writes updH IN-PLACE back into xEnd[b0..b0+nb] (disjoint in time: QKVg reads xb before output_proj writes upd),
  //           eliminating updH temp alloc AND eliminating addTransposedBf16HalfVec512K! Then pairTransitionFused80 runs
  //           single-pass addTransposedMaskLnBf16Paged512K (reading z ONCE even at T=1000!).
  //   - V2=0: Wave-2 behavior (fuseEndMaskLn for P <= moePage, 2-pass addTransposed + maskLn for P > moePage).
#if LF_OFOLD_PAIRFUSE80_V2
  half* oHAll = nullptr;
  const half* eaOutW = nullptr;
  {
    bool ranV2 = false;
#if LF_OFOLD_FLASH80_V2
    if (eaUseV2) {
      half* biasTH = eaBiasTH;
      if (!biasTH) {
        half* biasRaw = tmp<half>(P * (size_t)H);
        gemmHalfOut80(xEnd, ea("bias_projection/weight"), biasRaw, P, C, H);
        biasTH = tmp<half>((size_t)H * (size_t)T * (size_t)Tpad);
        ofoldFlash80::biasTransposeScale(biasTH, biasRaw, 1, T, T, H, Tpad);
        fr(biasRaw);
      }
#if LF_OFOLD_PAIRFUSE80_V3
      const int innerEa = eaAp.dim("query_projection/weight", 0);
      const half* eaOutWLoc = eaAp("output_projection/weight").h;
      const size_t kV3MinP_6 = (LF_OFOLD_PAIRFUSE80_V3_ALLN && ofo::useW6OnDevice(LF_OFOLD_PAIRFUSE80_V3_ALLN)) ? 16384u : 98304u;
      if (innerEa == 128 && P >= kV3MinP_6 && ready80() && eaOutWLoc != nullptr &&
          (((uintptr_t)eaOutWLoc | (uintptr_t)z) & 15u) == 0) {
        oHAll = tmp<half>(P * 128u);
        eaOutW = eaOutWLoc;
        for (int b0 = 0; b0 < T; b0 += rowsAt) {
          const int nb = std::min(rowsAt, T - b0);
          ofoldFlash80::AttnP16 ap16{};
          ap16.biasH = biasTH; ap16.bP = 1; ap16.bB = 0; ap16.bH = (long long)T * Tpad; ap16.bQ = Tpad;
          ap16.mask = mask2T ? mask2T + (size_t)b0 * (size_t)T : nullptr;
          ap16.mP = nb; ap16.mB = T;
          const half* xb = xEnd + (size_t)b0 * (size_t)T * (size_t)C;
          half* oHSlice = oHAll + (size_t)b0 * (size_t)T * 128u;
          if (!mhaHalf80AttnOnly(eaAp, xb, nb, T, T, C, H, ap16, oHSlice)) {
            lfFailJob("ofold: mhaHalf80AttnOnly launch failed in pairUpdateCore80 triAttnEnd");
          }
        }
      } else
#endif
      {
        for (int b0 = 0; b0 < T; b0 += rowsAt) {
          const int nb = std::min(rowsAt, T - b0);
          ofoldFlash80::AttnP16 ap16{};
          ap16.biasH = biasTH; ap16.bP = 1; ap16.bB = 0; ap16.bH = (long long)T * Tpad; ap16.bQ = Tpad;
          ap16.mask = mask2T ? mask2T + (size_t)b0 * (size_t)T : nullptr;
          ap16.mP = nb; ap16.mB = T;
          half* xb = xEnd + (size_t)b0 * (size_t)T * (size_t)C;
          if (!mhaTriSelfHalf80(eaAp, xb, nb, T, C, H, ap16, xb)) {
            lfFailJob("ofold: mhaTriSelfHalf80 launch failed in pairUpdateCore80 triAttnEnd");
          }
        }
      }
      if (!eaBiasTH) fr(biasTH);
      ranV2 = true;
    }
#endif
    if (!ranV2) {
      float* bias = eaBiasF;
      if (!bias) {
        bias = tmpf(P * (size_t)H);
        lin(xEnd, ea("bias_projection/weight"), bias, P, C, H);
      }
      for (int b0 = 0; b0 < T; b0 += rowsAt) {
        const int nb = std::min(rowsAt, T - b0);
        AttnP ap = noBias();
        ap.bias = bias; ap.bP = 1; ap.bB = 0; ap.bH = 1; ap.bQ = (long long)T * H; ap.bK = H;
        ap.mask = mask2T ? mask2T + (size_t)b0 * (size_t)T : nullptr;
        ap.mP = nb; ap.mB = T; ap.mQ = 0; ap.mK = 1;
        half* xb = xEnd + (size_t)b0 * (size_t)T * (size_t)C;
        mhaTriAttnHalfOut80(eaAp, xb, nb, T, T, C, H, ap, xb);
      }
      if (!eaBiasF) fr(bias);
    }
  }
  fr(eaBiasTH);
  fr(eaBiasF);
  if (oHAll) { fr(xEnd); xEnd = nullptr; }  // Free 1 GB xEnd BEFORE transition allocations (-768 MB peak VRAM!)

  if (paBiasL) paBiasOut = tmpf(P * (size_t)paH);
  if (wantNextX) nextXOut = tmp<half>(P * (size_t)C);

  // 5. Single-pass paged pair transition (fuses triAttnEnd out_proj + addTransposed + maskLn + TC paBias + next block LN!)
  pairTransitionFused80(tr, z, P, groups, valid, nullptr, paBiasL, paBiasOut, paH,
                        nextXOut, nextLnW, nextLnB, oHAll ? nullptr : xEnd, T,
                        nullptr, nullptr, 0, oHAll, eaOutW);
  fr(xEnd);
  fr(oHAll);
#else
  const size_t moePage = std::max<size_t>(65536, std::min<size_t>(P, ((size_t)128 << 20) / (size_t)C));
  const bool denseTr = !tr.has("feed_forward/router/weight");
  const bool fuseEndMaskLn = (!denseTr) && (P <= moePage);
  float* preH = fuseEndMaskLn ? tmpf(P * (size_t)C) : nullptr;
  {
    const float* trLnW = fuseEndMaskLn ? (const float*)tr("input_norm/weight") : nullptr;
    const float* trLnB = fuseEndMaskLn ? (const float*)tr.opt("input_norm/bias") : nullptr;
    bool ranV2 = false;
#if LF_OFOLD_FLASH80_V2
    if (eaUseV2) {
      half* biasRaw = tmp<half>(P * (size_t)H);
      gemmHalfOut80(xEnd, ea("bias_projection/weight"), biasRaw, P, C, H);
      half* biasTH = tmp<half>((size_t)H * (size_t)T * (size_t)Tpad);
      ofoldFlash80::biasTransposeScale(biasTH, biasRaw, 1, T, T, H, Tpad);
      fr(biasRaw);
      half* updH = tmp<half>((size_t)rowsAt * (size_t)T * (size_t)C);
      for (int b0 = 0; b0 < T; b0 += rowsAt) {
        const int nb = std::min(rowsAt, T - b0);
        ofoldFlash80::AttnP16 ap16{};
        ap16.biasH = biasTH; ap16.bP = 1; ap16.bB = 0; ap16.bH = (long long)T * Tpad; ap16.bQ = Tpad;
        ap16.mask = mask2T ? mask2T + (size_t)b0 * (size_t)T : nullptr;
        ap16.mP = nb; ap16.mB = T;
        const half* xb = xEnd + (size_t)b0 * (size_t)T * (size_t)C;
        if (!mhaTriSelfHalf80(eaAp, xb, nb, T, C, H, ap16, updH)) {
          lfFailJob("ofold: mhaTriSelfHalf80 launch failed in pairUpdateCore80 triAttnEnd");
        }
        if (fuseEndMaskLn) {
          addTransposedMaskLnBf16ToFloat512K<<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
              z, updH, preH, valid, b0, nb, T, trLnW, trLnB, 1e-5f);
        } else {
          addTransposedBf16HalfVec512K<<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
              z, updH, b0, nb, T);
        }
      }
      fr(updH); fr(biasTH);
      ranV2 = true;
    }
#endif
    if (!ranV2) {
      float* bias = tmpf(P * (size_t)H);
      lin(xEnd, ea("bias_projection/weight"), bias, P, C, H);
      half* updH = tmp<half>((size_t)rowsAt * (size_t)T * (size_t)C);
      for (int b0 = 0; b0 < T; b0 += rowsAt) {
        const int nb = std::min(rowsAt, T - b0);
        AttnP ap = noBias();
        ap.bias = bias; ap.bP = 1; ap.bB = 0; ap.bH = 1; ap.bQ = (long long)T * H; ap.bK = H;
        ap.mask = mask2T ? mask2T + (size_t)b0 * (size_t)T : nullptr;
        ap.mP = nb; ap.mB = T; ap.mQ = 0; ap.mK = 1;
        mhaTriAttnHalfOut80(eaAp, xEnd + (size_t)b0 * (size_t)T * (size_t)C,
                            nb, T, T, C, H, ap, updH);
        if (fuseEndMaskLn) {
          addTransposedMaskLnBf16ToFloat512K<<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
              z, updH, preH, valid, b0, nb, T, trLnW, trLnB, 1e-5f);
        } else {
          addTransposedBf16HalfVec512K<<<blocks((size_t)nb * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
              z, updH, b0, nb, T);
        }
      }
      fr(updH); fr(bias);
    }
  }
  fr(eaBiasTH);
  fr(eaBiasF);
  fr(xEnd);

  // Allocate paBiasOut and nextXOut ONLY AFTER xEnd is freed so peak VRAM stays <= Wave-1!
  if (paBiasL) paBiasOut = tmpf(P * (size_t)paH);
  if (wantNextX) nextXOut = tmp<half>(P * (size_t)C);

  // 5. Pair transition (routed MoE or dense SwiGLU) + fused pair_attention bias + next block's triMultOut LN!
  pairTransitionFused80(tr, z, P, groups, valid, preH, paBiasL, paBiasOut, paH, nextXOut, nextLnW, nextLnB);
  if (preH) fr(preH);
#endif
}

// ---------------------------------------------------------------- Public entry points (called from ofold_net2/3.cuh)
template <class PT>
inline bool tryPairUpdate(const L& p, PT* z, int T, int C, const float* mask2, const float* mask2T,
                          const int* groups, const float* valid) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    if (!T) return true;
    if (canPairUpdateFused80(p, C)) {
#if LF_OFOLD_PAIRFUSE80_I8 && PF80_HAS_LIN_I8 && LF_OFOLD_FLASH80_V2
      if (canUsePairI8(p, T)) {
        float* noBiasOut = nullptr;
        int8_t* noNextI8 = nullptr;
        float* noNextSc = nullptr;
        pairUpdateCore80I8(p, z, T, mask2, mask2T, groups, valid, nullptr, nullptr,
                           nullptr, noBiasOut, 0, false, noNextI8, noNextSc, nullptr, nullptr);
        return true;
      }
#endif
      float* noBiasOut = nullptr;
      half* noNextX = nullptr;
      pairUpdateCore80(p, z, T, mask2, mask2T, groups, valid, nullptr, nullptr, noBiasOut, 0,
                       false, noNextX, nullptr, nullptr);
      return true;
    }
  }
  return false;
}

template <class PT>
inline bool tryMoeTransitionPair(const L& p, PT* x, size_t rows, int C, const int* groups, const float* valid) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    if (!rows) return true;
    if (!EXACT && C == 512 && (((uintptr_t)x) & 7u) == 0) {
      pairTransitionFused80(p, x, rows, groups, valid, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr);
      return true;
    }
  }
  return false;
}

template <class PT>
inline bool tryPairformerStack(const std::string& prefix, float* s, PT* z, int T, const Ctx& c, const float* mask2T) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    if (!T) return true;
    const int nb = dimP(prefix + "blocks/pair_attention/hidden_norm/weight", 0);
    const int Cs = dimP(prefix + "blocks/pair_attention/hidden_norm/weight", 1);
    const int Cz = dimP(prefix + "blocks/pair_attention/pair_norm/weight", 1);
    if (EXACT || Cz != 512 || nb <= 0) return false;
    const L b0{prefix + "blocks/", 0};
    if (!canPairUpdateFused80(b0.sub("pair_update"), Cz)) return false;
    if (!b0.sub("pair_attention")("bias_projection/weight").h) return false;

    const size_t P = (size_t)T * (size_t)T;
#if LF_OFOLD_PAIRFUSE80_I8 && PF80_HAS_LIN_I8 && LF_OFOLD_FLASH80_V2
    bool stackI8 = true;
    for (int b = 0; b < nb && stackI8; ++b) {
      if (!canUsePairI8(L{prefix + "blocks/", b}.sub("pair_update"), T)) stackI8 = false;
    }
    if (stackI8) {
      const size_t padP = (P + 15u) & ~size_t(15u);
      int8_t* xCarryI8 = tmp<int8_t>(padP * (size_t)Cz);
      float* xCarrySc = tmpf(padP);
      const L tmo0 = b0.sub("pair_update/triangle_multiplication_outgoing");
      launchLnBf16ToI8_512(z, xCarryI8, xCarrySc, P, padP, tmo0("input_norm/weight"), tmo0("input_norm/bias"));

      for (int b = 0; b < nb; ++b) {
        const L lp{prefix + "blocks/", b};
        const L pa = lp.sub("pair_attention");
        const int H = pa.dim("bias_projection/weight", 0);
        float* bias = nullptr;
        int8_t* xNextI8 = nullptr;
        float* xNextSc = nullptr;
        const bool wantNext = (b + 1 < nb);
        const float* nextW = nullptr;
        const float* nextB = nullptr;
        if (wantNext) {
          const L nextTmo = L{prefix + "blocks/", b + 1}.sub("pair_update/triangle_multiplication_outgoing");
          nextW = nextTmo("input_norm/weight");
          nextB = nextTmo("input_norm/bias");
        }
        pairUpdateCore80I8(lp.sub("pair_update"), z, T, c.pairMask, mask2T, c.pairGroup, c.pairMask,
                           xCarryI8, xCarrySc, &pa, bias, H, wantNext, xNextI8, xNextSc, nextW, nextB);
        xCarryI8 = xNextI8;
        xCarrySc = xNextSc;

        float* h = tmpf((size_t)T * (size_t)Cs);
        float* upd = tmpf((size_t)T * (size_t)Cs);
        ln(s, h, T, Cs, pa("hidden_norm/weight"), pa("hidden_norm/bias"));
        AttnP ap = noBias();
        ap.bias = bias; ap.bH = 1; ap.bQ = (long long)T * H; ap.bK = H;
        ap.mask = c.pairMask; ap.mQ = T; ap.mK = 1;
        mha(pa.sub("attention/projection"), h, h, 1, T, T, Cs, Cs, H, ap, upd);
        add(s, upd, (size_t)T * (size_t)Cs);
        fr(h); fr(bias); fr(upd);

        moeTransition(lp.sub("single_transition"), s, T, Cs, c.tokGroup, c.tokMask);
      }
      return true;
    }
#endif
    half* xCarry = tmp<half>(P * (size_t)Cz);
    const L tmo0 = b0.sub("pair_update/triangle_multiplication_outgoing");
    launchLnBf16ToHalf512(z, xCarry, P, tmo0("input_norm/weight"), tmo0("input_norm/bias"));

    for (int b = 0; b < nb; ++b) {
      const L lp{prefix + "blocks/", b};
      const L pa = lp.sub("pair_attention");
      const int H = pa.dim("bias_projection/weight", 0);
      float* bias = nullptr;
      half* xNext = nullptr;
      const bool wantNext = (b + 1 < nb);
      const float* nextW = nullptr;
      const float* nextB = nullptr;
      if (wantNext) {
        const L nextTmo = L{prefix + "blocks/", b + 1}.sub("pair_update/triangle_multiplication_outgoing");
        nextW = nextTmo("input_norm/weight");
        nextB = nextTmo("input_norm/bias");
      }

      // pairUpdateCore80 consumes & frees xCarry, then allocates & fills bias and xNext (after xEnd is freed!).
      pairUpdateCore80(lp.sub("pair_update"), z, T, c.pairMask, mask2T, c.pairGroup, c.pairMask,
                       xCarry, &pa, bias, H, wantNext, xNext, nextW, nextB);
      xCarry = xNext;

      // pair_attention (bias is already computed — zero zn alloc, zero pair LN!)
      float* h = tmpf((size_t)T * (size_t)Cs);
      float* upd = tmpf((size_t)T * (size_t)Cs);
      ln(s, h, T, Cs, pa("hidden_norm/weight"), pa("hidden_norm/bias"));
      AttnP ap = noBias();
      ap.bias = bias; ap.bH = 1; ap.bQ = (long long)T * H; ap.bK = H;
      ap.mask = c.pairMask; ap.mQ = T; ap.mK = 1;
      mha(pa.sub("attention/projection"), h, h, 1, T, T, Cs, Cs, H, ap, upd);
      add(s, upd, (size_t)T * (size_t)Cs);
      fr(h); fr(bias); fr(upd);

      moeTransition(lp.sub("single_transition"), s, T, Cs, c.tokGroup, c.tokMask);
    }
    return true;
  }
  return false;
}

}  // namespace pairfuse80

#if LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8
namespace pairfuse80_diff {

__device__ __forceinline__ float warpSumD(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ uint32_t warpMaxD(uint32_t v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float4 loadF4Safe(const float* __restrict__ p, int c) {
  if ((((uintptr_t)p) & 15u) == 0) return __ldg(reinterpret_cast<const float4*>(p + c));
  return make_float4(__ldg(p + c + 0), __ldg(p + c + 1), __ldg(p + c + 2), __ldg(p + c + 3));
}
__device__ __forceinline__ float4 unpackH4(uint2 u) {
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint2 packH4(float a, float b, float c, float d) {
  const half2 h0 = __floats2half2_rn(a, b);
  const half2 h1 = __floats2half2_rn(c, d);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&h0);
  u.y = *reinterpret_cast<const uint32_t*>(&h1);
  return u;
}
__device__ __forceinline__ uint32_t q4s8FastD(float a, float b, float c, float d, float s) {
  auto rb = [](float v) -> uint32_t { return __float_as_uint(v + 12582912.f) & 255u; };
  return rb(a * s) | (rb(b * s) << 8) | (rb(c * s) << 16) | (rb(d * s) << 24);
}

inline int diffAdaBlockThreads(size_t rows) { return rows <= 512 ? 32 : (rows <= 2048 ? 64 : 128); }

#if !LF_OFOLD_LIN80
// Standalone folded-AdaLN + strided half gate/AdaLN helpers when ofold_lin80.cuh is not enabled.
__global__ void __launch_bounds__(256)
foldAdaWeightHalfK(const half* __restrict__ wBase, const float* __restrict__ lnBase, half* __restrict__ dst,
                   int nb, int outPerBlk, int in, int* __restrict__ badFlag) {
  const size_t total = (size_t)nb * (size_t)outPerBlk * (size_t)in;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const int k = (int)(t % (size_t)in);
  const size_t row = t / (size_t)in;
  const int b = (int)(row / (size_t)outPerBlk);
  const float v = __half2float(wBase[t]) * lnBase[(size_t)b * (size_t)in + (size_t)k];
  const uint32_t u = __float_as_uint(v) & 0x7fffffffu;
  if (u >= 0x7f800000u || fabsf(v) > 32768.f) atomicOr(badFlag, 1);
  dst[t] = __float2half_rn(v);
}

struct FoldAdaCache {
  using FoldKey = std::tuple<const half*, const float*, int, int, int>;
  std::map<FoldKey, const half*> cache;
  std::vector<void*> held;
  bool hooked = false;
  void clear() {
    if (!held.empty()) {
      if (!capturingNow()) cudaDeviceSynchronize();
      for (void* p : held) cudaFreeAsync(p, STREAM);
      if (!capturingNow()) cudaStreamSynchronize(STREAM);
      held.clear();
    }
    cache.clear();
  }
  // Roll back an unpublished entry. Cached pointers stay valid for captured graphs.
  void discardHeld(void* p) {
    auto it = std::find(held.begin(), held.end(), p);
    if (it == held.end()) return;
    CK(cudaFreeAsync(p, STREAM));
    held.erase(it);
  }
  void* allocHeld(size_t bytes) {
    if (!hooked) {
      hooked = true;
      FORGET_HOOKS.push_back([] { foldAdaCache().clear(); });
    }
    void* p = nullptr;
    if (cudaMallocFromPoolAsync(&p, std::max<size_t>(bytes, 256u), heldPool(), STREAM) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    held.push_back(p);
    return p;
  }
  static FoldAdaCache& foldAdaCache() {
    static LF_TLS FoldAdaCache c;
    return c;
  }
};

inline const half* getFoldedAdaHalf(const half* wBase, const float* lnBase, int nb, int outPerBlk, int in) {
  if (!wBase || !lnBase || nb <= 0 || outPerBlk <= 0 || in <= 0) return nullptr;
  auto& st = FoldAdaCache::foldAdaCache();
  const FoldAdaCache::FoldKey key{wBase, lnBase, nb, outPerBlk, in};
  auto it = st.cache.find(key);
  if (it != st.cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  const size_t total = (size_t)nb * (size_t)outPerBlk * (size_t)in;
  // Keep the overflow flag in the same allocation. A second pool
  // allocation could fail after we had reserved the entire weight.
  const size_t flagOffset = (total + 1u) & ~size_t(1);  // half elements, aligned for int
  half* dst = static_cast<half*>(st.allocHeld(flagOffset * sizeof(half) + sizeof(int)));
  if (!dst) return nullptr;
  int* dBad = reinterpret_cast<int*>(dst + flagOffset);
  CK(cudaMemsetAsync(dBad, 0, sizeof(int), STREAM));
  foldAdaWeightHalfK<<<blocks(total), 256, 0, STREAM>>>(wBase, lnBase, dst, nb, outPerBlk, in, dBad);
  CK(cudaGetLastError());
  int hBad = 1;
  CK(cudaMemcpyAsync(&hBad, dBad, sizeof(int), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  if (hBad) st.discardHeld(dst);
  const half* res = (hBad == 0) ? dst : nullptr;
  st.cache.emplace(key, res);
  return res;
}

__global__ void __launch_bounds__(256)
mulSigPeriodBiasHalfVec4K(float* __restrict__ y, const float* __restrict__ x, const half* __restrict__ gBase,
                          const float* __restrict__ bias, size_t rows, int C4, size_t gRows, int gStride4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const size_t r = t / (size_t)C4;
  const int c4 = (int)(t - r * (size_t)C4);
  const uint2 gu = reinterpret_cast<const uint2*>(gBase)[(r % gRows) * (size_t)gStride4 + (size_t)c4];
  const float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gu.x));
  const float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gu.y));
  const float4 bv = bias ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 yv = reinterpret_cast<const float4*>(y)[t];
  const float4 xv = reinterpret_cast<const float4*>(x)[t];
  yv.x = __fadd_rn(yv.x, __fmul_rn(xv.x, sigm(g01.x + bv.x)));
  yv.y = __fadd_rn(yv.y, __fmul_rn(xv.y, sigm(g01.y + bv.y)));
  yv.z = __fadd_rn(yv.z, __fmul_rn(xv.z, sigm(g23.x + bv.z)));
  yv.w = __fadd_rn(yv.w, __fmul_rn(xv.w, sigm(g23.y + bv.w)));
  reinterpret_cast<float4*>(y)[t] = yv;
}

__global__ void __launch_bounds__(256)
mulSigPeriodBiasHalfScalarK(float* __restrict__ y, const float* __restrict__ x, const half* __restrict__ gBase,
                            const float* __restrict__ bias, size_t rows, int C, size_t gRows, int gStride) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  const size_t r = t / (size_t)C;
  const int c = (int)(t - r * (size_t)C);
  const float gv = __half2float(gBase[(r % gRows) * (size_t)gStride + (size_t)c]) + (bias ? bias[c] : 0.f);
  y[t] = __fadd_rn(y[t], __fmul_rn(x[t], sigm(gv)));
}

inline void mulSigPeriodBiasHalf(float* y, const float* x, const half* gBase, const float* bias,
                                 size_t rows, int C, size_t gRows, int gStride) {
  if (!rows || !C) return;
  if ((C & 3) == 0 && (gStride & 3) == 0 &&
      ((((uintptr_t)y | (uintptr_t)x) & 15u) == 0) &&
      (((uintptr_t)gBase & 7u) == 0) && (!bias || (((uintptr_t)bias & 15u) == 0))) {
    const int C4 = C >> 2;
    mulSigPeriodBiasHalfVec4K<<<blocks(rows * (size_t)C4), 256, 0, STREAM>>>(
        y, x, gBase, bias, rows, C4, gRows, gStride >> 2);
  } else {
    mulSigPeriodBiasHalfScalarK<<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(
        y, x, gBase, bias, rows, C, gRows, gStride);
  }
}

template <class TO, bool MASKED, int K>
__global__ void __launch_bounds__(256)
lnAdaFinishHalfSSRegK(TO* __restrict__ y, const float* __restrict__ x, const float* __restrict__ valid,
                      const half* __restrict__ ssBase, const float* __restrict__ sb,
                      size_t rows, size_t cRows, int ssStride, float eps) {
  constexpr int C = K * 32;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) return;
  TO* yr = y + r * (size_t)C;
  if constexpr (MASKED) {
    if (valid && valid[r] == 0.f) {
#pragma unroll
      for (int k = 0; k < K; ++k) yr[lane + k * 32] = stf<TO>(0.f);
      return;
    }
  }
  const float* xr = x + r * (size_t)C;
  float xv[K];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { const float val = xr[lane + k * 32]; xv[k] = val; s += val; }
  const float mu = warpSumD(s) / (float)C;
  float v = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { const float d = xv[k] - mu; v += d * d; }
  const float inv = rsqrtf(warpSumD(v) / (float)C + eps);
  const half* sr = ssBase + (r % cRows) * (size_t)ssStride;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int c = lane + k * 32;
    const float xn = (xv[k] - mu) * inv;
    yr[c] = stf<TO>(sigm(__half2float(sr[c]) + sb[c]) * xn + __half2float(sr[C + c]));
  }
}

template <class TO, bool MASKED>
__global__ void __launch_bounds__(256)
lnAdaFinishHalfSSGenK(TO* __restrict__ y, const float* __restrict__ x, const float* __restrict__ valid,
                      const half* __restrict__ ssBase, const float* __restrict__ sb,
                      size_t rows, int C, size_t cRows, int ssStride, float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) return;
  TO* yr = y + r * (size_t)C;
  if constexpr (MASKED) {
    if (valid && valid[r] == 0.f) {
      for (int c = lane; c < C; c += 32) yr[c] = stf<TO>(0.f);
      return;
    }
  }
  const float* xr = x + r * (size_t)C;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += xr[c];
  const float mu = warpSumD(s) / (float)C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) { const float d = xr[c] - mu; v += d * d; }
  const float inv = rsqrtf(warpSumD(v) / (float)C + eps);
  const half* sr = ssBase + (r % cRows) * (size_t)ssStride;
  for (int c = lane; c < C; c += 32) {
    yr[c] = stf<TO>(sigm(__half2float(sr[c]) + sb[c]) * ((xr[c] - mu) * inv) + __half2float(sr[C + c]));
  }
}

template <class TO, bool MASKED>
inline void lnAdaFinishHalfSS(TO* y, const float* x, const float* valid, const half* ssBase, const float* sb,
                              size_t rows, int C, size_t cRows, int ssStride, float eps = 1e-5f) {
  if (!rows) return;
  const int bs = diffAdaBlockThreads(rows);
  if (C == 128) { lnAdaFinishHalfSSRegK<TO, MASKED, 4><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 256) { lnAdaFinishHalfSSRegK<TO, MASKED, 8><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 384) { lnAdaFinishHalfSSRegK<TO, MASKED, 12><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 512) { lnAdaFinishHalfSSRegK<TO, MASKED, 16><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 768) { lnAdaFinishHalfSSRegK<TO, MASKED, 24><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, cRows, ssStride, eps); return; }
  lnAdaFinishHalfSSGenK<TO, MASKED><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, C, cRows, ssStride, eps);
}
#else
inline const half* getFoldedAdaHalf(const half* wBase, const float* lnBase, int nb, int outPerBlk, int in) {
  return lin80::getFoldedAdaHalf(wBase, lnBase, nb, outPerBlk, in);
}
inline void mulSigPeriodBiasHalf(float* y, const float* x, const half* gBase, const float* bias,
                                 size_t rows, int C, size_t gRows, int gStride) {
  lin80::mulSigPeriodBiasHalf(y, x, gBase, bias, rows, C, gRows, gStride);
}
template <class TO, bool MASKED>
inline void lnAdaFinishHalfSS(TO* y, const float* x, const float* valid, const half* ssBase, const float* sb,
                              size_t rows, int C, size_t cRows, int ssStride, float eps = 1e-5f) {
  lin80::lnAdaFinishHalfSS<TO, MASKED>(y, x, valid, ssBase, sb, rows, C, cRows, ssStride, eps);
}
#endif

#if LF_OFOLD_PAIRFUSE80_V3
__device__ __forceinline__ void unpackH8D(uint4 u, float* f) {
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  const float2 c = __half22float2(*reinterpret_cast<const half2*>(&u.z));
  const float2 d = __half22float2(*reinterpret_cast<const half2*>(&u.w));
  f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
  f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}
__device__ __forceinline__ uint4 packH8D(const float* f) {
  const half2 a = __floats2half2_rn(f[0], f[1]);
  const half2 b = __floats2half2_rn(f[2], f[3]);
  const half2 c = __floats2half2_rn(f[4], f[5]);
  const half2 d = __floats2half2_rn(f[6], f[7]);
  uint4 u;
  u.x = *reinterpret_cast<const uint32_t*>(&a);
  u.y = *reinterpret_cast<const uint32_t*>(&b);
  u.z = *reinterpret_cast<const uint32_t*>(&c);
  u.w = *reinterpret_cast<const uint32_t*>(&d);
  return u;
}
__device__ __forceinline__ uint32_t q4s8PermD(float a, float b, float c, float d, float s) {
  const uint32_t b0 = __float_as_uint(a * s + 12582912.f);
  const uint32_t b1 = __float_as_uint(b * s + 12582912.f);
  const uint32_t b2 = __float_as_uint(c * s + 12582912.f);
  const uint32_t b3 = __float_as_uint(d * s + 12582912.f);
  const uint32_t p01 = __byte_perm(b0, b1, 0x0040);
  const uint32_t p23 = __byte_perm(b2, b3, 0x0040);
  return __byte_perm(p01, p23, 0x5410);
}
__device__ __forceinline__ uint32_t fastModRowD(uint32_t r, uint32_t cRows) {
  return (r < cRows) ? r : (r % cRows);
}

// V3 128-bit uint4 fused residual-gate-add + next AdaLN supporting BOTH half* updH and float* upd!
template <class TUPD, class TO, bool MASKED, int K8>
__global__ void __launch_bounds__(128)
resMulSigLnAdaVec8K(float* __restrict__ h, const TUPD* __restrict__ upd,
                    const half* __restrict__ gBase, const float* __restrict__ gBias, int gStride8,
                    TO* __restrict__ y, const float* __restrict__ valid,
                    const half* __restrict__ ssBase, const float* __restrict__ sb, int ssStride8,
                    uint32_t rows, uint32_t cRows, float eps) {
  constexpr int C8 = K8 * 32;
  constexpr int C4 = K8 * 64;
  constexpr int C = K8 * 256;
  const uint32_t r = ((uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  const uint32_t cr = fastModRowD(r, cRows);

  float4* __restrict__ hr = reinterpret_cast<float4*>(h) + (size_t)r * (size_t)C4;
  const uint4* __restrict__ gr = reinterpret_cast<const uint4*>(gBase) + (size_t)cr * (size_t)gStride8;
  const bool masked = MASKED && (valid != nullptr) && (valid[r] == 0.f);

  float xv[K8 * 8];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K8; ++k) {
    const int idx8 = k * 32 + lane;
    const int idx4 = idx8 * 2;
    const float4 h0 = hr[idx4 + 0];
    const float4 h1 = hr[idx4 + 1];
    float uv[8];
    if constexpr (std::is_same_v<TUPD, half>) {
      const uint4* __restrict__ ur = reinterpret_cast<const uint4*>(upd) + (size_t)r * (size_t)C8;
      unpackH8D(ur[idx8], uv);
    } else {
      const float4* __restrict__ ur = reinterpret_cast<const float4*>(upd) + (size_t)r * (size_t)C4;
      const float4 u0 = ur[idx4 + 0];
      const float4 u1 = ur[idx4 + 1];
      uv[0] = u0.x; uv[1] = u0.y; uv[2] = u0.z; uv[3] = u0.w;
      uv[4] = u1.x; uv[5] = u1.y; uv[6] = u1.z; uv[7] = u1.w;
    }
    float gv[8];
    unpackH8D(__ldg(gr + idx8), gv);
    const float4 b0 = gBias ? loadF4Safe(gBias, idx8 * 8 + 0) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 b1 = gBias ? loadF4Safe(gBias, idx8 * 8 + 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float nh0 = __fadd_rn(h0.x, __fmul_rn(uv[0], sigm(gv[0] + b0.x)));
    const float nh1 = __fadd_rn(h0.y, __fmul_rn(uv[1], sigm(gv[1] + b0.y)));
    const float nh2 = __fadd_rn(h0.z, __fmul_rn(uv[2], sigm(gv[2] + b0.z)));
    const float nh3 = __fadd_rn(h0.w, __fmul_rn(uv[3], sigm(gv[3] + b0.w)));
    const float nh4 = __fadd_rn(h1.x, __fmul_rn(uv[4], sigm(gv[4] + b1.x)));
    const float nh5 = __fadd_rn(h1.y, __fmul_rn(uv[5], sigm(gv[5] + b1.y)));
    const float nh6 = __fadd_rn(h1.z, __fmul_rn(uv[6], sigm(gv[6] + b1.z)));
    const float nh7 = __fadd_rn(h1.w, __fmul_rn(uv[7], sigm(gv[7] + b1.w)));
    hr[idx4 + 0] = make_float4(nh0, nh1, nh2, nh3);
    hr[idx4 + 1] = make_float4(nh4, nh5, nh6, nh7);
    if (!masked) {
      float* xd = xv + k * 8;
      xd[0] = nh0; xd[1] = nh1; xd[2] = nh2; xd[3] = nh3;
      xd[4] = nh4; xd[5] = nh5; xd[6] = nh6; xd[7] = nh7;
      s += ((nh0 + nh1) + (nh2 + nh3)) + ((nh4 + nh5) + (nh6 + nh7));
    }
  }
  if (masked) {
    if constexpr (std::is_same_v<TO, float>) {
      float4* __restrict__ yr = reinterpret_cast<float4*>(y) + (size_t)r * (size_t)C4;
#pragma unroll
      for (int k = 0; k < K8; ++k) {
        const int idx4 = (k * 32 + lane) * 2;
        yr[idx4 + 0] = make_float4(0.f, 0.f, 0.f, 0.f);
        yr[idx4 + 1] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    } else {
      uint4* __restrict__ yr = reinterpret_cast<uint4*>(y) + (size_t)r * (size_t)C8;
#pragma unroll
      for (int k = 0; k < K8; ++k) yr[k * 32 + lane] = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  const float mu = warpSumD(s) * (1.f / (float)C);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < K8 * 8; ++i) {
    const float d = xv[i] - mu;
    xv[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSumD(var) * (1.f / (float)C) + eps);
  const uint4* __restrict__ sr = reinterpret_cast<const uint4*>(ssBase) + (size_t)cr * (size_t)ssStride8;
#pragma unroll
  for (int k = 0; k < K8; ++k) {
    const int idx8 = k * 32 + lane;
    float sc[8], sh[8];
    unpackH8D(__ldg(sr + idx8), sc);
    unpackH8D(__ldg(sr + C8 + idx8), sh);
    const float4 sb0 = loadF4Safe(sb, idx8 * 8 + 0);
    const float4 sb1 = loadF4Safe(sb, idx8 * 8 + 4);
    const float* xs = xv + k * 8;
    float ov[8];
    ov[0] = fmaf(sigm(sc[0] + sb0.x), xs[0] * inv, sh[0]);
    ov[1] = fmaf(sigm(sc[1] + sb0.y), xs[1] * inv, sh[1]);
    ov[2] = fmaf(sigm(sc[2] + sb0.z), xs[2] * inv, sh[2]);
    ov[3] = fmaf(sigm(sc[3] + sb0.w), xs[3] * inv, sh[3]);
    ov[4] = fmaf(sigm(sc[4] + sb1.x), xs[4] * inv, sh[4]);
    ov[5] = fmaf(sigm(sc[5] + sb1.y), xs[5] * inv, sh[5]);
    ov[6] = fmaf(sigm(sc[6] + sb1.z), xs[6] * inv, sh[6]);
    ov[7] = fmaf(sigm(sc[7] + sb1.w), xs[7] * inv, sh[7]);
    if constexpr (std::is_same_v<TO, float>) {
      const int idx4 = idx8 * 2;
      float4* __restrict__ yr = reinterpret_cast<float4*>(y) + (size_t)r * (size_t)C4;
      yr[idx4 + 0] = make_float4(ov[0], ov[1], ov[2], ov[3]);
      yr[idx4 + 1] = make_float4(ov[4], ov[5], ov[6], ov[7]);
    } else {
      uint4* __restrict__ yr = reinterpret_cast<uint4*>(y) + (size_t)r * (size_t)C8;
      yr[idx8] = packH8D(ov);
    }
  }
}

#if LF_OFOLD_PAIRFUSE80_I8
template <int K8>
__device__ __forceinline__ void quantRegVec8ToI8D(const float (&y)[K8 * 8], int8_t* __restrict__ dstRow,
                                                  float* __restrict__ dstSc, uint32_t row, int lane) {
  uint32_t uMax = 0u;
#pragma unroll
  for (int i = 0; i < K8 * 8; ++i) uMax = max(uMax, __float_as_uint(y[i]) & 0x7fffffffu);
  uMax = warpMaxD(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool tiny = (uMax <= 0x0d800000u);
  const bool ok = (!nonFin) && (!tiny);
  const float mx = __uint_as_float(uMax);
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (lane == 0) dstSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(dstRow);
#pragma unroll
  for (int k = 0; k < K8; ++k) {
    uint2 q = make_uint2(0u, 0u);
    if (ok) {
      const float* ys = y + k * 8;
      q.x = q4s8PermD(ys[0], ys[1], ys[2], ys[3], qSc);
      q.y = q4s8PermD(ys[4], ys[5], ys[6], ys[7], qSc);
    }
    dst8[k * 32 + lane] = q;
  }
}

template <int K8>
__global__ void __launch_bounds__(128)
resMulSigLnAdaToI8Vec8K(float* __restrict__ h, const float* __restrict__ upd,
                        const half* __restrict__ gBase, const float* __restrict__ gBias, int gStride8,
                        int8_t* __restrict__ yI8, float* __restrict__ ySc,
                        const half* __restrict__ ssBase, const float* __restrict__ sb, int ssStride8,
                        uint32_t rows, uint32_t padRows, uint32_t cRows, float eps) {
  constexpr int C8 = K8 * 32;
  constexpr int C4 = K8 * 64;
  constexpr int C = K8 * 256;
  const uint32_t r = ((uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x) >> 5;
  if (r >= padRows) return;
  const int lane = (int)(threadIdx.x & 31);
  int8_t* __restrict__ dstRow = yI8 + (size_t)r * (size_t)C;
  if (r >= rows) {
    if (lane == 0) ySc[r] = 0.f;
    uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(dstRow);
#pragma unroll
    for (int k = 0; k < K8; ++k) dst8[k * 32 + lane] = make_uint2(0u, 0u);
    return;
  }
  const uint32_t cr = fastModRowD(r, cRows);
  float4* __restrict__ hr = reinterpret_cast<float4*>(h) + (size_t)r * (size_t)C4;
  const float4* __restrict__ ur = reinterpret_cast<const float4*>(upd) + (size_t)r * (size_t)C4;
  const uint4* __restrict__ gr = reinterpret_cast<const uint4*>(gBase) + (size_t)cr * (size_t)gStride8;
  float xv[K8 * 8];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K8; ++k) {
    const int idx8 = k * 32 + lane;
    const int idx4 = idx8 * 2;
    const float4 h0 = hr[idx4 + 0];
    const float4 h1 = hr[idx4 + 1];
    const float4 u0 = ur[idx4 + 0];
    const float4 u1 = ur[idx4 + 1];
    float gv[8];
    unpackH8D(__ldg(gr + idx8), gv);
    const float4 b0 = gBias ? loadF4Safe(gBias, idx8 * 8 + 0) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 b1 = gBias ? loadF4Safe(gBias, idx8 * 8 + 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float nh0 = __fadd_rn(h0.x, __fmul_rn(u0.x, sigm(gv[0] + b0.x)));
    const float nh1 = __fadd_rn(h0.y, __fmul_rn(u0.y, sigm(gv[1] + b0.y)));
    const float nh2 = __fadd_rn(h0.z, __fmul_rn(u0.z, sigm(gv[2] + b0.z)));
    const float nh3 = __fadd_rn(h0.w, __fmul_rn(u0.w, sigm(gv[3] + b0.w)));
    const float nh4 = __fadd_rn(h1.x, __fmul_rn(u1.x, sigm(gv[4] + b1.x)));
    const float nh5 = __fadd_rn(h1.y, __fmul_rn(u1.y, sigm(gv[5] + b1.y)));
    const float nh6 = __fadd_rn(h1.z, __fmul_rn(u1.z, sigm(gv[6] + b1.z)));
    const float nh7 = __fadd_rn(h1.w, __fmul_rn(u1.w, sigm(gv[7] + b1.w)));
    hr[idx4 + 0] = make_float4(nh0, nh1, nh2, nh3);
    hr[idx4 + 1] = make_float4(nh4, nh5, nh6, nh7);
    float* xd = xv + k * 8;
    xd[0] = nh0; xd[1] = nh1; xd[2] = nh2; xd[3] = nh3;
    xd[4] = nh4; xd[5] = nh5; xd[6] = nh6; xd[7] = nh7;
    s += ((nh0 + nh1) + (nh2 + nh3)) + ((nh4 + nh5) + (nh6 + nh7));
  }
  const float mu = warpSumD(s) * (1.f / (float)C);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < K8 * 8; ++i) { const float d = xv[i] - mu; xv[i] = d; var += d * d; }
  const float inv = rsqrtf(warpSumD(var) * (1.f / (float)C) + eps);
  const uint4* __restrict__ sr = reinterpret_cast<const uint4*>(ssBase) + (size_t)cr * (size_t)ssStride8;
#pragma unroll
  for (int k = 0; k < K8; ++k) {
    const int idx8 = k * 32 + lane;
    float sc[8], sh[8];
    unpackH8D(__ldg(sr + idx8), sc);
    unpackH8D(__ldg(sr + C8 + idx8), sh);
    const float4 sb0 = loadF4Safe(sb, idx8 * 8 + 0);
    const float4 sb1 = loadF4Safe(sb, idx8 * 8 + 4);
    float* xd = xv + k * 8;
    xd[0] = fmaf(sigm(sc[0] + sb0.x), xd[0] * inv, sh[0]);
    xd[1] = fmaf(sigm(sc[1] + sb0.y), xd[1] * inv, sh[1]);
    xd[2] = fmaf(sigm(sc[2] + sb0.z), xd[2] * inv, sh[2]);
    xd[3] = fmaf(sigm(sc[3] + sb0.w), xd[3] * inv, sh[3]);
    xd[4] = fmaf(sigm(sc[4] + sb1.x), xd[4] * inv, sh[4]);
    xd[5] = fmaf(sigm(sc[5] + sb1.y), xd[5] * inv, sh[5]);
    xd[6] = fmaf(sigm(sc[6] + sb1.z), xd[6] * inv, sh[6]);
    xd[7] = fmaf(sigm(sc[7] + sb1.w), xd[7] * inv, sh[7]);
  }
  quantRegVec8ToI8D<K8>(xv, dstRow, ySc, r, lane);
}

template <int K8>
__global__ void __launch_bounds__(128)
resMulSigLnAdaChainedDualToI8Vec8K(float* __restrict__ h, const float* __restrict__ upd,
                                   const half* __restrict__ gBase, const float* __restrict__ gBias, int gStride8,
                                   int8_t* __restrict__ nqI8, float* __restrict__ nqSc,
                                   int8_t* __restrict__ kbI8, float* __restrict__ kbSc,
                                   const half* __restrict__ ssC, const float* __restrict__ sbC,
                                   const half* __restrict__ ssK, const float* __restrict__ sbK,
                                   int ssStride8, uint32_t rows, uint32_t padRows, uint32_t cRows, float eps) {
  constexpr int C8 = K8 * 32;
  constexpr int C4 = K8 * 64;
  constexpr int C = K8 * 256;
  const uint32_t r = ((uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x) >> 5;
  if (r >= padRows) return;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) {
    if (lane == 0) { nqSc[r] = 0.f; kbSc[r] = 0.f; }
    uint2* __restrict__ dq = reinterpret_cast<uint2*>(nqI8 + (size_t)r * (size_t)C);
    uint2* __restrict__ dk = reinterpret_cast<uint2*>(kbI8 + (size_t)r * (size_t)C);
#pragma unroll
    for (int k = 0; k < K8; ++k) { dq[k * 32 + lane] = make_uint2(0u, 0u); dk[k * 32 + lane] = make_uint2(0u, 0u); }
    return;
  }
  const uint32_t cr = fastModRowD(r, cRows);
  float4* __restrict__ hr = reinterpret_cast<float4*>(h) + (size_t)r * (size_t)C4;
  const float4* __restrict__ ur = reinterpret_cast<const float4*>(upd) + (size_t)r * (size_t)C4;
  const uint4* __restrict__ gr = reinterpret_cast<const uint4*>(gBase) + (size_t)cr * (size_t)gStride8;
  float xv[K8 * 8];
  float s1 = 0.f;
#pragma unroll
  for (int k = 0; k < K8; ++k) {
    const int idx8 = k * 32 + lane;
    const int idx4 = idx8 * 2;
    const float4 h0 = hr[idx4 + 0];
    const float4 h1 = hr[idx4 + 1];
    const float4 u0 = ur[idx4 + 0];
    const float4 u1 = ur[idx4 + 1];
    float gv[8];
    unpackH8D(__ldg(gr + idx8), gv);
    const float4 b0 = gBias ? loadF4Safe(gBias, idx8 * 8 + 0) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 b1 = gBias ? loadF4Safe(gBias, idx8 * 8 + 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float nh0 = __fadd_rn(h0.x, __fmul_rn(u0.x, sigm(gv[0] + b0.x)));
    const float nh1 = __fadd_rn(h0.y, __fmul_rn(u0.y, sigm(gv[1] + b0.y)));
    const float nh2 = __fadd_rn(h0.z, __fmul_rn(u0.z, sigm(gv[2] + b0.z)));
    const float nh3 = __fadd_rn(h0.w, __fmul_rn(u0.w, sigm(gv[3] + b0.w)));
    const float nh4 = __fadd_rn(h1.x, __fmul_rn(u1.x, sigm(gv[4] + b1.x)));
    const float nh5 = __fadd_rn(h1.y, __fmul_rn(u1.y, sigm(gv[5] + b1.y)));
    const float nh6 = __fadd_rn(h1.z, __fmul_rn(u1.z, sigm(gv[6] + b1.z)));
    const float nh7 = __fadd_rn(h1.w, __fmul_rn(u1.w, sigm(gv[7] + b1.w)));
    hr[idx4 + 0] = make_float4(nh0, nh1, nh2, nh3);
    hr[idx4 + 1] = make_float4(nh4, nh5, nh6, nh7);
    float* xd = xv + k * 8;
    xd[0] = nh0; xd[1] = nh1; xd[2] = nh2; xd[3] = nh3;
    xd[4] = nh4; xd[5] = nh5; xd[6] = nh6; xd[7] = nh7;
    s1 += ((nh0 + nh1) + (nh2 + nh3)) + ((nh4 + nh5) + (nh6 + nh7));
  }
  const float mu1 = warpSumD(s1) * (1.f / (float)C);
  float var1 = 0.f;
#pragma unroll
  for (int i = 0; i < K8 * 8; ++i) { const float d = xv[i] - mu1; xv[i] = d; var1 += d * d; }
  const float inv1 = rsqrtf(warpSumD(var1) * (1.f / (float)C) + eps);

  const uint4* __restrict__ srC = reinterpret_cast<const uint4*>(ssC) + (size_t)cr * (size_t)ssStride8;
  float s2 = 0.f;
#pragma unroll
  for (int k = 0; k < K8; ++k) {
    const int idx8 = k * 32 + lane;
    const uint4 scU = __ldg(srC + idx8);
    const uint4 shU = __ldg(srC + C8 + idx8);
    const float4 sb0 = loadF4Safe(sbC, idx8 * 8 + 0);
    const float4 sb1 = loadF4Safe(sbC, idx8 * 8 + 4);
    float* xd = xv + k * 8;
    const float4 sc0 = unpackH4(make_uint2(scU.x, scU.y));
    const float4 sh0 = unpackH4(make_uint2(shU.x, shU.y));
    xd[0] = fmaf(sigm(sc0.x + sb0.x), xd[0] * inv1, sh0.x);
    xd[1] = fmaf(sigm(sc0.y + sb0.y), xd[1] * inv1, sh0.y);
    xd[2] = fmaf(sigm(sc0.z + sb0.z), xd[2] * inv1, sh0.z);
    xd[3] = fmaf(sigm(sc0.w + sb0.w), xd[3] * inv1, sh0.w);
    const float4 sc1 = unpackH4(make_uint2(scU.z, scU.w));
    const float4 sh1 = unpackH4(make_uint2(shU.z, shU.w));
    xd[4] = fmaf(sigm(sc1.x + sb1.x), xd[4] * inv1, sh1.x);
    xd[5] = fmaf(sigm(sc1.y + sb1.y), xd[5] * inv1, sh1.y);
    xd[6] = fmaf(sigm(sc1.z + sb1.z), xd[6] * inv1, sh1.z);
    xd[7] = fmaf(sigm(sc1.w + sb1.w), xd[7] * inv1, sh1.w);
    s2 += ((xd[0] + xd[1]) + (xd[2] + xd[3])) + ((xd[4] + xd[5]) + (xd[6] + xd[7]));
  }
  quantRegVec8ToI8D<K8>(xv, nqI8 + (size_t)r * (size_t)C, nqSc, r, lane);

  const float mu2 = warpSumD(s2) * (1.f / (float)C);
  float var2 = 0.f;
#pragma unroll
  for (int i = 0; i < K8 * 8; ++i) { const float d = xv[i] - mu2; xv[i] = d; var2 += d * d; }
  const float inv2 = rsqrtf(warpSumD(var2) * (1.f / (float)C) + eps);

  const uint4* __restrict__ srK = reinterpret_cast<const uint4*>(ssK) + (size_t)cr * (size_t)ssStride8;
#pragma unroll
  for (int k = 0; k < K8; ++k) {
    const int idx8 = k * 32 + lane;
    const uint4 scU = __ldg(srK + idx8);
    const uint4 shU = __ldg(srK + C8 + idx8);
    const float4 sb0 = loadF4Safe(sbK, idx8 * 8 + 0);
    const float4 sb1 = loadF4Safe(sbK, idx8 * 8 + 4);
    float* xd = xv + k * 8;
    const float4 sc0 = unpackH4(make_uint2(scU.x, scU.y));
    const float4 sh0 = unpackH4(make_uint2(shU.x, shU.y));
    xd[0] = fmaf(sigm(sc0.x + sb0.x), xd[0] * inv2, sh0.x);
    xd[1] = fmaf(sigm(sc0.y + sb0.y), xd[1] * inv2, sh0.y);
    xd[2] = fmaf(sigm(sc0.z + sb0.z), xd[2] * inv2, sh0.z);
    xd[3] = fmaf(sigm(sc0.w + sb0.w), xd[3] * inv2, sh0.w);
    const float4 sc1 = unpackH4(make_uint2(scU.z, scU.w));
    const float4 sh1 = unpackH4(make_uint2(shU.z, shU.w));
    xd[4] = fmaf(sigm(sc1.x + sb1.x), xd[4] * inv2, sh1.x);
    xd[5] = fmaf(sigm(sc1.y + sb1.y), xd[5] * inv2, sh1.y);
    xd[6] = fmaf(sigm(sc1.z + sb1.z), xd[6] * inv2, sh1.z);
    xd[7] = fmaf(sigm(sc1.w + sb1.w), xd[7] * inv2, sh1.w);
  }
  quantRegVec8ToI8D<K8>(xv, kbI8 + (size_t)r * (size_t)C, kbSc, r, lane);
}
#endif  // LF_OFOLD_PAIRFUSE80_I8

template <class TO, bool MASKED>
inline bool tryLaunchResMulSigLnAdaFromHalf(float* h, const half* updH,
                                            const half* gBase, const float* gBias, int gStride,
                                            TO* y, const float* valid,
                                            const half* ssBase, const float* sb, int ssStride,
                                            size_t rows, int C, size_t cRows, float eps = 1e-5f) {
  if (!rows) return true;
  if (rows < 324u || rows > 0xffffffffu || cRows > 0xffffffffu) return false;
  if ((C & 7) != 0 || (gStride & 7) != 0 || (ssStride & 7) != 0) return false;
  if ((((uintptr_t)h | (uintptr_t)updH | (uintptr_t)gBase | (uintptr_t)ssBase | (uintptr_t)y) & 15u) != 0) return false;
  const int bs = diffAdaBlockThreads(rows);
  if (C == 256) { resMulSigLnAdaVec8K<half, TO, MASKED, 1><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, updH, gBase, gBias, gStride >> 3, y, valid, ssBase, sb, ssStride >> 3, (uint32_t)rows, (uint32_t)cRows, eps); return true; }
  if (C == 512) { resMulSigLnAdaVec8K<half, TO, MASKED, 2><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, updH, gBase, gBias, gStride >> 3, y, valid, ssBase, sb, ssStride >> 3, (uint32_t)rows, (uint32_t)cRows, eps); return true; }
  if (C == 768) { resMulSigLnAdaVec8K<half, TO, MASKED, 3><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, updH, gBase, gBias, gStride >> 3, y, valid, ssBase, sb, ssStride >> 3, (uint32_t)rows, (uint32_t)cRows, eps); return true; }
  return false;
}
#endif  // LF_OFOLD_PAIRFUSE80_V3

template <class TO, bool MASKED, int K4>
__global__ void __launch_bounds__(128)
resMulSigLnAdaVec4K(float* __restrict__ h, const float* __restrict__ upd,
                    const half* __restrict__ gBase, const float* __restrict__ gBias, int gStride4,
                    TO* __restrict__ y, const float* __restrict__ valid,
                    const half* __restrict__ ssBase, const float* __restrict__ sb, int ssStride4,
                    size_t rows, size_t cRows, float eps) {
  constexpr int C4 = K4 * 32;
  constexpr int C = K4 * 128;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  const size_t cr = r % cRows;

  float4* __restrict__ hr = reinterpret_cast<float4*>(h) + r * (size_t)C4;
  const float4* __restrict__ ur = reinterpret_cast<const float4*>(upd) + r * (size_t)C4;
  const uint2* __restrict__ gr = reinterpret_cast<const uint2*>(gBase) + cr * (size_t)gStride4;

  const bool masked = MASKED && (valid != nullptr) && (valid[r] == 0.f);
  float xv[K4 * 4];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 hv = hr[idx];
    const float4 uv = ur[idx];
    const float4 gv = unpackH4(__ldg(gr + idx));
    const float4 bv = gBias ? loadF4Safe(gBias, idx * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float h0 = __fadd_rn(hv.x, __fmul_rn(uv.x, sigm(gv.x + bv.x)));
    const float h1 = __fadd_rn(hv.y, __fmul_rn(uv.y, sigm(gv.y + bv.y)));
    const float h2 = __fadd_rn(hv.z, __fmul_rn(uv.z, sigm(gv.z + bv.z)));
    const float h3 = __fadd_rn(hv.w, __fmul_rn(uv.w, sigm(gv.w + bv.w)));
    hr[idx] = make_float4(h0, h1, h2, h3);
    if (!masked) {
      xv[k * 4 + 0] = h0; xv[k * 4 + 1] = h1; xv[k * 4 + 2] = h2; xv[k * 4 + 3] = h3;
      s += (h0 + h1) + (h2 + h3);
    }
  }
  if (masked) {
    if constexpr (std::is_same_v<TO, float>) {
      float4* __restrict__ yr = reinterpret_cast<float4*>(y) + r * (size_t)C4;
#pragma unroll
      for (int k = 0; k < K4; ++k) yr[k * 32 + lane] = make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
      uint2* __restrict__ yr = reinterpret_cast<uint2*>(y) + r * (size_t)C4;
#pragma unroll
      for (int k = 0; k < K4; ++k) yr[k * 32 + lane] = make_uint2(0u, 0u);
    }
    return;
  }
  const float mu = warpSumD(s) * (1.f / (float)C);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) {
    const float d = xv[i] - mu;
    xv[i] = d;
    var += d * d;
  }
  const float inv = rsqrtf(warpSumD(var) * (1.f / (float)C) + eps);
  const uint2* __restrict__ sr = reinterpret_cast<const uint2*>(ssBase) + cr * (size_t)ssStride4;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(sr + idx));
    const float4 sh = unpackH4(__ldg(sr + C4 + idx));
    const float4 sbv = loadF4Safe(sb, idx * 4);
    const float o0 = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv) + sh.x;
    const float o1 = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv) + sh.y;
    const float o2 = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv) + sh.z;
    const float o3 = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv) + sh.w;
    if constexpr (std::is_same_v<TO, float>) {
      reinterpret_cast<float4*>(y)[r * (size_t)C4 + (size_t)idx] = make_float4(o0, o1, o2, o3);
    } else {
      reinterpret_cast<uint2*>(y)[r * (size_t)C4 + (size_t)idx] = packH4(o0, o1, o2, o3);
    }
  }
}

template <class TO, bool MASKED>
__global__ void __launch_bounds__(128, 4)
resMulSigLnAdaGenK(float* __restrict__ h, const float* __restrict__ upd,
                   const half* __restrict__ gBase, const float* __restrict__ gBias, int gStride,
                   TO* __restrict__ y, const float* __restrict__ valid,
                   const half* __restrict__ ssBase, const float* __restrict__ sb, int ssStride,
                   size_t rows, int C, size_t cRows, float eps) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  const size_t cr = r % cRows;
  float* __restrict__ hr = h + r * (size_t)C;
  const bool masked = MASKED && (valid != nullptr) && (valid[r] == 0.f);
  float s = 0.f;
  {
    const float* __restrict__ ur = upd + r * (size_t)C;
    const half* __restrict__ gr = gBase + cr * (size_t)gStride;
    for (int c = lane; c < C; c += 32) {
      const float gv = __half2float(gr[c]) + (gBias ? gBias[c] : 0.f);
      const float hn = __fadd_rn(hr[c], __fmul_rn(ur[c], sigm(gv)));
      hr[c] = hn;
      if (!masked) s += hn;
    }
  }
  TO* __restrict__ yr = y + r * (size_t)C;
  if (masked) {
    for (int c = lane; c < C; c += 32) yr[c] = stf<TO>(0.f);
    return;
  }
  const float mu = warpSumD(s) / (float)C;
  float var = 0.f;
  for (int c = lane; c < C; c += 32) { const float d = hr[c] - mu; var += d * d; }
  const float inv = rsqrtf(warpSumD(var) / (float)C + eps);
  const half* __restrict__ sr = ssBase + cr * (size_t)ssStride;
  for (int c = lane; c < C; c += 32) {
    yr[c] = stf<TO>(sigm(__half2float(sr[c]) + sb[c]) * ((hr[c] - mu) * inv) + __half2float(sr[C + c]));
  }
}

template <class TO, bool MASKED>
inline void launchResMulSigLnAda(float* h, const float* upd, const half* gBase, const float* gBias, int gStride,
                                 TO* y, const float* valid, const half* ssBase, const float* sb, int ssStride,
                                 size_t rows, int C, size_t cRows, float eps = 1e-5f) {
  if (!rows) return;
  const int bs = diffAdaBlockThreads(rows);
#if LF_OFOLD_PAIRFUSE80_V3
  if (rows >= 324u && rows <= 0xffffffffu && cRows <= 0xffffffffu &&
      (C & 7) == 0 && (gStride & 7) == 0 && (ssStride & 7) == 0 &&
      ((((uintptr_t)h | (uintptr_t)upd | (uintptr_t)gBase | (uintptr_t)ssBase | (uintptr_t)y) & 15u) == 0)) {
    if (C == 256) { resMulSigLnAdaVec8K<float, TO, MASKED, 1><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 3, y, valid, ssBase, sb, ssStride >> 3, (uint32_t)rows, (uint32_t)cRows, eps); return; }
    if (C == 512) { resMulSigLnAdaVec8K<float, TO, MASKED, 2><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 3, y, valid, ssBase, sb, ssStride >> 3, (uint32_t)rows, (uint32_t)cRows, eps); return; }
    if (C == 768) { resMulSigLnAdaVec8K<float, TO, MASKED, 3><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 3, y, valid, ssBase, sb, ssStride >> 3, (uint32_t)rows, (uint32_t)cRows, eps); return; }
  }
#endif
  constexpr uintptr_t yAlign = std::is_same_v<TO, float> ? 15u : 7u;
  const bool vecOk = ((C & 3) == 0) && ((gStride & 3) == 0) && ((ssStride & 3) == 0) &&
                     ((((uintptr_t)h | (uintptr_t)upd) & 15u) == 0) &&
                     ((((uintptr_t)gBase | (uintptr_t)ssBase) & 7u) == 0) &&
                     ((((uintptr_t)y) & yAlign) == 0);
  if (vecOk) {
    if (C == 128) { resMulSigLnAdaVec4K<TO, MASKED, 1><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, y, valid, ssBase, sb, ssStride >> 2, rows, cRows, eps); return; }
    if (C == 256) { resMulSigLnAdaVec4K<TO, MASKED, 2><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, y, valid, ssBase, sb, ssStride >> 2, rows, cRows, eps); return; }
    if (C == 384) { resMulSigLnAdaVec4K<TO, MASKED, 3><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, y, valid, ssBase, sb, ssStride >> 2, rows, cRows, eps); return; }
    if (C == 512) { resMulSigLnAdaVec4K<TO, MASKED, 4><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, y, valid, ssBase, sb, ssStride >> 2, rows, cRows, eps); return; }
    if (C == 768) { resMulSigLnAdaVec4K<TO, MASKED, 6><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, y, valid, ssBase, sb, ssStride >> 2, rows, cRows, eps); return; }
  }
  resMulSigLnAdaGenK<TO, MASKED><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(
      h, upd, gBase, gBias, gStride, y, valid, ssBase, sb, ssStride, rows, C, cRows, eps);
}

template <int K4>
__global__ void __launch_bounds__(128)
lnAdaChainedDualHalfVec4K(half* __restrict__ nqH, half* __restrict__ kbH, const float* __restrict__ h,
                          const half* __restrict__ ssC, const float* __restrict__ sbC,
                          const half* __restrict__ ssK, const float* __restrict__ sbK,
                          int ssStride4, size_t rows, size_t cRows, float eps) {
  constexpr int C4 = K4 * 32;
  constexpr int C = K4 * 128;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  const size_t cr = r % cRows;

  const float4* __restrict__ hr = reinterpret_cast<const float4*>(h) + r * (size_t)C4;
  float xv[K4 * 4];
  float s1 = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const float4 hv = hr[k * 32 + lane];
    xv[k * 4 + 0] = hv.x; xv[k * 4 + 1] = hv.y; xv[k * 4 + 2] = hv.z; xv[k * 4 + 3] = hv.w;
    s1 += (hv.x + hv.y) + (hv.z + hv.w);
  }
  const float mu1 = warpSumD(s1) * (1.f / (float)C);
  float var1 = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) { const float d = xv[i] - mu1; xv[i] = d; var1 += d * d; }
  const float inv1 = rsqrtf(warpSumD(var1) * (1.f / (float)C) + eps);

  const uint2* __restrict__ srC = reinterpret_cast<const uint2*>(ssC) + cr * (size_t)ssStride4;
  uint2* __restrict__ nqHr = reinterpret_cast<uint2*>(nqH) + r * (size_t)C4;
  float s2 = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(srC + idx));
    const float4 sh = unpackH4(__ldg(srC + C4 + idx));
    const float4 sbv = loadF4Safe(sbC, idx * 4);
    const float q0 = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv1) + sh.x;
    const float q1 = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv1) + sh.y;
    const float q2 = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv1) + sh.z;
    const float q3 = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv1) + sh.w;
    nqHr[idx] = packH4(q0, q1, q2, q3);
    xv[k * 4 + 0] = q0; xv[k * 4 + 1] = q1; xv[k * 4 + 2] = q2; xv[k * 4 + 3] = q3;
    s2 += (q0 + q1) + (q2 + q3);
  }
  const float mu2 = warpSumD(s2) * (1.f / (float)C);
  float var2 = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) { const float d = xv[i] - mu2; xv[i] = d; var2 += d * d; }
  const float inv2 = rsqrtf(warpSumD(var2) * (1.f / (float)C) + eps);

  const uint2* __restrict__ srK = reinterpret_cast<const uint2*>(ssK) + cr * (size_t)ssStride4;
  uint2* __restrict__ kbHr = reinterpret_cast<uint2*>(kbH) + r * (size_t)C4;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(srK + idx));
    const float4 sh = unpackH4(__ldg(srK + C4 + idx));
    const float4 sbv = loadF4Safe(sbK, idx * 4);
    const float b0 = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv2) + sh.x;
    const float b1 = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv2) + sh.y;
    const float b2 = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv2) + sh.z;
    const float b3 = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv2) + sh.w;
    kbHr[idx] = packH4(b0, b1, b2, b3);
  }
}

template <int K4>
__global__ void __launch_bounds__(128)
resMulSigLnAdaChainedDualHalfVec4K(float* __restrict__ h, const float* __restrict__ upd,
                                   const half* __restrict__ gBase, const float* __restrict__ gBias, int gStride4,
                                   half* __restrict__ nqH, half* __restrict__ kbH,
                                   const half* __restrict__ ssC, const float* __restrict__ sbC,
                                   const half* __restrict__ ssK, const float* __restrict__ sbK,
                                   int ssStride4, size_t rows, size_t cRows, float eps) {
  constexpr int C4 = K4 * 32;
  constexpr int C = K4 * 128;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  const size_t cr = r % cRows;

  float4* __restrict__ hr = reinterpret_cast<float4*>(h) + r * (size_t)C4;
  const float4* __restrict__ ur = reinterpret_cast<const float4*>(upd) + r * (size_t)C4;
  const uint2* __restrict__ gr = reinterpret_cast<const uint2*>(gBase) + cr * (size_t)gStride4;
  float xv[K4 * 4];
  float s1 = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 hv = hr[idx];
    const float4 uv = ur[idx];
    const float4 gv = unpackH4(__ldg(gr + idx));
    const float4 bv = gBias ? loadF4Safe(gBias, idx * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float h0 = __fadd_rn(hv.x, __fmul_rn(uv.x, sigm(gv.x + bv.x)));
    const float h1 = __fadd_rn(hv.y, __fmul_rn(uv.y, sigm(gv.y + bv.y)));
    const float h2 = __fadd_rn(hv.z, __fmul_rn(uv.z, sigm(gv.z + bv.z)));
    const float h3 = __fadd_rn(hv.w, __fmul_rn(uv.w, sigm(gv.w + bv.w)));
    hr[idx] = make_float4(h0, h1, h2, h3);
    xv[k * 4 + 0] = h0; xv[k * 4 + 1] = h1; xv[k * 4 + 2] = h2; xv[k * 4 + 3] = h3;
    s1 += (h0 + h1) + (h2 + h3);
  }
  const float mu1 = warpSumD(s1) * (1.f / (float)C);
  float var1 = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) { const float d = xv[i] - mu1; xv[i] = d; var1 += d * d; }
  const float inv1 = rsqrtf(warpSumD(var1) * (1.f / (float)C) + eps);

  const uint2* __restrict__ srC = reinterpret_cast<const uint2*>(ssC) + cr * (size_t)ssStride4;
  uint2* __restrict__ nqHr = reinterpret_cast<uint2*>(nqH) + r * (size_t)C4;
  float s2 = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(srC + idx));
    const float4 sh = unpackH4(__ldg(srC + C4 + idx));
    const float4 sbv = loadF4Safe(sbC, idx * 4);
    const float q0 = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv1) + sh.x;
    const float q1 = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv1) + sh.y;
    const float q2 = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv1) + sh.z;
    const float q3 = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv1) + sh.w;
    nqHr[idx] = packH4(q0, q1, q2, q3);
    xv[k * 4 + 0] = q0; xv[k * 4 + 1] = q1; xv[k * 4 + 2] = q2; xv[k * 4 + 3] = q3;
    s2 += (q0 + q1) + (q2 + q3);
  }
  const float mu2 = warpSumD(s2) * (1.f / (float)C);
  float var2 = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) { const float d = xv[i] - mu2; xv[i] = d; var2 += d * d; }
  const float inv2 = rsqrtf(warpSumD(var2) * (1.f / (float)C) + eps);

  const uint2* __restrict__ srK = reinterpret_cast<const uint2*>(ssK) + cr * (size_t)ssStride4;
  uint2* __restrict__ kbHr = reinterpret_cast<uint2*>(kbH) + r * (size_t)C4;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(srK + idx));
    const float4 sh = unpackH4(__ldg(srK + C4 + idx));
    const float4 sbv = loadF4Safe(sbK, idx * 4);
    const float b0 = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv2) + sh.x;
    const float b1 = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv2) + sh.y;
    const float b2 = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv2) + sh.z;
    const float b3 = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv2) + sh.w;
    kbHr[idx] = packH4(b0, b1, b2, b3);
  }
}

inline bool canChainedDualVec4(int C, int ssStride, const void* h, const void* nqH, const void* kbH,
                               const void* ssC, const void* ssK) {
  return (C == 128 || C == 256 || C == 384 || C == 512 || C == 768) && ((ssStride & 3) == 0) &&
         ((((uintptr_t)h) & 15u) == 0) &&
         ((((uintptr_t)nqH | (uintptr_t)kbH | (uintptr_t)ssC | (uintptr_t)ssK) & 7u) == 0);
}

inline void launchLnAdaChainedDualHalf(half* nqH, half* kbH, const float* h,
                                       const half* ssC, const float* sbC,
                                       const half* ssK, const float* sbK,
                                       int ssStride, size_t rows, int C, size_t cRows, float eps = 1e-5f) {
  if (!rows) return;
  const int bs = diffAdaBlockThreads(rows);
  if (C == 128) { lnAdaChainedDualHalfVec4K<1><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(nqH, kbH, h, ssC, sbC, ssK, sbK, ssStride >> 2, rows, cRows, eps); return; }
  if (C == 256) { lnAdaChainedDualHalfVec4K<2><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(nqH, kbH, h, ssC, sbC, ssK, sbK, ssStride >> 2, rows, cRows, eps); return; }
  if (C == 384) { lnAdaChainedDualHalfVec4K<3><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(nqH, kbH, h, ssC, sbC, ssK, sbK, ssStride >> 2, rows, cRows, eps); return; }
  if (C == 512) { lnAdaChainedDualHalfVec4K<4><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(nqH, kbH, h, ssC, sbC, ssK, sbK, ssStride >> 2, rows, cRows, eps); return; }
  if (C == 768) { lnAdaChainedDualHalfVec4K<6><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(nqH, kbH, h, ssC, sbC, ssK, sbK, ssStride >> 2, rows, cRows, eps); return; }
}

inline void launchResMulSigLnAdaChainedDualHalf(float* h, const float* upd,
                                                const half* gBase, const float* gBias, int gStride,
                                                half* nqH, half* kbH,
                                                const half* ssC, const float* sbC,
                                                const half* ssK, const float* sbK,
                                                int ssStride, size_t rows, int C, size_t cRows, float eps = 1e-5f) {
  if (!rows) return;
  const int bs = diffAdaBlockThreads(rows);
  if (C == 128) { resMulSigLnAdaChainedDualHalfVec4K<1><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, nqH, kbH, ssC, sbC, ssK, sbK, ssStride >> 2, rows, cRows, eps); return; }
  if (C == 256) { resMulSigLnAdaChainedDualHalfVec4K<2><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, nqH, kbH, ssC, sbC, ssK, sbK, ssStride >> 2, rows, cRows, eps); return; }
  if (C == 384) { resMulSigLnAdaChainedDualHalfVec4K<3><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, nqH, kbH, ssC, sbC, ssK, sbK, ssStride >> 2, rows, cRows, eps); return; }
  if (C == 512) { resMulSigLnAdaChainedDualHalfVec4K<4><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, nqH, kbH, ssC, sbC, ssK, sbK, ssStride >> 2, rows, cRows, eps); return; }
  if (C == 768) { resMulSigLnAdaChainedDualHalfVec4K<6><<<blocks(rows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, nqH, kbH, ssC, sbC, ssK, sbK, ssStride >> 2, rows, cRows, eps); return; }
}

#if LF_OFOLD_PAIRFUSE80_I8
template <int K4>
__device__ __forceinline__ void quantRegVec4ToI8(const float (&y)[K4 * 4], int8_t* __restrict__ dstRow,
                                                 float* __restrict__ dstSc, size_t row, int lane) {
  uint32_t uMax = 0u;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) uMax = max(uMax, __float_as_uint(y[i]) & 0x7fffffffu);
  uMax = warpMaxD(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool tiny = (uMax <= 0x0d800000u);
  const bool ok = (!nonFin) && (!tiny);
  const float mx = __uint_as_float(uMax);
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (lane == 0) dstSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  uint32_t* __restrict__ dst4 = reinterpret_cast<uint32_t*>(dstRow);
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    dst4[k * 32 + lane] = ok ? q4s8FastD(y[k * 4 + 0], y[k * 4 + 1], y[k * 4 + 2], y[k * 4 + 3], qSc) : 0u;
  }
}

template <int K4>
__global__ void __launch_bounds__(128)
lnAdaFinishToI8Vec4K(int8_t* __restrict__ yI8, float* __restrict__ ySc, const float* __restrict__ h,
                     const half* __restrict__ ssBase, const float* __restrict__ sb, int ssStride4,
                     size_t rows, size_t padRows, size_t cRows, float eps) {
  constexpr int C4 = K4 * 32;
  constexpr int C = K4 * 128;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= padRows) return;
  const int lane = (int)(threadIdx.x & 31);
  int8_t* __restrict__ dstRow = yI8 + r * (size_t)C;
  if (r >= rows) {
    if (lane == 0) ySc[r] = 0.f;
    uint32_t* __restrict__ dst4 = reinterpret_cast<uint32_t*>(dstRow);
#pragma unroll
    for (int k = 0; k < K4; ++k) dst4[k * 32 + lane] = 0u;
    return;
  }
  const float4* __restrict__ hr = reinterpret_cast<const float4*>(h) + r * (size_t)C4;
  float xv[K4 * 4];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const float4 hv = hr[k * 32 + lane];
    xv[k * 4 + 0] = hv.x; xv[k * 4 + 1] = hv.y; xv[k * 4 + 2] = hv.z; xv[k * 4 + 3] = hv.w;
    s += (hv.x + hv.y) + (hv.z + hv.w);
  }
  const float mu = warpSumD(s) * (1.f / (float)C);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) { const float d = xv[i] - mu; xv[i] = d; var += d * d; }
  const float inv = rsqrtf(warpSumD(var) * (1.f / (float)C) + eps);
  const uint2* __restrict__ sr = reinterpret_cast<const uint2*>(ssBase) + (r % cRows) * (size_t)ssStride4;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(sr + idx));
    const float4 sh = unpackH4(__ldg(sr + C4 + idx));
    const float4 sbv = loadF4Safe(sb, idx * 4);
    xv[k * 4 + 0] = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv) + sh.x;
    xv[k * 4 + 1] = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv) + sh.y;
    xv[k * 4 + 2] = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv) + sh.z;
    xv[k * 4 + 3] = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv) + sh.w;
  }
  quantRegVec4ToI8<K4>(xv, dstRow, ySc, r, lane);
}

template <int K4>
__global__ void __launch_bounds__(128)
resMulSigLnAdaToI8Vec4K(float* __restrict__ h, const float* __restrict__ upd,
                        const half* __restrict__ gBase, const float* __restrict__ gBias, int gStride4,
                        int8_t* __restrict__ yI8, float* __restrict__ ySc,
                        const half* __restrict__ ssBase, const float* __restrict__ sb, int ssStride4,
                        size_t rows, size_t padRows, size_t cRows, float eps) {
  constexpr int C4 = K4 * 32;
  constexpr int C = K4 * 128;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= padRows) return;
  const int lane = (int)(threadIdx.x & 31);
  int8_t* __restrict__ dstRow = yI8 + r * (size_t)C;
  if (r >= rows) {
    if (lane == 0) ySc[r] = 0.f;
    uint32_t* __restrict__ dst4 = reinterpret_cast<uint32_t*>(dstRow);
#pragma unroll
    for (int k = 0; k < K4; ++k) dst4[k * 32 + lane] = 0u;
    return;
  }
  const size_t cr = r % cRows;
  float4* __restrict__ hr = reinterpret_cast<float4*>(h) + r * (size_t)C4;
  const float4* __restrict__ ur = reinterpret_cast<const float4*>(upd) + r * (size_t)C4;
  const uint2* __restrict__ gr = reinterpret_cast<const uint2*>(gBase) + cr * (size_t)gStride4;
  float xv[K4 * 4];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 hv = hr[idx];
    const float4 uv = ur[idx];
    const float4 gv = unpackH4(__ldg(gr + idx));
    const float4 bv = gBias ? loadF4Safe(gBias, idx * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float h0 = __fadd_rn(hv.x, __fmul_rn(uv.x, sigm(gv.x + bv.x)));
    const float h1 = __fadd_rn(hv.y, __fmul_rn(uv.y, sigm(gv.y + bv.y)));
    const float h2 = __fadd_rn(hv.z, __fmul_rn(uv.z, sigm(gv.z + bv.z)));
    const float h3 = __fadd_rn(hv.w, __fmul_rn(uv.w, sigm(gv.w + bv.w)));
    hr[idx] = make_float4(h0, h1, h2, h3);
    xv[k * 4 + 0] = h0; xv[k * 4 + 1] = h1; xv[k * 4 + 2] = h2; xv[k * 4 + 3] = h3;
    s += (h0 + h1) + (h2 + h3);
  }
  const float mu = warpSumD(s) * (1.f / (float)C);
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) { const float d = xv[i] - mu; xv[i] = d; var += d * d; }
  const float inv = rsqrtf(warpSumD(var) * (1.f / (float)C) + eps);
  const uint2* __restrict__ sr = reinterpret_cast<const uint2*>(ssBase) + cr * (size_t)ssStride4;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(sr + idx));
    const float4 sh = unpackH4(__ldg(sr + C4 + idx));
    const float4 sbv = loadF4Safe(sb, idx * 4);
    xv[k * 4 + 0] = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv) + sh.x;
    xv[k * 4 + 1] = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv) + sh.y;
    xv[k * 4 + 2] = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv) + sh.z;
    xv[k * 4 + 3] = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv) + sh.w;
  }
  quantRegVec4ToI8<K4>(xv, dstRow, ySc, r, lane);
}

template <int K4>
__global__ void __launch_bounds__(128)
lnAdaChainedDualToI8Vec4K(int8_t* __restrict__ nqI8, float* __restrict__ nqSc,
                          int8_t* __restrict__ kbI8, float* __restrict__ kbSc,
                          const float* __restrict__ h,
                          const half* __restrict__ ssC, const float* __restrict__ sbC,
                          const half* __restrict__ ssK, const float* __restrict__ sbK,
                          int ssStride4, size_t rows, size_t padRows, size_t cRows, float eps) {
  constexpr int C4 = K4 * 32;
  constexpr int C = K4 * 128;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= padRows) return;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) {
    if (lane == 0) { nqSc[r] = 0.f; kbSc[r] = 0.f; }
    uint32_t* __restrict__ dq = reinterpret_cast<uint32_t*>(nqI8 + r * (size_t)C);
    uint32_t* __restrict__ dk = reinterpret_cast<uint32_t*>(kbI8 + r * (size_t)C);
#pragma unroll
    for (int k = 0; k < K4; ++k) { dq[k * 32 + lane] = 0u; dk[k * 32 + lane] = 0u; }
    return;
  }
  const size_t cr = r % cRows;
  const float4* __restrict__ hr = reinterpret_cast<const float4*>(h) + r * (size_t)C4;
  float xv[K4 * 4];
  float s1 = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const float4 hv = hr[k * 32 + lane];
    xv[k * 4 + 0] = hv.x; xv[k * 4 + 1] = hv.y; xv[k * 4 + 2] = hv.z; xv[k * 4 + 3] = hv.w;
    s1 += (hv.x + hv.y) + (hv.z + hv.w);
  }
  const float mu1 = warpSumD(s1) * (1.f / (float)C);
  float var1 = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) { const float d = xv[i] - mu1; xv[i] = d; var1 += d * d; }
  const float inv1 = rsqrtf(warpSumD(var1) * (1.f / (float)C) + eps);

  const uint2* __restrict__ srC = reinterpret_cast<const uint2*>(ssC) + cr * (size_t)ssStride4;
  float s2 = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(srC + idx));
    const float4 sh = unpackH4(__ldg(srC + C4 + idx));
    const float4 sbv = loadF4Safe(sbC, idx * 4);
    const float q0 = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv1) + sh.x;
    const float q1 = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv1) + sh.y;
    const float q2 = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv1) + sh.z;
    const float q3 = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv1) + sh.w;
    xv[k * 4 + 0] = q0; xv[k * 4 + 1] = q1; xv[k * 4 + 2] = q2; xv[k * 4 + 3] = q3;
    s2 += (q0 + q1) + (q2 + q3);
  }
  quantRegVec4ToI8<K4>(xv, nqI8 + r * (size_t)C, nqSc, r, lane);

  const float mu2 = warpSumD(s2) * (1.f / (float)C);
  float var2 = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) { const float d = xv[i] - mu2; xv[i] = d; var2 += d * d; }
  const float inv2 = rsqrtf(warpSumD(var2) * (1.f / (float)C) + eps);

  const uint2* __restrict__ srK = reinterpret_cast<const uint2*>(ssK) + cr * (size_t)ssStride4;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(srK + idx));
    const float4 sh = unpackH4(__ldg(srK + C4 + idx));
    const float4 sbv = loadF4Safe(sbK, idx * 4);
    xv[k * 4 + 0] = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv2) + sh.x;
    xv[k * 4 + 1] = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv2) + sh.y;
    xv[k * 4 + 2] = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv2) + sh.z;
    xv[k * 4 + 3] = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv2) + sh.w;
  }
  quantRegVec4ToI8<K4>(xv, kbI8 + r * (size_t)C, kbSc, r, lane);
}

template <int K4>
__global__ void __launch_bounds__(128)
resMulSigLnAdaChainedDualToI8Vec4K(float* __restrict__ h, const float* __restrict__ upd,
                                   const half* __restrict__ gBase, const float* __restrict__ gBias, int gStride4,
                                   int8_t* __restrict__ nqI8, float* __restrict__ nqSc,
                                   int8_t* __restrict__ kbI8, float* __restrict__ kbSc,
                                   const half* __restrict__ ssC, const float* __restrict__ sbC,
                                   const half* __restrict__ ssK, const float* __restrict__ sbK,
                                   int ssStride4, size_t rows, size_t padRows, size_t cRows, float eps) {
  constexpr int C4 = K4 * 32;
  constexpr int C = K4 * 128;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= padRows) return;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) {
    if (lane == 0) { nqSc[r] = 0.f; kbSc[r] = 0.f; }
    uint32_t* __restrict__ dq = reinterpret_cast<uint32_t*>(nqI8 + r * (size_t)C);
    uint32_t* __restrict__ dk = reinterpret_cast<uint32_t*>(kbI8 + r * (size_t)C);
#pragma unroll
    for (int k = 0; k < K4; ++k) { dq[k * 32 + lane] = 0u; dk[k * 32 + lane] = 0u; }
    return;
  }
  const size_t cr = r % cRows;
  float4* __restrict__ hr = reinterpret_cast<float4*>(h) + r * (size_t)C4;
  const float4* __restrict__ ur = reinterpret_cast<const float4*>(upd) + r * (size_t)C4;
  const uint2* __restrict__ gr = reinterpret_cast<const uint2*>(gBase) + cr * (size_t)gStride4;
  float xv[K4 * 4];
  float s1 = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 hv = hr[idx];
    const float4 uv = ur[idx];
    const float4 gv = unpackH4(__ldg(gr + idx));
    const float4 bv = gBias ? loadF4Safe(gBias, idx * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float h0 = __fadd_rn(hv.x, __fmul_rn(uv.x, sigm(gv.x + bv.x)));
    const float h1 = __fadd_rn(hv.y, __fmul_rn(uv.y, sigm(gv.y + bv.y)));
    const float h2 = __fadd_rn(hv.z, __fmul_rn(uv.z, sigm(gv.z + bv.z)));
    const float h3 = __fadd_rn(hv.w, __fmul_rn(uv.w, sigm(gv.w + bv.w)));
    hr[idx] = make_float4(h0, h1, h2, h3);
    xv[k * 4 + 0] = h0; xv[k * 4 + 1] = h1; xv[k * 4 + 2] = h2; xv[k * 4 + 3] = h3;
    s1 += (h0 + h1) + (h2 + h3);
  }
  const float mu1 = warpSumD(s1) * (1.f / (float)C);
  float var1 = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) { const float d = xv[i] - mu1; xv[i] = d; var1 += d * d; }
  const float inv1 = rsqrtf(warpSumD(var1) * (1.f / (float)C) + eps);

  const uint2* __restrict__ srC = reinterpret_cast<const uint2*>(ssC) + cr * (size_t)ssStride4;
  float s2 = 0.f;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(srC + idx));
    const float4 sh = unpackH4(__ldg(srC + C4 + idx));
    const float4 sbv = loadF4Safe(sbC, idx * 4);
    const float q0 = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv1) + sh.x;
    const float q1 = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv1) + sh.y;
    const float q2 = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv1) + sh.z;
    const float q3 = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv1) + sh.w;
    xv[k * 4 + 0] = q0; xv[k * 4 + 1] = q1; xv[k * 4 + 2] = q2; xv[k * 4 + 3] = q3;
    s2 += (q0 + q1) + (q2 + q3);
  }
  quantRegVec4ToI8<K4>(xv, nqI8 + r * (size_t)C, nqSc, r, lane);

  const float mu2 = warpSumD(s2) * (1.f / (float)C);
  float var2 = 0.f;
#pragma unroll
  for (int i = 0; i < K4 * 4; ++i) { const float d = xv[i] - mu2; xv[i] = d; var2 += d * d; }
  const float inv2 = rsqrtf(warpSumD(var2) * (1.f / (float)C) + eps);

  const uint2* __restrict__ srK = reinterpret_cast<const uint2*>(ssK) + cr * (size_t)ssStride4;
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int idx = k * 32 + lane;
    const float4 sc = unpackH4(__ldg(srK + idx));
    const float4 sh = unpackH4(__ldg(srK + C4 + idx));
    const float4 sbv = loadF4Safe(sbK, idx * 4);
    xv[k * 4 + 0] = sigm(sc.x + sbv.x) * (xv[k * 4 + 0] * inv2) + sh.x;
    xv[k * 4 + 1] = sigm(sc.y + sbv.y) * (xv[k * 4 + 1] * inv2) + sh.y;
    xv[k * 4 + 2] = sigm(sc.z + sbv.z) * (xv[k * 4 + 2] * inv2) + sh.z;
    xv[k * 4 + 3] = sigm(sc.w + sbv.w) * (xv[k * 4 + 3] * inv2) + sh.w;
  }
  quantRegVec4ToI8<K4>(xv, kbI8 + r * (size_t)C, kbSc, r, lane);
}

__global__ void __launch_bounds__(128)
gatherRowsI8Vec16K(int8_t* __restrict__ kwI8, float* __restrict__ kwSc,
                   const int8_t* __restrict__ kbI8, const float* __restrict__ kbSc,
                   const int* __restrict__ idx, size_t rows, size_t padRows, int C16) {
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= padRows) return;
  const int lane = (int)(threadIdx.x & 31);
  uint4* __restrict__ dst = reinterpret_cast<uint4*>(kwI8) + r * (size_t)C16;
  const int srcR = (r < rows) ? idx[r] : -1;
  if (srcR < 0) {
    if (lane == 0) kwSc[r] = 0.f;
    for (int i = lane; i < C16; i += 32) dst[i] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  if (lane == 0) kwSc[r] = kbSc[srcR];
  const uint4* __restrict__ src = reinterpret_cast<const uint4*>(kbI8) + (size_t)srcR * (size_t)C16;
  for (int i = lane; i < C16; i += 32) dst[i] = src[i];
}

inline void launchLnAdaFinishToI8(int8_t* yI8, float* ySc, const float* h,
                                  const half* ssBase, const float* sb, int ssStride,
                                  size_t rows, size_t padRows, int C, size_t cRows, float eps = 1e-5f) {
  if (!padRows) return;
  const int bs = diffAdaBlockThreads(padRows);
  if (C == 128) { lnAdaFinishToI8Vec4K<1><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(yI8, ySc, h, ssBase, sb, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 256) { lnAdaFinishToI8Vec4K<2><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(yI8, ySc, h, ssBase, sb, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 384) { lnAdaFinishToI8Vec4K<3><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(yI8, ySc, h, ssBase, sb, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 512) { lnAdaFinishToI8Vec4K<4><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(yI8, ySc, h, ssBase, sb, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 768) { lnAdaFinishToI8Vec4K<6><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(yI8, ySc, h, ssBase, sb, ssStride >> 2, rows, padRows, cRows, eps); return; }
}

inline void launchResMulSigLnAdaToI8(float* h, const float* upd,
                                     const half* gBase, const float* gBias, int gStride,
                                     int8_t* yI8, float* ySc,
                                     const half* ssBase, const float* sb, int ssStride,
                                     size_t rows, size_t padRows, int C, size_t cRows, float eps = 1e-5f) {
  if (!padRows) return;
  const int bs = diffAdaBlockThreads(padRows);
#if LF_OFOLD_PAIRFUSE80_V3
  if (rows >= 324u && padRows <= 0xffffffffu && cRows <= 0xffffffffu &&
      (C & 7) == 0 && (gStride & 7) == 0 && (ssStride & 7) == 0 &&
      ((((uintptr_t)h | (uintptr_t)upd | (uintptr_t)gBase | (uintptr_t)ssBase) & 15u) == 0) &&
      (((uintptr_t)yI8 & 7u) == 0)) {
    if (C == 256) { resMulSigLnAdaToI8Vec8K<1><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 3, yI8, ySc, ssBase, sb, ssStride >> 3, (uint32_t)rows, (uint32_t)padRows, (uint32_t)cRows, eps); return; }
    if (C == 512) { resMulSigLnAdaToI8Vec8K<2><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 3, yI8, ySc, ssBase, sb, ssStride >> 3, (uint32_t)rows, (uint32_t)padRows, (uint32_t)cRows, eps); return; }
    if (C == 768) { resMulSigLnAdaToI8Vec8K<3><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 3, yI8, ySc, ssBase, sb, ssStride >> 3, (uint32_t)rows, (uint32_t)padRows, (uint32_t)cRows, eps); return; }
  }
#endif
  if (C == 128) { resMulSigLnAdaToI8Vec4K<1><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, yI8, ySc, ssBase, sb, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 256) { resMulSigLnAdaToI8Vec4K<2><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, yI8, ySc, ssBase, sb, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 384) { resMulSigLnAdaToI8Vec4K<3><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, yI8, ySc, ssBase, sb, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 512) { resMulSigLnAdaToI8Vec4K<4><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, yI8, ySc, ssBase, sb, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 768) { resMulSigLnAdaToI8Vec4K<6><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, yI8, ySc, ssBase, sb, ssStride >> 2, rows, padRows, cRows, eps); return; }
}

inline void launchLnAdaChainedDualToI8(int8_t* nqI8, float* nqSc, int8_t* kbI8, float* kbSc,
                                       const float* h, const half* ssC, const float* sbC,
                                       const half* ssK, const float* sbK,
                                       int ssStride, size_t rows, size_t padRows, int C, size_t cRows, float eps = 1e-5f) {
  if (!padRows) return;
  const int bs = diffAdaBlockThreads(padRows);
  if (C == 128) { lnAdaChainedDualToI8Vec4K<1><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(nqI8, nqSc, kbI8, kbSc, h, ssC, sbC, ssK, sbK, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 256) { lnAdaChainedDualToI8Vec4K<2><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(nqI8, nqSc, kbI8, kbSc, h, ssC, sbC, ssK, sbK, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 384) { lnAdaChainedDualToI8Vec4K<3><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(nqI8, nqSc, kbI8, kbSc, h, ssC, sbC, ssK, sbK, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 512) { lnAdaChainedDualToI8Vec4K<4><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(nqI8, nqSc, kbI8, kbSc, h, ssC, sbC, ssK, sbK, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 768) { lnAdaChainedDualToI8Vec4K<6><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(nqI8, nqSc, kbI8, kbSc, h, ssC, sbC, ssK, sbK, ssStride >> 2, rows, padRows, cRows, eps); return; }
}

inline void launchResMulSigLnAdaChainedDualToI8(float* h, const float* upd,
                                                const half* gBase, const float* gBias, int gStride,
                                                int8_t* nqI8, float* nqSc, int8_t* kbI8, float* kbSc,
                                                const half* ssC, const float* sbC,
                                                const half* ssK, const float* sbK,
                                                int ssStride, size_t rows, size_t padRows, int C, size_t cRows, float eps = 1e-5f) {
  if (!padRows) return;
  const int bs = diffAdaBlockThreads(padRows);
#if LF_OFOLD_PAIRFUSE80_V3
  if (rows >= 324u && padRows <= 0xffffffffu && cRows <= 0xffffffffu &&
      (C & 7) == 0 && (gStride & 7) == 0 && (ssStride & 7) == 0 &&
      ((((uintptr_t)h | (uintptr_t)upd | (uintptr_t)gBase | (uintptr_t)ssC | (uintptr_t)ssK) & 15u) == 0) &&
      ((((uintptr_t)nqI8 | (uintptr_t)kbI8) & 7u) == 0)) {
    if (C == 256) { resMulSigLnAdaChainedDualToI8Vec8K<1><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 3, nqI8, nqSc, kbI8, kbSc, ssC, sbC, ssK, sbK, ssStride >> 3, (uint32_t)rows, (uint32_t)padRows, (uint32_t)cRows, eps); return; }
    if (C == 512) { resMulSigLnAdaChainedDualToI8Vec8K<2><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 3, nqI8, nqSc, kbI8, kbSc, ssC, sbC, ssK, sbK, ssStride >> 3, (uint32_t)rows, (uint32_t)padRows, (uint32_t)cRows, eps); return; }
    if (C == 768) { resMulSigLnAdaChainedDualToI8Vec8K<3><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 3, nqI8, nqSc, kbI8, kbSc, ssC, sbC, ssK, sbK, ssStride >> 3, (uint32_t)rows, (uint32_t)padRows, (uint32_t)cRows, eps); return; }
  }
#endif
  if (C == 128) { resMulSigLnAdaChainedDualToI8Vec4K<1><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, nqI8, nqSc, kbI8, kbSc, ssC, sbC, ssK, sbK, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 256) { resMulSigLnAdaChainedDualToI8Vec4K<2><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, nqI8, nqSc, kbI8, kbSc, ssC, sbC, ssK, sbK, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 384) { resMulSigLnAdaChainedDualToI8Vec4K<3><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, nqI8, nqSc, kbI8, kbSc, ssC, sbC, ssK, sbK, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 512) { resMulSigLnAdaChainedDualToI8Vec4K<4><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, nqI8, nqSc, kbI8, kbSc, ssC, sbC, ssK, sbK, ssStride >> 2, rows, padRows, cRows, eps); return; }
  if (C == 768) { resMulSigLnAdaChainedDualToI8Vec4K<6><<<blocks(padRows * 32u, bs), bs, 0, STREAM>>>(h, upd, gBase, gBias, gStride >> 2, nqI8, nqSc, kbI8, kbSc, ssC, sbC, ssK, sbK, ssStride >> 2, rows, padRows, cRows, eps); return; }
}

#if PF80_HAS_LIN_I8 && LF_OFOLD_FLASH80_V2
inline bool mhaHalf80TokPreQuantI8(const L& a, const int8_t* qI8, const float* qSc,
                                   int B, int Lq, int C, int H,
                                   ofoldFlash80::AttnP16 ap16, float* upd) {
  const Wp qw = a("query_projection/weight"), kw = a("key_projection/weight"),
           vw = a("value_projection/weight"), gw = a("gate_projection/weight"),
           ow = a("output_projection/weight");
  const int inner = a.dim("query_projection/weight", 0), D = inner / H, Cout = a.dim("output_projection/weight", 0);
  const size_t nqRows = (size_t)B * (size_t)Lq;
  const half* wQKVg = lin80::getConcat4Half(qw.h, inner, kw.h, inner, vw.h, inner, gw.h, inner, C);
  if (!wQKVg) return false;
  half* qkvgH = tmp<half>(nqRows * (size_t)(4 * inner));
  if (!lin80::tryLinI8PreQuant<half>(qI8, qSc, wQKVg, qkvgH, nqRows, C, 4 * inner)) {
    fr(qkvgH);
    return false;
  }
  half* oH = tmp<half>(nqRows * (size_t)inner);
  ap16.qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
  ap16.q = qkvgH; ap16.k = qkvgH + inner; ap16.v = qkvgH + 2 * inner; ap16.g = qkvgH + 3 * inner;
  ap16.ldq = ap16.ldk = ap16.ldv = ap16.ldg = 4 * inner;
  ap16.oH = oH; ap16.oF = nullptr;
  ap16.B = B; ap16.Lq = Lq; ap16.Lk = Lq; ap16.H = H; ap16.D = D; ap16.ldo = inner;
  const bool ok = ofoldFlash80::tryLaunch16(ap16);
  if (ok) lin(oH, ow, upd, nqRows, inner, Cout);
  fr(qkvgH); fr(oH);
  return ok;
}

inline bool mhaHalf80AtomPreQuantI8(const L& a, const int8_t* qI8, const float* qSc,
                                    const int8_t* kvI8, const float* kvSc,
                                    int B, int Lq, int Lk, int C, int H,
                                    ofoldFlash80::AttnP16 ap16, float* upd) {
  const Wp qw = a("query_projection/weight"), kw = a("key_projection/weight"),
           vw = a("value_projection/weight"), gw = a("gate_projection/weight"),
           ow = a("output_projection/weight");
  const int inner = a.dim("query_projection/weight", 0), D = inner / H, Cout = a.dim("output_projection/weight", 0);
  const size_t nqRows = (size_t)B * (size_t)Lq;
  const size_t nkRows = (size_t)B * (size_t)Lk;
  const half* wQG = lin80::getConcat2Half(qw.h, inner, gw.h, inner, C);
  const half* wKV = lin80::getConcat2Half(kw.h, inner, vw.h, inner, C);
  if (!wQG || !wKV) return false;
  half* qgH = tmp<half>(nqRows * (size_t)(2 * inner));
  half* kvH = tmp<half>(nkRows * (size_t)(2 * inner));
  if (!lin80::tryLinI8PreQuant<half>(qI8, qSc, wQG, qgH, nqRows, C, 2 * inner) ||
      !lin80::tryLinI8PreQuant<half>(kvI8, kvSc, wKV, kvH, nkRows, C, 2 * inner)) {
    fr(qgH); fr(kvH);
    return false;
  }
  half* oH = tmp<half>(nqRows * (size_t)inner);
  ap16.qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
  ap16.q = qgH; ap16.g = qgH + inner; ap16.k = kvH; ap16.v = kvH + inner;
  ap16.ldq = ap16.ldg = 2 * inner; ap16.ldk = ap16.ldv = 2 * inner;
  ap16.oH = oH; ap16.oF = nullptr;
  ap16.B = B; ap16.Lq = Lq; ap16.Lk = Lk; ap16.H = H; ap16.D = D; ap16.ldo = inner;
  const bool ok = ofoldFlash80::tryLaunch16(ap16);
  if (ok) lin(oH, ow, upd, nqRows, inner, Cout);
  fr(qgH); fr(kvH); fr(oH);
  return ok;
}

#if LF_OFOLD_PAIRFUSE80_V3
inline bool mhaHalf80TokPreQuantI8ToHalf(const L& a, const int8_t* qI8, const float* qSc,
                                         int B, int Lq, int C, int H,
                                         ofoldFlash80::AttnP16 ap16, half* updH) {
  const Wp qw = a("query_projection/weight"), kw = a("key_projection/weight"),
           vw = a("value_projection/weight"), gw = a("gate_projection/weight"),
           ow = a("output_projection/weight");
  const int inner = a.dim("query_projection/weight", 0), D = inner / H, Cout = a.dim("output_projection/weight", 0);
  const size_t nqRows = (size_t)B * (size_t)Lq;
  const half* wQKVg = lin80::getConcat4Half(qw.h, inner, kw.h, inner, vw.h, inner, gw.h, inner, C);
  if (!wQKVg) return false;
  half* qkvgH = tmp<half>(nqRows * (size_t)(4 * inner));
  if (!lin80::tryLinI8PreQuant<half>(qI8, qSc, wQKVg, qkvgH, nqRows, C, 4 * inner)) {
    fr(qkvgH);
    return false;
  }
  half* oH = tmp<half>(nqRows * (size_t)inner);
  ap16.qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
  ap16.q = qkvgH; ap16.k = qkvgH + inner; ap16.v = qkvgH + 2 * inner; ap16.g = qkvgH + 3 * inner;
  ap16.ldq = ap16.ldk = ap16.ldv = ap16.ldg = 4 * inner;
  ap16.oH = oH; ap16.oF = nullptr;
  ap16.B = B; ap16.Lq = Lq; ap16.Lk = Lq; ap16.H = H; ap16.D = D; ap16.ldo = inner;
  const bool ok = ofoldFlash80::tryLaunch16(ap16);
  if (ok) lin80::gemmHalfOutRaw(oH, ow.h, updH, nqRows, inner, Cout);
  fr(qkvgH); fr(oH);
  return ok;
}

inline bool mhaHalf80AtomPreQuantI8ToHalf(const L& a, const int8_t* qI8, const float* qSc,
                                          const int8_t* kvI8, const float* kvSc,
                                          int B, int Lq, int Lk, int C, int H,
                                          ofoldFlash80::AttnP16 ap16, half* updH) {
  const Wp qw = a("query_projection/weight"), kw = a("key_projection/weight"),
           vw = a("value_projection/weight"), gw = a("gate_projection/weight"),
           ow = a("output_projection/weight");
  const int inner = a.dim("query_projection/weight", 0), D = inner / H, Cout = a.dim("output_projection/weight", 0);
  const size_t nqRows = (size_t)B * (size_t)Lq;
  const size_t nkRows = (size_t)B * (size_t)Lk;
  const half* wQG = lin80::getConcat2Half(qw.h, inner, gw.h, inner, C);
  const half* wKV = lin80::getConcat2Half(kw.h, inner, vw.h, inner, C);
  if (!wQG || !wKV) return false;
  half* qgH = tmp<half>(nqRows * (size_t)(2 * inner));
  half* kvH = tmp<half>(nkRows * (size_t)(2 * inner));
  if (!lin80::tryLinI8PreQuant<half>(qI8, qSc, wQG, qgH, nqRows, C, 2 * inner) ||
      !lin80::tryLinI8PreQuant<half>(kvI8, kvSc, wKV, kvH, nkRows, C, 2 * inner)) {
    fr(qgH); fr(kvH);
    return false;
  }
  half* oH = tmp<half>(nqRows * (size_t)inner);
  ap16.qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
  ap16.q = qgH; ap16.g = qgH + inner; ap16.k = kvH; ap16.v = kvH + inner;
  ap16.ldq = ap16.ldg = 2 * inner; ap16.ldk = ap16.ldv = 2 * inner;
  ap16.oH = oH; ap16.oF = nullptr;
  ap16.B = B; ap16.Lq = Lq; ap16.Lk = Lk; ap16.H = H; ap16.D = D; ap16.ldo = inner;
  const bool ok = ofoldFlash80::tryLaunch16(ap16);
  if (ok) lin80::gemmHalfOutRaw(oH, ow.h, updH, nqRows, inner, Cout);
  fr(qgH); fr(kvH); fr(oH);
  return ok;
}
#endif
#endif  // PF80_HAS_LIN_I8 && LF_OFOLD_FLASH80_V2
#endif  // LF_OFOLD_PAIRFUSE80_I8

}  // namespace pairfuse80_diff
#endif  // LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8

}  // namespace ofo
#undef PF80_HAS_LIN_I8
#endif
