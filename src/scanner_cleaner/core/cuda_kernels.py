"""CUDA C sources for the GPU pipeline, compiled lazily through CuPy.

Each kernel reproduces the arithmetic of the OpenCV 5.x CPU routine it
replaces (operation order, FMA usage, rounding) so GPU output is bit-identical.
Explicit ``__f*_rn`` / ``__d*_rn`` intrinsics prevent the CUDA compiler from
contracting multiply-adds into FMAs where OpenCV does not use them.
"""
from __future__ import annotations

import threading
from typing import Any

STATS_SEGMENT = 32  # Pixels per thread in label_stats; larger means fewer atomics.

SOURCE = r"""
#define STATS_SEGMENT %(segment)d
extern "C" {

// Deskew search: OpenCV warpAffine INTER_NEAREST (double coordinates, round half
// to even, BORDER_CONSTANT=0); counts non-zero pixels per row in [left, right).
// Grid: (rows, angles); one block cooperates on one row of one angle.
__global__ void row_profile(const unsigned char* src, const double* matrices, int* counts,
                            int width, int height, int left, int right) {
    const int row = blockIdx.x, angle = blockIdx.y;
    const double* m = matrices + angle * 6;
    const double y = (double)row;
    int local = 0;
    for (int col = left + threadIdx.x; col < right; col += blockDim.x) {
        const double x = (double)col;
        const int sx = __double2int_rn(__dadd_rn(__dadd_rn(__dmul_rn(m[0], x), __dmul_rn(m[1], y)), m[2]));
        const int sy = __double2int_rn(__dadd_rn(__dadd_rn(__dmul_rn(m[3], x), __dmul_rn(m[4], y)), m[5]));
        if (sx >= 0 && sx < width && sy >= 0 && sy < height && src[sy * width + sx]) ++local;
    }
    __shared__ int total;
    if (threadIdx.x == 0) total = 0;
    __syncthreads();
    if (local) atomicAdd(&total, local);
    __syncthreads();
    if (threadIdx.x == 0) counts[angle * height + row] = total;
}

// OpenCV 5.x warpAffine INTER_CUBIC (A=-0.75) for 8-bit, 1 channel, constant border.
// m holds the inverse (dst->src) map as float32, like OpenCV's genericWarp.
__device__ __forceinline__ void cubic_weights(float a, float w[4]) {
    const float A = -0.75f;
    const float a2 = __fmul_rn(a, a), b = __fsub_rn(1.f, a), b2 = __fmul_rn(b, b);
    w[0] = __fmul_rn(A, __fmul_rn(a, b2));
    w[3] = __fmul_rn(A, __fmul_rn(a2, b));
    w[1] = __fmaf_rn(a2, __fmaf_rn(A + 2.f, a, -(A + 3.f)), 1.f);
    w[2] = __fsub_rn(__fsub_rn(__fsub_rn(1.f, w[0]), w[1]), w[3]);
}

__global__ void warp_cubic(const unsigned char* src, unsigned char* dst, const float* m,
                           int width, int height, int border) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float mx = __fadd_rn(__fmul_rn((float)y, m[1]), m[2]);
    const float my = __fadd_rn(__fmul_rn((float)y, m[4]), m[5]);
    float sx = __fadd_rn(mx, __fmul_rn(m[0], (float)x));
    float sy = __fadd_rn(my, __fmul_rn(m[3], (float)x));
    const float bigw = (float)max(width, 16), bigh = (float)max(height, 16);
    sx = fminf(fmaxf(sx, -bigw), 2.f * bigw);
    sy = fminf(fmaxf(sy, -bigh), 2.f * bigh);
    const int ix = (int)floorf(sx), iy = (int)floorf(sy);
    float wx[4], wy[4];
    cubic_weights(__fsub_rn(sx, (float)ix), wx);
    cubic_weights(__fsub_rn(sy, (float)iy), wy);
    float acc = 0.f;
    for (int i = 0; i < 4; ++i) {
        const int yy = iy - 1 + i;
        float v[4];
        for (int j = 0; j < 4; ++j) {
            const int xx = ix - 1 + j;
            v[j] = (yy >= 0 && yy < height && xx >= 0 && xx < width) ? (float)src[yy * width + xx] : (float)border;
        }
        float s = __fmaf_rn(v[1], wx[1], __fmul_rn(v[0], wx[0]));
        s = __fmaf_rn(v[2], wx[2], s);
        s = __fmaf_rn(v[3], wx[3], s);
        acc = __fmaf_rn(s, wy[i], acc);
    }
    dst[y * width + x] = (unsigned char)min(max(__float2int_rn(acc), 0), 255);
}

// OpenCV INTER_AREA (non-integer factor, 8-bit -> float accumulate -> round).
// Tap tables are CSR-style: taps of output column dx are [xs[dx], xs[dx+1]).
__global__ void resize_area(const unsigned char* src, unsigned char* dst, int sw, int dw, int dh,
                            const int* xs, const int* xi, const float* xa,
                            const int* ys, const int* yi, const float* ya) {
    const int dx = blockIdx.x * blockDim.x + threadIdx.x;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dw || dy >= dh) return;
    float sum = 0.f;
    for (int j = ys[dy]; j < ys[dy + 1]; ++j) {
        const unsigned char* row = src + (size_t)yi[j] * sw;
        float buf = 0.f;
        for (int k = xs[dx]; k < xs[dx + 1]; ++k) buf = __fadd_rn(buf, __fmul_rn((float)row[xi[k]], xa[k]));
        sum = __fadd_rn(sum, __fmul_rn(ya[j], buf));
    }
    dst[dy * dw + dx] = (unsigned char)min(max(__float2int_rn(sum), 0), 255);
}

// OpenCV INTER_LINEAR for 8-bit: 11-bit fixed-point taps, VResizeLinear rounding.
__global__ void resize_linear(const unsigned char* src, unsigned char* dst, int sw, int sh, int dw, int dh,
                              const int* xo, const int* xa0, const int* xa1,
                              const int* yo, const int* yb0, const int* yb1) {
    const int dx = blockIdx.x * blockDim.x + threadIdx.x;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dw || dy >= dh) return;
    const int x0 = xo[dx], x1 = min(x0 + 1, sw - 1);
    const int r0 = min(max(yo[dy], 0), sh - 1), r1 = min(max(yo[dy] + 1, 0), sh - 1);
    const int h0 = src[r0 * sw + x0] * xa0[dx] + src[r0 * sw + x1] * xa1[dx];
    const int h1 = src[r1 * sw + x0] * xa0[dx] + src[r1 * sw + x1] * xa1[dx];
    const int v = ((yb0[dy] * (h0 >> 4)) >> 16) + ((yb1[dy] * (h1 >> 4)) >> 16);
    dst[dy * dw + dx] = (unsigned char)min(max((v + 2) >> 2, 0), 255);
}

// Per-label bounding box and area (labels > 0); matches cv2.connectedComponentsWithStats
// for every foreground label. Each thread scans a STATS_SEGMENT-pixel row segment and
// merges same-label runs before its atomics, avoiding contention on large components.
__device__ __forceinline__ void flush_run(int label, int start, int end, int y, int count,
                                          int* left, int* top, int* right, int* bottom, int* area) {
    if (label <= 0) return;
    atomicMin(left + label, start);
    atomicMin(top + label, y);
    atomicMax(right + label, end);
    atomicMax(bottom + label, y);
    atomicAdd(area + label, count);
}

__global__ void label_stats(const int* labels, int width, int height,
                            int* left, int* top, int* right, int* bottom, int* area) {
    const int segment = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int x0 = segment * STATS_SEGMENT;
    if (x0 >= width || y >= height) return;
    const int x1 = min(x0 + STATS_SEGMENT, width);
    const int* row = labels + (size_t)y * width;
    int label = row[x0], start = x0, count = 1;
    for (int x = x0 + 1; x < x1; ++x) {
        const int value = row[x];
        if (value == label) { ++count; continue; }
        flush_run(label, start, x - 1, y, count, left, top, right, bottom, area);
        label = value; start = x; count = 1;
    }
    flush_run(label, start, x1 - 1, y, count, left, top, right, bottom, area);
}

}  // extern "C"
""" % {"segment": STATS_SEGMENT}

KERNEL_NAMES = ("row_profile", "warp_cubic", "resize_area", "resize_linear", "label_stats")

_lock = threading.Lock()
_module: Any = None


def get(name: str) -> Any:
    """Return the compiled CuPy kernel ``name`` (compiles the module once)."""
    global _module
    with _lock:
        if _module is None:
            import cupy as cp
            _module = cp.RawModule(code=SOURCE)
        return _module.get_function(name)
