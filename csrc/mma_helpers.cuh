#pragma once

#ifndef MMA_HELPERS_CUH
#define MMA_HELPERS_CUH

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

__device__ __forceinline__
void ldmatrix_x2(uint32_t* frag, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 "
        "{%0, %1}, [%2];\n"
        : "=r"(frag[0]), "=r"(frag[1])
        : "r"(addr)
    );
}

__device__ __forceinline__
void ldmatrix_x4(uint32_t* frag, uint32_t smem_int_ptr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
        : "r"(smem_int_ptr)
    );
}

__device__ __forceinline__
void ldmatrix_x2_trans(uint32_t* frag, uint32_t smem_int_ptr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(frag[0]), "=r"(frag[1])
        : "r"(smem_int_ptr)
    );
}

__device__ __forceinline__
void ldmatrix_x4_trans(uint32_t (&frag)[4], uint32_t smem_int_ptr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
        : "r"(smem_int_ptr)
    );
}


__device__ __forceinline__
uint32_t pack_float2_to_half2_u32(float x, float y) {
    __half2 h2 = __floats2half2_rn(x, y);
    return *reinterpret_cast<uint32_t*>(&h2);
}

// A tightly packed tile permutes the eight 16-byte chunks in each
// 64-column group. Padded tiles use linear addressing.
template<int D, int STRIDE>
__device__ __forceinline__ int tile_column(int row, int col) {
    static_assert(STRIDE != D || D % 64 == 0, "swizzle requires full 64-column groups");
    return STRIDE == D ? col ^ ((row & 7) * 8) : col;
}

template<int Rows, int D, int STRIDE>
__device__ __forceinline__ void load_tile_full(
    const __half* __restrict__ g,
    uint32_t smem,
    int tid,
    int tile
) {
    // Each thread copies one 16-byte (8 half) chunk per pass. The previous
    // mapping required D/8 to divide 128 and rejected valid dimensions such
    // as 80, 96, 160, 192 and 224.
    static_assert(D > 0 && D % 8 == 0, "D must be a positive multiple of 8");
    static_assert(STRIDE >= D, "STRIDE must be >= D");

    constexpr int CHUNKS_PER_ROW = D / 8;
    constexpr int TOTAL_CHUNKS = Rows * CHUNKS_PER_ROW;
    constexpr int PASSES = (TOTAL_CHUNKS + 127) / 128;

    // Increment the chunk coordinates instead of dividing on every pass.
    constexpr int ROW_STEP  = 128 / CHUNKS_PER_ROW;
    constexpr int COL_CARRY = (128 % CHUNKS_PER_ROW) * 8;

    int r = tid / CHUNKS_PER_ROW;
    int c = (tid % CHUNKS_PER_ROW) * 8;

    #pragma unroll
    for (int j = 0; j < PASSES; ++j) {
        const int chunk = tid + j * 128;
        if (chunk < TOTAL_CHUNKS) {
            const __half* src =
                g + (static_cast<size_t>(tile) * Rows + r) * D + c;
            const uint32_t dst = smem + static_cast<uint32_t>(
                (r * STRIDE + tile_column<D, STRIDE>(r, c)) * sizeof(__half));
            asm volatile(
                "cp.async.ca.shared.global [%0], [%1], 16;\n"
                :
                : "r"(dst), "l"(src)
                : "memory"
            );
        }
        if (j + 1 < PASSES) {
            r += ROW_STEP;
            c += COL_CARRY;
            if (c >= D) { c -= D; ++r; }
        }
    }
}
#endif // MMA_HELPERS_CUH
