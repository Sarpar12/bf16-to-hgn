// CUDA HT/I4R/Q4C-P encoders and independent verification decode/unrotation.
// The CPU implementations remain the references; this file never calls them.
//
// Selection below is an independent implementation of the observable
// libstdc++ nth_element permutation, not merely its selected set. libstdc++
// 12 and 16 are the build candidates; tests/cuda_selection.cu qualifies the
// installed version against complete device permutations. Changing either
// selection algorithm requires renewed byte-equivalence qualification.
// libc++ and parallel-mode libstdc++ are not interchangeable. CPU/GPU encoding
// requires separate IEEE operations: --fmad=false --ftz=false for CUDA, and
// -ffp-contract=off without fast math for the host compiler.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <new>

#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

#if !defined(__CUDACC__)
#error "The HT CUDA encoder requires nvcc"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
#error "The HT CUDA encoder requires compute capability 6.0 or newer"
#endif
#if !defined(_GLIBCXX_RELEASE) || (_GLIBCXX_RELEASE != 12 && _GLIBCXX_RELEASE != 16) || defined(_GLIBCXX_PARALLEL)
#error "The HT CUDA encoder requires ordinary libstdc++ 12 or 16 selection semantics"
#endif
#if defined(__FAST_MATH__) || defined(__USE_FAST_MATH__)
#error "The HT CUDA encoder cannot preserve CPU bytes with fast math enabled"
#endif
#if defined(__CUDA_FTZ) && __CUDA_FTZ
#error "The HT CUDA encoder requires --ftz=false"
#endif
#if defined(__CUDA_FMAD) && __CUDA_FMAD
#error "The HT CUDA encoder requires --fmad=false"
#endif

namespace {
constexpr int kStates = 65536;
constexpr int kLength = 256;
constexpr int kMinHtBits = 2;
constexpr int kMaxHtBits = 5;
constexpr bool is_ht_width(int bits) { return bits >= kMinHtBits && bits <= kMaxHtBits; }
constexpr int kMaxBeam = 256;
constexpr int kThreads = 256;
// Tiles per launch. Blocks are persistent: the grid is bounded by co-resident
// blocks and workspace slots, not by this batch, so a band is one launch.
constexpr int kBatch = 16384;
constexpr size_t kWorkspaceBytes = 128u * 1024u * 1024u;
constexpr uint16_t kMissing = 0xffff;

struct Path {
    uint16_t parent;
    uint16_t state;
    float cost;
};
// Only pass one records a trace: at most 256 parents and 32 symbols.
struct Trace {
    uint16_t packed;
    __device__ Trace(uint16_t parent, uint16_t symbol)
        : packed(uint16_t(parent | (symbol << 8))) {}
    __device__ int parent() const { return packed & 255; }
    __device__ uint8_t symbol() const { return uint8_t(packed >> 8); }
};
static_assert(kMaxBeam <= 256 && kMaxHtBits <= 8);
struct TileStatus {
    int code;
    int pass;
    int step;
};
struct TileWorkspace {
    Path *expanded;
    Path *candidates;
    Path *previous; // The prior step's candidates, kept for exact tie replay.
    uint16_t *wrong_left;
    uint16_t *wrong_right;
    Trace *trace;
};
__host__ __device__ constexpr size_t tile_workspace_bytes(int bits, int beam) {
    return size_t(kStates >> bits) * (3 * sizeof(Path) + 2 * sizeof(uint16_t))
        + size_t(kLength) * size_t(beam) * sizeof(Trace);
}
__device__ __forceinline__ TileWorkspace tile_workspace(uint8_t *bytes, int histories) {
    Path *expanded = reinterpret_cast<Path *>(bytes);
    Path *candidates = expanded + histories;
    Path *previous = candidates + histories;
    uint16_t *wrong_left = reinterpret_cast<uint16_t *>(previous + histories);
    uint16_t *wrong_right = wrong_left + histories;
    Trace *trace = reinterpret_cast<Trace *>(wrong_right + histories);
    return {expanded, candidates, previous, wrong_left, wrong_right, trace};
}
struct DeviceStorage {
    float codebook[kStates];
    float tiles[kBatch * kLength];
    uint8_t codes[kBatch * kLength];
    TileStatus status[kBatch];
    unsigned next_tile;
    alignas(Path) uint8_t workspace[kWorkspaceBytes];
};
static_assert(sizeof(Path) == 8 && sizeof(Trace) == 2);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
// One persistent allocation: 128 MiB arena plus codebook/I/O for kBatch tiles.
// Per-slot layout uses 28*histories + 512*beam bytes, all naturally aligned.
// Changing bits/beam only reinterprets this arena after the preceding sync.
static_assert(sizeof(DeviceStorage) == kStates * 4 + size_t(kBatch) * kLength * 5
              + size_t(kBatch) * sizeof(TileStatus) + sizeof(unsigned) + kWorkspaceBytes);
static_assert(kWorkspaceBytes / tile_workspace_bytes(3, kMaxBeam) >= 256);
// HT2 histories are larger (65536>>2); still need at least one concurrent tile slot.
static_assert(kWorkspaceBytes / tile_workspace_bytes(2, kMaxBeam) >= 1);
static_assert(sizeof(DeviceStorage) <= 150u * 1024u * 1024u);

// Decode uses two FP64 axis passes, with only 16 independent 128-point
// transforms in shared memory at once. The complete 128x128 block would require 128 KiB.
// Batch rectangles contain at most 256 such blocks, even for a single very
// wide band. Encoder and decoder allocations are independent and lazy.
constexpr int kDecodeBlocks = 256;
constexpr int kDecodeValues = kDecodeBlocks * 128 * 128;
struct DecodeStorage {
    float codebook[kStates];
    uint8_t payload[kDecodeValues]; // Paired HT5 reaches this limit before the output fills.
    uint16_t scales[kDecodeValues / 128];
    float su[kDecodeBlocks * 128];
    float sv[kDecodeBlocks * 128];
    double scratch[kDecodeValues];
    float output[kDecodeValues];
};
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
static_assert(sizeof(DecodeStorage) == 55115776);
static_assert(sizeof(DeviceStorage) + sizeof(DecodeStorage) <= 208u * 1024u * 1024u);

// Complete 128x128 blocks are independent in both the forward rotation and
// quantizer. Keep whole bands contiguous when they fit, splitting only widths
// greater than 32768. The source buffer becomes the rotated buffer after the
// row pass; no whole-request allocation or second f32 plane is needed.
constexpr int kI4rBlocks = 256;
constexpr int kI4rValues = kI4rBlocks * 128 * 128;
constexpr int kI4rThreads = 128;
constexpr int kI4rGroups = kI4rThreads / 8;
struct I4rStatus {
    // Separate words: quantizer blocks read the completed rotation status
    // while other quantizer blocks may atomically report a bad half scale.
    unsigned rotation_overflow;
    unsigned scale_overflow;
};
struct I4rStorage {
    float values[kI4rValues];
    double scratch[kI4rValues];
    float su[kI4rBlocks * 128];
    float sv[kI4rBlocks * 128];
    uint8_t codes[kI4rValues / 2];
    uint8_t scales[kI4rValues / 64];
    I4rStatus status;
};
static_assert(sizeof(I4rStorage) == 52756488);
static_assert(sizeof(DeviceStorage) + sizeof(DecodeStorage) + sizeof(I4rStorage)
              <= 272u * 1024u * 1024u);

// Q4C-P groups of 32 values are independent; batches are flat group runs,
// never rows, so arbitrarily wide or short matrices need no strided copies.
// The host scatters compact half scales into its padded scale rows.
constexpr int kQ4Group = 32;
constexpr int kQ4Groups = 1 << 18;
constexpr int kQ4Threads = 128;
constexpr int kQ4Candidates = 5;
constexpr int kQ4ScaleOverflow = -6;
struct Q4Params {
    float codebook[16];
    float midpoints[15];
    float cmax;
};
struct Q4Storage {
    float values[kQ4Groups * kQ4Group];
    uint8_t codes[kQ4Groups * kQ4Group / 2];
    uint16_t scales[kQ4Groups];
    unsigned scale_overflow;
};
static_assert(kQ4Groups % kQ4Threads == 0);
static_assert(sizeof(Q4Storage) <= 38u * 1024u * 1024u);

__device__ __forceinline__ float decode_half(uint16_t bits) {
    const unsigned sign = unsigned(bits & 0x8000) << 16;
    const unsigned exponent = (bits >> 10) & 31;
    const unsigned fraction = bits & 1023;
    if (exponent == 0) {
        // Integer conversion and this power-of-two multiplication are exact,
        // including half subnormals. Restore the sign even when fraction=0.
        return __uint_as_float(sign | __float_as_uint(float(fraction) * 0x1p-24f));
    }
    return __uint_as_float(sign | ((exponent == 31 ? 255 : exponent + 112) << 23)
                           | (fraction << 13));
}

__device__ __forceinline__ uint32_t decode_word(const uint8_t *bytes) {
    return uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8)
        | (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24);
}

// Each pair has exactly one owner. Complete all pairs at a level before
// reading the next: both CPU references use this same FP64 butterfly order.
template<int Stride>
__device__ __forceinline__ void decode_axis(double *values) {
    __syncthreads();
    for (int step = 1; step < 128; step *= 2) {
        for (int pair = int(threadIdx.x); pair < 16 * 64; pair += kThreads) {
            const int lane = pair % 64;
            const int first = (pair / 64) * Stride + (lane / step) * (2 * step) + lane % step;
            const double a = values[first];
            const double b = values[first + step];
            values[first] = a + b;
            values[first + step] = a - b;
        }
        __syncthreads();
    }
}

template<int Bits>
__global__ __launch_bounds__(kThreads) void decode_row_axis(
    DecodeStorage *storage, int cols, int row_tiles, int tile_offset) {
    __shared__ double values[16 * 128];
    const int row_base = int(blockIdx.y) * 16;
    const int col_base = int(blockIdx.x) * 128;
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 128;
        const int col = col_base + index % 128;
        if constexpr (Bits == 0) {
            const uint8_t packed = storage->payload[(row * cols + col) / 2];
            const unsigned code = (packed >> (4 * (col % 2))) & 15;
            const float scale = decode_half(storage->scales[row * (cols / 128) + col / 128]);
            // Preserve the CPU's f32 multiply, notably the sign of zero.
            values[index] = double((float(code) - 8.0f) * scale);
        } else {
            // Independent verifier mapping: address the circular 16-bit state
            // directly, rather than using the encoder's symbol decoder.
            // A negative offset requests both projections in gate/up order.
            const int band = tile_offset < 0 ? row / 256 : row / 128;
            const int offset = tile_offset < 0 ? (row / 128 % 2) * 8 : tile_offset;
            const int tile = (band * (cols / 16) + col / 16) * row_tiles
                + (row % 128) / 16 + offset;
            const int value = (col % 16 / 8) * 128 + (row % 16) * 8 + col % 8;
            const int start = (Bits * (value + 1) + 256 * Bits - 16) % (256 * Bits);
            const int word = start / 32;
            const int next = (word + 1) % (8 * Bits);
            const uint8_t *bytes = storage->payload + tile * (32 * Bits);
            const uint32_t first = decode_word(bytes + 4 * word);
            const uint32_t second = decode_word(bytes + 4 * next);
            const uint16_t state = uint16_t(((uint64_t(first) << 32) | second)
                                            >> (48 - start % 32));
            values[index] = double(storage->codebook[state]);
        }
    }
    decode_axis<128>(values);
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 128;
        const int col = col_base + index % 128;
        storage->scratch[row * cols + col] = values[index];
    }
}

__global__ __launch_bounds__(kThreads) void decode_column_axis(
    DecodeStorage *storage, int cols, int per_band_su) {
    // Padding keeps the transpose from mapping all 16 columns to one shared memory bank.
    __shared__ double values[16 * 129];
    const int row_base = int(blockIdx.y) * 128;
    const int col_base = int(blockIdx.x) * 16;
    // Coalesced global accesses, transposed shared memory: the independent transforms
    // now run down rows, only after the complete column-coordinate pass.
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 16;
        const int col = col_base + index % 16;
        values[(index % 16) * 129 + index / 16] = storage->scratch[row * cols + col];
    }
    decode_axis<129>(values);
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 16;
        const int col = col_base + index % 16;
        const double value = values[(index % 16) * 129 + index / 16];
        const int su_index = (per_band_su ? (row / 128) * cols : 0) + col;
        // /128 is an exact power-of-two scaling. Keep the two following
        // multiplies separate and ordered; build.rs disables FP contraction
        // and preserves f32 denormals, including the final narrowing cast.
        storage->output[row * cols + col] = float(value * 0x1p-7
            * double(storage->sv[row]) * double(storage->su[su_index]));
    }
}

__global__ __launch_bounds__(kThreads) void i4r_forward_rows(I4rStorage *storage, int cols) {
    __shared__ double values[16 * 128];
    const int row_base = int(blockIdx.y) * 16;
    const int col_base = int(blockIdx.x) * 128;
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 128;
        const int col = col_base + index % 128;
        // Rust validates finite source values and +/-1 signs. Preserve the
        // CPU's divide-then-multiply order, including signed zero.
        values[index] = __dmul_rn(__ddiv_rn(double(storage->values[row * cols + col]),
                                          double(storage->sv[row])), double(storage->su[col]));
    }
    decode_axis<128>(values);
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 128;
        const int col = col_base + index % 128;
        storage->scratch[row * cols + col] = values[index];
    }
}

__global__ __launch_bounds__(kThreads) void i4r_forward_columns(I4rStorage *storage, int cols) {
    __shared__ double values[16 * 129];
    const int row_base = int(blockIdx.y) * 128;
    const int col_base = int(blockIdx.x) * 16;
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 16;
        const int col = col_base + index % 16;
        values[(index % 16) * 129 + index / 16] = storage->scratch[row * cols + col];
    }
    decode_axis<129>(values);
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 16;
        const int col = col_base + index % 16;
        // The two ordered FP64 axes precede the sole normalization/narrowing.
        const float value = __double2float_rn(
            __dmul_rn(values[(index % 16) * 129 + index / 16], 0x1p-7));
        if ((__float_as_uint(value) & 0x7fffffffU) >= 0x7f800000U)
            atomicExch(&storage->status.rotation_overflow, 1u);
        storage->values[row * cols + col] = value;
    }
}

// HT forward rotation, the CPU rotate_into order: (value / sv) * su in FP64,
// the two ordered butterfly axes, one exact /128 and f32 narrowing. A zero
// row scale yields +0 and requires a zero source; any violation, nonfinite
// result or |value| > 1e17 only raises a flag. The host then reruns the CPU
// path, which reports the exact first error.
__global__ __launch_bounds__(kThreads) void ht_forward_rows(I4rStorage *storage, int cols) {
    __shared__ double values[16 * 128];
    const int row_base = int(blockIdx.y) * 16;
    const int col_base = int(blockIdx.x) * 128;
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 128;
        const int col = col_base + index % 128;
        const float value = storage->values[row * cols + col];
        const float scale = storage->sv[row];
        double rotated = 0.0;
        if (scale == 0.0f) {
            if (value != 0.0f) atomicExch(&storage->status.rotation_overflow, 1u);
        } else {
            rotated = __dmul_rn(__ddiv_rn(double(value), double(scale)), double(storage->su[col]));
        }
        values[index] = rotated;
    }
    decode_axis<128>(values);
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 128;
        const int col = col_base + index % 128;
        storage->scratch[row * cols + col] = values[index];
    }
}

// Writes the rectangle's rotated values straight into trellis tile order.
// row_offset/col_offset place the rectangle within the full call.
__global__ __launch_bounds__(kThreads) void ht_forward_columns(
    I4rStorage *storage, float *tiles, int cols, int row_offset, int col_offset, int full_cols,
    int row_tiles, int tile_offset) {
    __shared__ double values[16 * 129];
    const int row_base = int(blockIdx.y) * 128;
    const int col_base = int(blockIdx.x) * 16;
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_base + index / 16;
        const int col = col_base + index % 16;
        values[(index % 16) * 129 + index / 16] = storage->scratch[row * cols + col];
    }
    decode_axis<129>(values);
    for (int index = int(threadIdx.x); index < 16 * 128; index += kThreads) {
        const int row = row_offset + row_base + index / 16;
        const int col = col_offset + col_base + index % 16;
        const float value = __double2float_rn(
            __dmul_rn(values[(index % 16) * 129 + index / 16], 0x1p-7));
        const unsigned magnitude = __float_as_uint(value) & 0x7fffffffU;
        if (magnitude >= 0x7f800000U || __uint_as_float(magnitude) > 1.0e17f)
            atomicExch(&storage->status.rotation_overflow, 1u);
        const int tile = ((row / 128) * (full_cols / 16) + col / 16) * row_tiles
            + (row % 128) / 16 + tile_offset;
        tiles[size_t(tile) * kLength + (col % 16 / 8) * 128 + (row % 16) * 8 + col % 8] = value;
    }
}

__device__ __forceinline__ int i4r_round_code(float value, float divisor) {
    const float quotient = __fdiv_rn(value, divisor);
    const float clamped = fminf(fmaxf(quotient, -8.0f), 7.0f);
    // Identical to round_small_code: one binary32 RNE addition, then an exact
    // integer conversion/subtraction. Never round the division in FP64.
    return __float2int_rz(__fadd_rn(clamped, 12582912.0f)) - 12582912;
}

__global__ __launch_bounds__(kI4rThreads) void i4r_quantize(I4rStorage *storage) {
    // The preceding column kernel has finished on this stream. Reject its
    // nonfinite result before any extreme selection, division or error sum.
    if (storage->status.rotation_overflow) return;
    __shared__ float values[kI4rGroups * 128];
    __shared__ double errors[kI4rGroups][8];
    __shared__ uint16_t halves[kI4rGroups][8], selected[kI4rGroups];
    const int thread = int(threadIdx.x);
    const int local = thread / 8;
    const int lane = thread % 8;
    const int group = int(blockIdx.x) * kI4rGroups + local;
    // Every rectangle contains complete 128x128 blocks, so its group count
    // is a multiple of 128 and no partially active warp/block is possible.
    for (int index = thread; index < kI4rGroups * 128; index += kI4rThreads)
        values[index] = storage->values[int(blockIdx.x) * kI4rGroups * 128 + index];
    __syncthreads();

    float extreme = values[local * 128 + lane];
    int position = lane;
    for (int index = lane + 8; index < 128; index += 8) {
        const float value = values[local * 128 + index];
        if (fabsf(value) > fabsf(extreme)) {
            extreme = value;
            position = index;
        }
    }
    for (int delta = 4; delta != 0; delta /= 2) {
        const float value = __shfl_down_sync(0xffffffffu, extreme, delta, 8);
        const int index = __shfl_down_sync(0xffffffffu, position, delta, 8);
        // Equal magnitudes keep the first source position, not the lowest
        // lane. Its sign (even -0) defines all six candidate half scales.
        if (lane + delta < 8 && (fabsf(value) > fabsf(extreme)
            || (fabsf(value) == fabsf(extreme) && index < position))) {
            extreme = value;
            position = index;
        }
    }
    extreme = __shfl_sync(0xffffffffu, extreme, 0, 8);
    uint16_t half_bits = 0;
    if (lane < 6) {
        const float multipliers[6] = {1.0f, 0.97f, 0.94f, 0.91f, 0.88f, 0.85f};
        const float scale = __fmul_rn(__fdiv_rn(-extreme, 8.0f), multipliers[lane]);
        half_bits = __half_as_ushort(__float2half_rn(scale));
    }
    const unsigned invalid = __ballot_sync(0xffffffffu, (half_bits & 0x7c00) == 0x7c00);
    const unsigned group_mask = 0xffu << ((thread % 32 / 8) * 8);
    const bool invalid_group = (invalid & group_mask) != 0;
    if (invalid_group && lane == 0) atomicExch(&storage->status.scale_overflow, 1u);

    double error = 0.0;
    if (lane < 6 && !invalid_group) {
        const float scale = decode_half(half_bits);
        const float divisor = scale == 0.0f ? 1.0f : scale;
        // Parallel candidates/groups, never parallel elements of this sum:
        // the CPU's sequential FP64 rounding controls strict first-win ties.
        #pragma unroll 1
        for (int index = 0; index < 128; ++index) {
            const float value = values[local * 128 + index];
            const int code = i4r_round_code(value, divisor);
            const double delta = __dsub_rn(__dmul_rn(double(code), double(scale)), double(value));
            error = __dadd_rn(error, __dmul_rn(delta, delta));
        }
    }
    errors[local][lane] = error;
    halves[local][lane] = half_bits;
    __syncthreads();
    if (lane == 0 && !invalid_group) {
        int best = 0;
        for (int candidate = 1; candidate < 6; ++candidate)
            if (errors[local][candidate] < errors[local][best]) best = candidate;
        selected[local] = halves[local][best];
        storage->scales[group * 2] = uint8_t(selected[local]);
        storage->scales[group * 2 + 1] = uint8_t(selected[local] >> 8);
    }
    __syncthreads();
    if (!invalid_group) {
        const float scale = decode_half(selected[local]);
        const float divisor = scale == 0.0f ? 1.0f : scale;
        for (int index = lane; index < 64; index += 8) {
            const int first = i4r_round_code(values[local * 128 + 2 * index], divisor) + 8;
            const int second = i4r_round_code(values[local * 128 + 2 * index + 1], divisor) + 8;
            storage->codes[group * 64 + index] = uint8_t(first | (second << 4));
        }
    }
}

__device__ __forceinline__ int q4_code(float normalized, const Q4Params &params) {
    // CPU partition_point over nondecreasing midpoints: the count of
    // midpoints strictly below the value, so exact ties select the lower level.
    int code = 0;
    #pragma unroll
    for (int index = 0; index < 15; ++index) code += params.midpoints[index] < normalized;
    return code;
}

// One thread owns one 32-value group. The five candidate scales and each
// candidate's FP64 error sum stay sequential, matching the CPU's rounding
// order and its strict first-win comparison.
__global__ __launch_bounds__(kQ4Threads) void q4_quantize(Q4Storage *storage, Q4Params params,
                                                         int groups) {
    // Stride 33 removes the 32-way bank conflict of per-thread group rows.
    __shared__ float values[kQ4Threads * (kQ4Group + 1)];
    const int thread = int(threadIdx.x);
    const int base = int(blockIdx.x) * kQ4Threads;
    const int active = groups - base < kQ4Threads ? groups - base : kQ4Threads;
    for (int index = thread; index < active * kQ4Group; index += kQ4Threads)
        values[(index / kQ4Group) * (kQ4Group + 1) + index % kQ4Group]
            = storage->values[size_t(base) * kQ4Group + index];
    __syncthreads();
    if (thread >= active) return;
    const float *group = values + thread * (kQ4Group + 1);
    float absmax = 0.0f;
    for (int index = 0; index < kQ4Group; ++index) absmax = fmaxf(absmax, fabsf(group[index]));
    const float multipliers[kQ4Candidates] = {1.0f, 0.95f, 0.9f, 0.85f, 0.8f};
    const float ratio = __fdiv_rn(absmax, params.cmax);
    double best_error = CUDART_INF;
    uint16_t best_half = 0;
    for (int candidate = 0; candidate < kQ4Candidates; ++candidate) {
        const uint16_t half_bits = __half_as_ushort(__float2half_rn(__fmul_rn(ratio, multipliers[candidate])));
        if ((half_bits & 0x7c00) == 0x7c00) {
            // The host reruns the CPU encoder for its exact first-group error.
            atomicExch(&storage->scale_overflow, 1u);
            return;
        }
        const float scale = decode_half(half_bits);
        const float divisor = scale == 0.0f ? 1.0f : scale;
        double error = 0.0;
        #pragma unroll 1
        for (int index = 0; index < kQ4Group; ++index) {
            const float value = group[index];
            const int code = q4_code(__fdiv_rn(value, divisor), params);
            const double delta = __dsub_rn(__dmul_rn(double(params.codebook[code]), double(scale)),
                                           double(value));
            error = __dadd_rn(error, __dmul_rn(delta, delta));
        }
        if (error < best_error) {
            best_error = error;
            best_half = half_bits;
        }
    }
    const float scale = decode_half(best_half);
    const float divisor = scale == 0.0f ? 1.0f : scale;
    const size_t group_index = size_t(base) + size_t(thread);
    alignas(16) uint8_t packed[kQ4Group / 2];
    for (int index = 0; index < kQ4Group / 2; ++index) {
        const int first = q4_code(__fdiv_rn(group[2 * index], divisor), params);
        const int second = q4_code(__fdiv_rn(group[2 * index + 1], divisor), params);
        packed[index] = uint8_t(first | (second << 4));
    }
    *reinterpret_cast<uint4 *>(storage->codes + group_index * (kQ4Group / 2))
        = *reinterpret_cast<const uint4 *>(packed);
    storage->scales[group_index] = best_half;
}

// Introselect ranges at most this long finish on one warp in shared memory.
constexpr int kWarpSelect = 256;
struct WarpSelect {
    Path values[kWarpSelect];
    uint16_t wrong_left[kWarpSelect];
    uint16_t wrong_right[kWarpSelect];
};

template<int Bits> struct BlockState {
    static constexpr int histories = kStates >> Bits;
    static constexpr int groups = histories >> Bits;
    Path active[kMaxBeam];
    // HT4/5: one bit per high state, indexed by the remaining low bits.
    // HT2/3 have too many groups for a direct history-to-active map.
    unsigned head[groups];
    uint8_t parent_index[Bits >= 4 ? histories : 1];
    uint16_t next[Bits >= 4 ? 1 : kMaxBeam];
    uint16_t ordered_groups[Bits >= 4 ? 1 : groups];
    unsigned touched[Bits >= 4 ? 1 : (groups + 31) / 32];
    unsigned warp_sums[kThreads / 32];
    // These phases never overlap. Read survivors into registers before
    // replay reuses the same memory for exact selection.
    union {
        WarpSelect select;
        unsigned histogram[2][256];
        Path survivors[kMaxBeam];
        uint8_t symbols[kLength];
    };
    uint16_t exact_rank[kMaxBeam];
    unsigned tile;
    unsigned cost_or;
    unsigned cost_and;
    int digit;
    int rank;
    int stop;
    unsigned bin_size;
    int end;
    int count;
    int boundary;
    // HT4 has twice as many histories as HT5. Snapshot only the live beam
    // and reuse the discarded winner plane as its reverse map during replay.
    uint16_t winner[Bits >= 4 ? histories : 1];
    float saved_cost[Bits == 4 ? kMaxBeam : Bits == 5 ? histories : 1];
    uint16_t saved_state[Bits == 4 ? kMaxBeam : 1];
    int saved_count;
    unsigned saved_head[Bits >= 4 ? groups : 1];
    int saved_mask, saved_value;
};
static_assert(sizeof(BlockState<3>) <= 14u * 1024u);
static_assert(sizeof(BlockState<4>) <= 24u * 1024u);
static_assert(sizeof(BlockState<5>) <= 24u * 1024u);

__device__ __forceinline__ uint64_t key(const Path &p) {
    // Finite squared-error costs are nonnegative. Masking the sign treats
    // both signed zeros alike, just like the CPU comparator.
    return (uint64_t(__float_as_uint(p.cost) & 0x7fffffffU) << 16) | p.state;
}

__device__ __forceinline__ bool before(const Path &a, const Path &b) {
    return key(a) < key(b);
}

__device__ __forceinline__ bool finite_cost(float value) {
    return (__float_as_uint(value) & 0x7fffffffU) < 0x7f800000U;
}

__device__ __forceinline__ void exchange(Path *a, int left, int right) {
    const Path temporary = a[left];
    a[left] = a[right];
    a[right] = temporary;
}

struct Prefix {
    unsigned offset;
    unsigned total;
};

// Every lane participates. A third barrier protects the last reads of the
// shared sums from the next invocation, including callers with empty spans.
__device__ __forceinline__ Prefix prefix_sum(unsigned value, unsigned *sums) {
    const int lane = int(threadIdx.x) % warpSize;
    const int wave = int(threadIdx.x) / warpSize;
    const int waves = kThreads / warpSize;
    unsigned inclusive = value;
    for (int distance = 1; distance < warpSize; distance <<= 1) {
        const unsigned earlier = __shfl_up_sync(0xffffffffU, inclusive, distance, warpSize);
        if (lane >= distance) inclusive += earlier;
    }
    if (lane == warpSize - 1) sums[wave] = inclusive;
    __syncthreads();
    if (wave == 0) {
        unsigned wave_sum = lane < waves ? sums[lane] : 0;
        for (int distance = 1; distance < warpSize; distance <<= 1) {
            const unsigned earlier = __shfl_up_sync(0xffffffffU, wave_sum, distance, warpSize);
            if (lane >= distance) wave_sum += earlier;
        }
        if (lane < waves) sums[lane] = wave_sum;
    }
    __syncthreads();
    const Prefix result = {
        inclusive - value + (wave == 0 ? 0 : sums[wave - 1]),
        sums[waves - 1]
    };
    __syncthreads();
    return result;
}

// Leaf-first repair is intentional: an early-exit sift-down can leave a
// different heap permutation. Larger children move up to the leaf, then
// the saved value climbs only as far as this repair's original root.
__device__ void repair_heap(Path *a, int root, int size, Path saved) {
    int hole = root;
    while (2 * hole + 1 < size) {
        const int left = 2 * hole + 1;
        const int right = left + 1;
        int child = left;
        if (right < size && !before(a[right], a[left])) child = right;
        a[hole] = a[child];
        hole = child;
    }
    while (hole > root) {
        const int parent = (hole - 1) / 2;
        if (!before(a[parent], saved)) break;
        a[hole] = a[parent];
        hole = parent;
    }
    a[hole] = saved;
}

// Used only when introselect exhausts its 2*floor(log2(n)) partitions.
// Include nth itself in the heap, visit the remainder in increasing order,
// put each displaced root at that visit's position, and finally swap nth.
__device__ void heap_finish(Path *a, int first, int nth, int last) {
    Path *heap = a + first;
    const int size = nth - first + 1;
    if (size >= 2) {
        for (int root = (size - 2) / 2; root >= 0; --root) {
            const Path saved = heap[root];
            repair_heap(heap, root, size, saved);
        }
    }
    for (int position = nth + 1; position < last; ++position) {
        if (before(a[position], heap[0])) {
            const Path saved = a[position];
            a[position] = heap[0];
            repair_heap(heap, 0, size, saved);
        }
    }
    exchange(a, first, nth);
}

__device__ void insertion_finish(Path *a, int first, int last) {
    for (int position = first + 1; position < last; ++position) {
        const Path saved = a[position];
        int hole = position;
        while (hole > first && before(saved, a[hole - 1])) {
            a[hole] = a[hole - 1];
            --hole;
        }
        a[hole] = saved;
    }
}

__device__ __forceinline__ unsigned warp_inclusive_sum(unsigned value) {
    const int lane = int(threadIdx.x) % warpSize;
    for (int distance = 1; distance < warpSize; distance <<= 1) {
        const unsigned earlier = __shfl_up_sync(0xffffffffU, value, distance, warpSize);
        if (lane >= distance) value += earlier;
    }
    return value;
}

// The median-of-three pivot step shared by the block and warp phases.
// Indices are relative to the array passed in, so the same arithmetic gives
// the same choice on a shared copy of [first, last) rebased to zero.
__device__ __forceinline__ void place_median(Path *a, int first, int last) {
    int lower = first + 1;
    int middle = first + (last - first) / 2;
    int upper = last - 1;
    if (before(a[middle], a[lower])) {
        const int swap = lower; lower = middle; middle = swap;
    }
    if (before(a[upper], a[middle])) {
        const int swap = middle; middle = upper; upper = swap;
    }
    if (before(a[middle], a[lower])) {
        const int swap = lower; lower = middle; middle = swap;
    }
    exchange(a, first, middle);
}

// Warp 0 continues the identical introselect (same depth budget, pivots,
// Hoare pair swaps, heap fallback and insertion finish) on a shared-memory
// copy of a short range. Every index rule is translation invariant, so the
// rebased copy receives exactly the permutation the block phase would apply.
// Only __syncwarp is needed: no other warp touches the copy.
__device__ void warp_select(Path *a, int first, int last, int nth, int depth, WarpSelect &scratch) {
    const int lane = int(threadIdx.x) % warpSize;
    const int size = last - first;
    Path *values = scratch.values;
    for (int index = lane; index < size; index += warpSize) values[index] = a[first + index];
    __syncwarp();
    int low = 0;
    int high = size;
    const int target = nth - first;
    bool heap = false;
    while (high - low > 3) {
        if (depth == 0) {
            heap = true;
            break;
        }
        --depth;
        if (lane == 0) place_median(values, low, high);
        __syncwarp();
        const uint64_t pivot = key(values[low]);
        const int span = high - low - 1;
        const int begin = low + 1 + span * lane / warpSize;
        const int end = low + 1 + span * (lane + 1) / warpSize;
        unsigned less = 0;
        for (int position = begin; position < end; ++position)
            less += key(values[position]) < pivot;
        const int cut = low + 1 + int(__shfl_sync(0xffffffffU, warp_inclusive_sum(less), warpSize - 1));
        unsigned left_count = 0;
        unsigned right_count = 0;
        for (int position = begin; position < end; ++position) {
            const uint64_t candidate = key(values[position]);
            left_count += position < cut && candidate > pivot;
            right_count += position >= cut && candidate < pivot;
        }
        const unsigned packed = left_count | (right_count << 16);
        const unsigned inclusive = warp_inclusive_sum(packed);
        const unsigned total = __shfl_sync(0xffffffffU, inclusive, warpSize - 1);
        unsigned left_rank = (inclusive - packed) & 0xffffU;
        unsigned right_rank = (inclusive - packed) >> 16;
        const unsigned pairs = total & 0xffffU;
        const unsigned right_total = total >> 16;
        for (int position = begin; position < end; ++position) {
            const uint64_t candidate = key(values[position]);
            if (position < cut && candidate > pivot)
                scratch.wrong_left[left_rank++] = uint16_t(position);
            if (position >= cut && candidate < pivot)
                scratch.wrong_right[right_total - 1 - right_rank++] = uint16_t(position);
        }
        __syncwarp();
        for (unsigned pair = unsigned(lane); pair < pairs; pair += warpSize)
            exchange(values, scratch.wrong_left[pair], scratch.wrong_right[pair]);
        __syncwarp();
        if (cut <= target) low = cut;
        else high = cut;
    }
    if (lane == 0) {
        if (heap) heap_finish(values, low, target, high);
        else insertion_finish(values, low, high);
    }
    __syncwarp();
    for (int index = lane; index < size; index += warpSize) a[first + index] = values[index];
}

// Candidates have unique histories, hence unique (cost, history) keys.
// With the median moved to first, there is no pivot-equal key in the scanned
// range. Its Hoare cut is first+1+count(key<pivot). The serial scanner pairs
// precisely the misplaced positions below that cut in increasing order
// with misplaced positions above it in decreasing order. Those pairs are
// disjoint: collecting and swapping them in parallel preserves *every*
// serial swap and the entire output permutation, not just the top-k set.
__device__ __noinline__ void select_prefix(Path *a, int nth, int size,
                              uint16_t *wrong_left, uint16_t *wrong_right,
                              unsigned *sums, WarpSelect &scratch) {
    const int thread = int(threadIdx.x);
    int first = 0;
    int last = size;
    int depth = 0;
    for (int n = size; n > 1; n >>= 1) depth += 2;
    while (last - first > 3) {
        if (depth == 0) {
            if (thread == 0) heap_finish(a, first, nth, last);
            __syncthreads();
            return;
        }
        if (last - first <= kWarpSelect) {
            // Short ranges are barrier-bound on the block: finish on warp 0.
            if (thread < warpSize) warp_select(a, first, last, nth, depth, scratch);
            __syncthreads();
            return;
        }
        --depth;
        if (thread == 0) {
            // Find the median of these three *distinct* keys by sorting
            // their indices only; only the eventual pivot swap is applied.
            place_median(a, first, last);
        }
        __syncthreads();
        const uint64_t pivot = key(a[first]);
        const int span = last - first - 1;
        const int begin = first + 1 + span * thread / kThreads;
        const int end = first + 1 + span * (thread + 1) / kThreads;
        unsigned less = 0;
        for (int position = begin; position < end; ++position)
            less += key(a[position]) < pivot;
        const int cut = first + 1 + int(prefix_sum(less, sums).total);

        unsigned left_count = 0;
        unsigned right_count = 0;
        for (int position = begin; position < end; ++position) {
            const uint64_t candidate = key(a[position]);
            left_count += position < cut && candidate > pivot;
            right_count += position >= cut && candidate < pivot;
        }
        // Each total is below 8192, so the low 16-bit sum cannot carry into
        // the high one. One scan supplies both independent ordered lists.
        const Prefix ranks = prefix_sum(left_count | (right_count << 16), sums);
        unsigned left_rank = ranks.offset & 0xffffU;
        unsigned right_rank = ranks.offset >> 16;
        const unsigned pairs = ranks.total & 0xffffU;
        const unsigned right_total = ranks.total >> 16;
        for (int position = begin; position < end; ++position) {
            const uint64_t candidate = key(a[position]);
            if (position < cut && candidate > pivot)
                wrong_left[left_rank++] = uint16_t(position);
            if (position >= cut && candidate < pivot)
                wrong_right[right_total - 1 - right_rank++] = uint16_t(position);
        }
        __syncthreads();
        for (unsigned pair = unsigned(thread); pair < pairs; pair += kThreads)
            exchange(a, wrong_left[pair], wrong_right[pair]);
        __syncthreads();
        if (cut <= nth) first = cut;
        else last = cut;
    }
    if (thread == 0) insertion_finish(a, first, last);
    __syncthreads();
}

// Expansion visits histories in ascending order. Radix-select only the
// binary32 cost, then take the first remaining quota at the cutoff in that
// same order. This implements (cost, history) without 64-bit keys or extra
// radix passes over history bits. Exact nth_element replay still uses key().
template<int Bits>
constexpr int cached_keys = Bits >= 4 ? BlockState<Bits>::histories / kThreads : 8;

__device__ __forceinline__ unsigned cost_key(float cost) {
    return finite_cost(cost) ? __float_as_uint(cost) & 0x7fffffffU : ~0U;
}

// Warp zero scans eight adjacent logical bins per lane. Fold the lane
// into the bank index so each of its eight loads visits 32 distinct banks.
__host__ __device__ constexpr unsigned histogram_slot(unsigned bin) {
    return bin ^ (bin >> 3);
}

template<int Bits, int Cached>
__device__ __forceinline__ void select_set(const Path *candidates, int size, int count,
                                           BlockState<Bits> &shared, Trace *trace, bool record,
                                           const unsigned (&keys)[cached_keys<Bits>], bool keep_all = false) {
    constexpr int symbols = 1 << Bits;
    constexpr int warps = kThreads / 32;
    const int thread = int(threadIdx.x);
    const int lane = thread % warpSize;
    const int warp = thread / warpSize;
    const int segment_begin = size * warp / warps;
    const int segment_end = size * (warp + 1) / warps;
    const int rounds = Cached ? Cached : (segment_end - segment_begin + warpSize - 1) / warpSize;
    auto load = [&](int index) -> unsigned {
        if constexpr (Cached) return keys[index];
        const int position = segment_begin + index * warpSize + lane;
        return position < segment_end ? cost_key(candidates[position].cost) : ~0U;
    };

    unsigned any_bits = 0;
    unsigned all_bits = ~0U;
    #pragma unroll
    for (int index = 0; index < rounds; ++index) {
        const unsigned value = load(index);
        if (value != ~0U) any_bits |= value;
        all_bits &= value;
    }
#if __CUDA_ARCH__ >= 800
    any_bits = __reduce_or_sync(0xffffffffU, any_bits);
    all_bits = __reduce_and_sync(0xffffffffU, all_bits);
#else
    for (int distance = warpSize / 2; distance > 0; distance /= 2) {
        any_bits |= __shfl_xor_sync(0xffffffffU, any_bits, distance);
        all_bits &= __shfl_xor_sync(0xffffffffU, all_bits, distance);
    }
#endif
    shared.histogram[0][thread] = 0;
    if (thread == 0) {
        shared.cost_or = 0;
        shared.cost_and = ~0U;
    }
    __syncthreads();
    if (lane == 0) {
        atomicOr(&shared.cost_or, any_bits);
        atomicAnd(&shared.cost_and, all_bits);
    }
    __syncthreads();
    // Equal costs need no histogram. The invalid marker has its sign bit
    // set, so it cannot match even the shortest valid prefix.
    int shift = keep_all ? 31 : 32 - __clz(shared.cost_or ^ shared.cost_and);
    unsigned high = shared.cost_or >> shift;
    unsigned rank = unsigned(count - 1);
    int plane = 0;
    bool full_bin = keep_all;
    while (!full_bin && shift > 0) {
        const int width = shift < 8 ? shift : 8;
        shift -= width;
        const unsigned mask = (1U << width) - 1U;
        // Clear the other plane while accumulating this digit. The rank
        // publication barrier also orders the clear before the next digit.
        unsigned *histogram = shared.histogram[plane];
        plane ^= 1;
        shared.histogram[plane][thread] = 0;
        #pragma unroll
        for (int index = 0; index < rounds; ++index) {
            const unsigned value = load(index);
            if ((value >> (shift + width)) == high)
                atomicAdd(&histogram[histogram_slot((value >> shift) & mask)], 1U);
        }
        __syncthreads();
        if (thread < warpSize) {
            // Eight bins per lane in ascending order; find the bin holding rank.
            unsigned local = 0;
            for (int bin = lane * 8; bin < lane * 8 + 8; ++bin) local += histogram[histogram_slot(bin)];
            const unsigned inclusive = warp_inclusive_sum(local);
            const unsigned exclusive = inclusive - local;
            if (rank >= exclusive && rank < inclusive) {
                unsigned before_bin = exclusive;
                for (int bin = lane * 8; bin < lane * 8 + 8; ++bin) {
                    const unsigned here = histogram[histogram_slot(bin)];
                    if (rank < before_bin + here) {
                        shared.digit = bin;
                        shared.rank = int(rank - before_bin);
                        shared.stop = rank - before_bin + 1U == here;
                        shared.bin_size = here;
                        break;
                    }
                    before_bin += here;
                }
            }
        }
        __syncthreads();
        high = (high << width) | unsigned(shared.digit);
        rank = unsigned(shared.rank);
        // The next accumulation barrier precedes any new digit/rank writes.
        full_bin = shared.stop;
        if constexpr (Bits >= 4) {
            if (!full_bin && shift && shared.bin_size <= 32) {
                // The spare histogram is already empty. Gather only costs:
                // equal-cost histories are still compacted in original order.
                unsigned *small = shared.histogram[plane];
                #pragma unroll
                for (int i = 0; i < rounds; ++i) {
                    const unsigned cost = load(i);
                    if ((cost >> shift) == high) small[1 + atomicAdd(small, 1U)] = cost;
                }
                __syncthreads();
                if (warp == 0) {
                    unsigned cost = unsigned(lane) < shared.bin_size ? small[1 + lane] : ~0U;
                    const unsigned original = cost;
                    #pragma unroll
                    for (int span = 2; span <= 32; span *= 2) {
                        #pragma unroll
                        for (int stride = span / 2; stride; stride /= 2) {
                            const unsigned peer = __shfl_xor_sync(0xffffffffU, cost, stride);
                            const bool upper = bool(lane & span) != bool(lane & stride);
                            cost = upper ? max(cost, peer) : min(cost, peer);
                        }
                    }
                    const unsigned cutoff = __shfl_sync(0xffffffffU, cost, rank);
                    const unsigned less = __popc(__ballot_sync(0xffffffffU, original < cutoff));
                    const unsigned through = __popc(__ballot_sync(0xffffffffU, original <= cutoff));
                    if (lane == 0) {
                        shared.digit = int(cutoff);
                        shared.rank = int(rank - less);
                        shared.stop = rank + 1 == through;
                    }
                }
                __syncthreads();
                high = unsigned(shared.digit);
                rank = unsigned(shared.rank);
                full_bin = shared.stop;
                shift = 0;
                break;
            }
        }
    }

    // Packed counts: strictly lower prefixes in the low half, equal in the
    // high half. Even HT2 has only 16384 histories, so no carry is possible.
    const unsigned quota = rank + 1;
    unsigned counts = 0;
    #pragma unroll
    for (int index = 0; index < rounds; ++index) {
        const unsigned prefix = load(index) >> shift;
        counts += full_bin ? unsigned(prefix <= high)
                           : unsigned(prefix < high) | (unsigned(prefix == high) << 16);
    }
#if __CUDA_ARCH__ >= 800
    counts = __reduce_add_sync(0xffffffffU, counts);
#else
    for (int distance = warpSize / 2; distance > 0; distance /= 2)
        counts += __shfl_xor_sync(0xffffffffU, counts, distance);
#endif
    if (lane == 0) shared.warp_sums[warp] = counts;
    __syncthreads();
    unsigned prior = 0;
    for (int other = 0; other < warp; ++other) prior += shared.warp_sums[other];
    const unsigned earlier_lanes = (1U << lane) - 1U;
    #pragma unroll
    for (int index = 0; index < rounds; ++index) {
        const unsigned prefix = load(index) >> shift;
        // Only a partially selected cost needs two ranks. The common case
        // takes the entire cutoff bin and compacts a single ballot.
        bool keep = prefix <= high;
        unsigned target;
        if (full_bin) {
            const unsigned kept = __ballot_sync(0xffffffffU, keep);
            target = prior + __popc(kept & earlier_lanes);
            prior += __popc(kept);
        } else {
            const unsigned lower = __ballot_sync(0xffffffffU, prefix < high);
            const unsigned equal = __ballot_sync(0xffffffffU, prefix == high);
            const unsigned earlier_equal = (prior >> 16) + __popc(equal & earlier_lanes);
            keep = prefix < high || (prefix == high && earlier_equal < quota);
            target = (prior & 0xffffU) + __popc(lower & earlier_lanes) + min(earlier_equal, quota);
            prior += __popc(lower) | (__popc(equal) << 16);
        }
        if (keep) {
            const int position = segment_begin + index * warpSize + lane;
            if constexpr (Bits >= 4) {
                // Position is history. Pass zero needs no parent plane, and
                // pass one must retain the old active set until tie replay.
                const Path path = {record ? shared.winner[position] : uint16_t(0),
                                   uint16_t(position), __uint_as_float(load(index))};
                if (record) shared.survivors[target] = path;
                else shared.active[target] = path;
            } else {
                const Path candidate = candidates[position];
                shared.active[target] = candidate;
                if (record) trace[target] = {candidate.parent, uint16_t(candidate.state & (symbols - 1))};
            }
        }
    }
    __syncthreads();
}

// Stable block-wide compaction of finite paths (ascending history order is
// kept). Optionally records each kept path's trace entry at the same slot.
// Must be called by the whole block; returns the number kept.
template<int Bits>
__device__ int compact_finite(const Path *source, int size, Path *destination, Trace *trace,
                              BlockState<Bits> &shared) {
    constexpr int symbols = 1 << Bits;
    constexpr int warps = kThreads / 32;
    const int thread = int(threadIdx.x);
    const int lane = thread % warpSize;
    const int warp = thread / warpSize;
    const int segment_begin = size * warp / warps;
    const int segment_end = size * (warp + 1) / warps;
    unsigned finite = 0;
    for (int position = segment_begin + lane; position < segment_end; position += warpSize)
        finite += finite_cost(source[position].cost);
    for (int distance = warpSize / 2; distance > 0; distance /= 2)
        finite += __shfl_xor_sync(0xffffffffU, finite, distance);
    if (lane == 0) shared.warp_sums[warp] = finite;
    __syncthreads();
    unsigned slot = 0;
    unsigned total = 0;
    for (int other = 0; other < warps; ++other) {
        const unsigned here = shared.warp_sums[other];
        slot += other < warp ? here : 0;
        total += here;
    }
    const unsigned earlier_lanes = (1U << lane) - 1U;
    for (int base = segment_begin; base < segment_end; base += warpSize) {
        const int position = base + lane;
        Path candidate{};
        bool keep = false;
        if (position < segment_end) {
            candidate = source[position];
            keep = finite_cost(candidate.cost);
        }
        const unsigned kept = __ballot_sync(0xffffffffU, keep);
        if (keep) {
            const unsigned target = slot + __popc(kept & earlier_lanes);
            destination[target] = candidate;
            if (trace) trace[target] = {candidate.parent, uint16_t(candidate.state & (symbols - 1))};
        }
        slot += __popc(kept);
    }
    __syncthreads();
    return int(total);
}

// Exact libstdc++ positions of the previous step's selection, indexed by the
// fast (history-ordered) active position. The step's candidate keys alone
// determine nth_element's permutation, so replaying it on the saved array
// reproduces the CPU order. This path is rare, so a linear state search over
// the (unique-state) active array maps each exact position to its fast index.
template<int Bits>
__device__ void exact_ranks(const TileWorkspace &workspace, const Path *saved, int saved_size,
                            Path *scratch, int available, int count, BlockState<Bits> &shared) {
    const int thread = int(threadIdx.x);
    if (count < available) {
        // The saved step is an expanded array with unreached gaps; the CPU's
        // nth_element saw its finite entries in the same ascending order.
        compact_finite<Bits>(saved, saved_size, scratch, nullptr, shared);
        select_prefix(scratch, count, available, workspace.wrong_left, workspace.wrong_right,
                      shared.warp_sums, shared.select);
        for (int index = thread; index < count; index += kThreads) {
            const uint16_t state = scratch[index].state;
            int fast = 0;
            while (shared.active[fast].state != state) ++fast;
            shared.exact_rank[fast] = uint16_t(index);
        }
    } else {
        // No nth_element call: the CPU kept ascending history order too.
        for (int index = thread; index < count; index += kThreads)
            shared.exact_rank[index] = uint16_t(index);
    }
    __syncthreads();
}

// HT4/5 pk16 uses two independent wrapping 16-bit products. Both codebooks
// finish with an exact integer conversion and scaling, then binary16 RNE.
// Dispatch only after checking the entire caller table bit for bit.
template<bool Pk16>
__host__ __device__ __forceinline__ float standard_codebook(unsigned state) {
    const unsigned hash = Pk16
        ? ((state * 0x8d27U) & 0xffffU) | (state * 0xb27bU << 16)
        : state * 0x83dcd12dU;
#if __CUDA_ARCH__ >= 610
    const int sum = int(__dp4a(hash, 0x01010101U, 0U));
#else
    const int sum = int((hash & 255) + ((hash >> 8) & 255) + ((hash >> 16) & 255) + (hash >> 24));
#endif
    const float value = float(1774 * sum - 905216) * 0x1p-18f;
    return __half2float(__float2half_rn(value));
}

enum Book { Uploaded, Mul1, Pk16 };

template<Book Codebook>
__device__ __forceinline__ float lookup_entry(const float *cb, unsigned state) {
    if constexpr (Codebook == Uploaded) return cb[state];
    return standard_codebook<Codebook == Pk16>(state);
}

// One thread per little-endian word. HT4 has exactly eight aligned
// symbols per word; HT5 windows may start or end inside a symbol.
template<int Bits>
__host__ __device__ __forceinline__ uint32_t pack_ht_word(const uint8_t *symbols, int word) {
    const int first = word * 32 / Bits;
    const int skip = word * 32 % Bits;
    const int count = (skip + 32 + Bits - 1) / Bits;
    uint64_t bits = 0;
    for (int i = 0; i < count; ++i) bits = (bits << Bits) | symbols[first + i];
    return uint32_t(bits >> (count * Bits - skip - 32));
}
// An active parent index occupies at most eight bits after the initial
// expansion. Keep the tie flag separate from the cost and selection key.
constexpr uint16_t kTiedParent = 0x8000;

template<int Bits, Book Codebook>
__device__ __forceinline__ Path best_path(const BlockState<Bits> &shared, const float *cb,
                                          float value, int group, int symbol, bool open,
                                          bool initial, bool exact) {
    constexpr int symbols = 1 << Bits;
    Path best = {kMissing, uint16_t((group << Bits) | symbol), __int_as_float(0x7f800000)};
    unsigned best_order = 0xffffffffU;
    bool tied = false;
    int high = 0;
    constexpr unsigned all_parents = ~0U >> (32 - symbols);
    unsigned remaining = Bits >= 4 && open ? (initial ? all_parents : shared.head[group]) : 0;
    int parent = open ? (initial ? group : int(shared.head[group])) : int(kMissing);
    while (Bits >= 4 ? remaining != 0 : parent != kMissing) {
        int previous;
        if constexpr (Bits >= 4) {
            previous = group | ((__ffs(remaining) - 1) << (16 - 2 * Bits));
            remaining &= remaining - 1;
            parent = initial ? previous : shared.parent_index[previous];
        } else {
            previous = initial ? parent : int(shared.active[parent].state);
        }
        const float prior = initial ? 0.f : shared.active[parent].cost;
        const int state = (previous << Bits) | symbol;
        const float entry = lookup_entry<Codebook>(cb, unsigned(state));
        const float delta = __fsub_rn(value, entry);
        const float cost = __fadd_rn(prior, __fmul_rn(delta, delta));
        const unsigned order = exact ? shared.exact_rank[parent] : unsigned(parent);
        if (cost < best.cost) {
            best.cost = cost;
            best.parent = uint16_t(parent);
            best_order = order;
            tied = false;
        } else if (cost == best.cost) {
            tied = true;
            if (order < best_order) {
                best.parent = uint16_t(parent);
                best_order = order;
            }
        }
        if constexpr (Bits < 4) {
            if (initial) {
                ++high;
                parent = high < symbols ? (group | (high << (16 - 2 * Bits))) : int(kMissing);
            } else {
                parent = shared.next[parent];
            }
        }
    }
    if (tied && !initial && !exact && finite_cost(best.cost)) best.parent |= kTiedParent;
    return best;
}
// Only the previous step's (cost, history) keys affect the permutation.
// Rebuild those keys on a surviving tie, never the previous parent trace.
template<int Bits, Book Codebook>
__device__ __noinline__ void rebuild_candidates(BlockState<Bits> &shared, const float *cb,
                                               float value, Path *out) {
    const int thread = int(threadIdx.x);
    if constexpr (Bits == 4) {
        if (thread < shared.saved_count) shared.winner[shared.saved_state[thread]] = uint16_t(thread);
        __syncthreads();
    }
    for (int h = thread; h < BlockState<Bits>::histories; h += kThreads) {
        float best = __int_as_float(0x7f800000);
        const int group = h >> Bits;
        unsigned mask = (h & shared.saved_mask) == shared.saved_value ? shared.saved_head[group] : 0;
        while (mask) {
            const int parent = group | ((__ffs(mask) - 1) << (16 - 2 * Bits));
            mask &= mask - 1;
            const unsigned state = (parent << Bits) | (h & ((1 << Bits) - 1));
            const float entry = lookup_entry<Codebook>(cb, state);
            const float delta = __fsub_rn(value, entry);
            const int index = Bits == 4 ? shared.winner[parent] : parent;
            const float cost = __fadd_rn(shared.saved_cost[index], __fmul_rn(delta, delta));
            if (cost < best) best = cost;
        }
        out[h] = {0, uint16_t(h), best};
    }
    __syncthreads();
}

// One complete two-pass tile search. Every early return is block-uniform.
// The workspace slot belongs to the calling block, not to the tile: a
// persistent block reuses it serially for each tile it owns.
template<int Bits, Book Codebook, int Beam>
__device__ void encode_tile(DeviceStorage *storage, const float *tiles, int requested_width, int tile, int slot,
                            BlockState<Bits> &shared, bool packed) {
    const int width = Beam ? Beam : requested_width;
    constexpr int kCachedKeys = cached_keys<Bits>;
    constexpr int symbols = 1 << Bits;
    constexpr int histories = kStates >> Bits;
    constexpr int groups = histories >> Bits;
    constexpr int closing_symbols = (16 - Bits + Bits - 1) / Bits;
    constexpr int group_words = (groups + 31) / 32;
    const int thread = int(threadIdx.x);
    const float *x = tiles + size_t(tile) * kLength;
    const float *cb = storage->codebook;
    const TileWorkspace workspace = tile_workspace(
        storage->workspace + size_t(slot) * tile_workspace_bytes(Bits, width), histories);
    for (int group = thread; group < groups; group += kThreads)
        shared.head[group] = Bits >= 4 ? 0 : kMissing;
    if (thread == 0) {
        storage->status[tile] = {0, 0, 0};
        shared.boundary = 0;
    }
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        Path *current = workspace.candidates;
        Path *previous = workspace.previous;
        // Pass one starts from one fixed parent: no selection preceded it.
        int previous_available = 1;
        int previous_size = 1;
        if (thread == 0) {
            // Pass one's initial H paths are implicit (state=position,
            // cost=0); later active arrays never exceed the requested beam.
            shared.count = pass == 0 ? 0 : 1;
            if (pass == 1) shared.active[0] = {0, uint16_t(shared.boundary), 0.f};
        }
        __syncthreads();
        for (int t = 0; t < kLength; ++t) {
            const bool initial = pass == 0 && t == 0;
            if constexpr (Bits < 4) {
                for (int word = thread; word < group_words; word += kThreads)
                    shared.touched[word] = initial ? 0xffffffffU : 0;
                __syncthreads();
            }
            if (!initial && thread < shared.count) {
                const int state = shared.active[thread].state;
                const int group = state & (groups - 1);
                if constexpr (Bits >= 4) {
                    shared.parent_index[state] = uint8_t(thread);
                    atomicOr(&shared.head[group], 1U << (state >> (16 - 2 * Bits)));
                } else {
                    shared.next[thread] = uint16_t(atomicExch(&shared.head[group], unsigned(thread)));
                    atomicOr(&shared.touched[group >> 5], 1U << (group & 31));
                }
            }
            __syncthreads();

            // HT4 maps each warp to two groups, HT5 to one. No touched
            // bitset, prefix scan or indirect gather for these widths.
            unsigned group_count = groups;
            if constexpr (Bits < 4) {
                const int group_begin = groups * thread / kThreads;
                const int group_end = groups * (thread + 1) / kThreads;
                unsigned touched = 0;
                for (int group = group_begin; group < group_end; ++group)
                    touched += (shared.touched[group >> 5] >> (group & 31)) & 1U;
                const Prefix group_ranks = prefix_sum(touched, shared.warp_sums);
                group_count = group_ranks.total;
                unsigned group_slot = group_ranks.offset;
                for (int group = group_begin; group < group_end; ++group)
                    if ((shared.touched[group >> 5] >> (group & 31)) & 1U)
                        shared.ordered_groups[group_slot++] = uint16_t(group);
                __syncthreads();
            }

            int closure_mask = 0;
            int closure_value = 0;
            if (pass == 1 && t >= kLength - closing_symbols) {
                const int shift = Bits * (kLength - 1 - t);
                closure_mask = (histories - 1) >> shift;
                if (closure_mask > symbols - 1) closure_mask = symbols - 1;
                closure_value = (shared.boundary >> shift) & closure_mask;
            }
            const int expanded_count = int(group_count) * symbols;
            // Each warp owns one contiguous segment; its lanes walk it
            // interleaved. Adjacent lanes then share a group (broadcast
            // parent reads) and touch adjacent codebook/expanded entries,
            // while ballot ranks keep the compaction in history order.
            const int lane = thread % warpSize;
            const int warp = thread / warpSize;
            constexpr int warps = kThreads / 32;
            const int segment_begin = expanded_count * warp / warps;
            const int segment_end = expanded_count * (warp + 1) / warps;
            const float value = x[t];
            unsigned finite = 0;
            unsigned keys[kCachedKeys];
            // Pass zero needs only costs and the final boundary, never a
            // parent trace. In pass one the fast order is already exact if
            // the preceding step did not prune.
            const int parent_count = shared.count;
            const bool need_order = pass == 1 && parent_count < previous_available;
            for (int exact = 0; exact < (Bits >= 4 ? 1 : 2); ++exact) {
                int tied = 0;
                finite = 0;
                // Same warp-segment/lane mapping as select_set: round i of
                // this lane is select_set's cached key i, kept in registers.
                auto expand = [&](int position) -> Path {
                    const int group = Bits >= 4 ? position >> Bits : shared.ordered_groups[position >> Bits];
                    const int symbol = position & (symbols - 1);
                    const bool open = (symbol & closure_mask) == closure_value;
                    Path best = best_path<Bits, Codebook>(shared, cb, value, group, symbol,
                                                         open, initial, exact != 0);
                    if constexpr (Bits >= 4) {
                        if (pass == 1) shared.winner[position] = best.parent;
                    } else {
                        tied |= (best.parent & kTiedParent) && finite_cost(best.cost);
                        best.parent &= ~kTiedParent;
                        current[position] = best;
                    }
                    finite += finite_cost(best.cost);
                    return best;
                };
                #pragma unroll
                for (int round = 0; round < kCachedKeys; ++round) {
                    const int position = segment_begin + lane + round * warpSize;
                    keys[round] = position < segment_end ? cost_key(expand(position).cost) : ~0U;
                }
                for (int position = segment_begin + lane + kCachedKeys * warpSize; position < segment_end;
                     position += warpSize)
                    expand(position);
                if (Bits >= 4 || exact || !need_order || !__syncthreads_or(tied)) break;
                exact_ranks<Bits>(workspace, previous, previous_size, workspace.expanded,
                                  previous_available, shared.count, shared);
            }

#if __CUDA_ARCH__ >= 800
            finite = __reduce_add_sync(0xffffffffU, finite);
#else
            for (int distance = warpSize / 2; distance > 0; distance /= 2)
                finite += __shfl_xor_sync(0xffffffffU, finite, distance);
#endif
            if (lane == 0) shared.warp_sums[warp] = finite;
            __syncthreads();
            unsigned available_total = 0;
            for (int other = 0; other < warps; ++other) available_total += shared.warp_sums[other];
            // HT4/5 retain the parent masks until survivor tie resolution.
            if constexpr (Bits < 4) {
                if (!initial)
                    for (unsigned slot = thread; slot < group_count; slot += kThreads)
                        shared.head[shared.ordered_groups[slot]] = kMissing;
                __syncthreads();
            }
            const int available = int(available_total);
            if (available == 0) {
                if (thread == 0) storage->status[tile] = {1, pass, t};
                return;
            }
            const int count = width < available ? width : available;
            Trace *trace = workspace.trace + t * width;
            if constexpr (Bits >= 4) {
                select_set<Bits, kCachedKeys>(current, expanded_count, count, shared, trace,
                                              pass == 1, keys, count == available);
                if (pass == 1) {
                    Path survivor{};
                    if (thread < count) survivor = shared.survivors[thread];
                    const bool tied = need_order && (survivor.parent & kTiedParent);
                    // All lanes have copied survivors before replay reuses
                    // the union. Discarded ties never trigger nth_element.
                    if (__syncthreads_or(tied)) {
                        rebuild_candidates<Bits, Codebook>(shared, cb, x[t - 1], previous);
                        exact_ranks<Bits>(workspace, previous, previous_size, workspace.expanded,
                                          previous_available, parent_count, shared);
                        if (tied) {
                            const int history = survivor.state;
                            survivor = best_path<Bits, Codebook>(shared, cb, value, history >> Bits,
                                history & (symbols - 1), true, false, true);
                        }
                        __syncthreads(); // done reading old active and head
                    }
                    if (count < available) {
                        if (thread < parent_count) {
                            const Path parent = shared.active[thread];
                            if constexpr (Bits == 4) shared.saved_state[thread] = parent.state;
                            shared.saved_cost[Bits == 4 ? thread : parent.state] = parent.cost;
                        }
                        if (thread < groups) shared.saved_head[thread] = shared.head[thread];
                        if (thread == 0) {
                            if constexpr (Bits == 4) shared.saved_count = parent_count;
                            shared.saved_mask = closure_mask;
                            shared.saved_value = closure_value;
                        }
                    }
                    if (thread < count) {
                        survivor.parent &= ~kTiedParent;
                        shared.active[thread] = survivor;
                        trace[thread] = {survivor.parent, uint16_t(survivor.state & (symbols - 1))};
                    }
                }
                // The last step has no successor to trigger lazy replay.
                if (t == kLength - 1 && count < available) {
                    #pragma unroll
                    for (int round = 0; round < kCachedKeys; ++round) {
                        const int position = segment_begin + lane + round * warpSize;
                        current[position] = {0, uint16_t(position), __uint_as_float(keys[round])};
                    }
                }
                if (thread < groups) shared.head[thread] = 0;
            } else if (count < available) {
                // Steady-state HT2/3 beams fit in the register cache.
                if (expanded_count <= kCachedKeys * kThreads)
                    select_set<Bits, kCachedKeys>(current, expanded_count, count, shared, trace, pass == 1, keys);
                else
                    select_set<Bits, 0>(current, expanded_count, count, shared, trace, pass == 1, keys);
            } else {
                compact_finite<Bits>(current, expanded_count, shared.active, pass == 1 ? trace : nullptr, shared);
            }
            if (thread == 0) shared.count = count;
            previous_available = available;
            previous_size = expanded_count;
            Path *const swap = previous;
            previous = current;
            current = swap;
            __syncthreads();
        }
        // First minimal cost in exact active order. Without an equal-cost
        // competitor, any order finds the same unique minimum.
        if (thread == 0) {
            int end = 0;
            bool tied = false;
            for (int position = 1; position < shared.count; ++position) {
                if (shared.active[position].cost < shared.active[end].cost) {
                    end = position;
                    tied = false;
                } else if (shared.active[position].cost == shared.active[end].cost) {
                    tied = true;
                }
            }
            shared.end = tied ? -1 - end : end;
        }
        __syncthreads();
        if (shared.end < 0 && shared.count < previous_available) {
            // Replay the last step's exact permutation on scratch storage.
            Path *scratch = workspace.expanded;
            compact_finite<Bits>(previous, previous_size, scratch, nullptr, shared);
            select_prefix(scratch, shared.count, previous_available, workspace.wrong_left,
                          workspace.wrong_right, shared.warp_sums, shared.select);
            if (thread == 0) {
                const float minimum = shared.active[-1 - shared.end].cost;
                int exact_state = -1;
                for (int position = 0; position < shared.count && exact_state < 0; ++position)
                    if (scratch[position].cost == minimum) exact_state = scratch[position].state;
                int end = 0;
                while (shared.active[end].state != exact_state) ++end;
                shared.end = end;
            }
            __syncthreads();
        }
        if (thread == 0) {
            // A tie with no nth_element call keeps history (= fast) order.
            int end = shared.end < 0 ? -1 - shared.end : shared.end;
            if (pass == 0) {
                shared.boundary = shared.active[end].state;
            } else {
                for (int t = kLength - 1; t >= 0; --t) {
                    const Trace back = workspace.trace[t * width + end];
                    if (Bits >= 4 && packed) shared.symbols[t] = back.symbol();
                    else storage->codes[tile * kLength + t] = back.symbol();
                    end = back.parent();
                }
            }
        }
        __syncthreads();
    }
    if (Bits >= 4 && packed && threadIdx.x < 8 * Bits) {
        const uint32_t word = pack_ht_word<Bits>(shared.symbols, int(threadIdx.x));
        memcpy(storage->codes + tile * (32 * Bits) + 4 * threadIdx.x, &word, sizeof(word));
    }
}

// Persistent blocks own workspace slots. HT4/5 claim another tile as soon
// as one finishes, so costly tie replays cannot stall a whole static stripe.
// The first wave needs no atomics. Tile indices still determine all outputs.
// With 16 cached keys, generic HT4 spills at a four-block register limit
// on sm_89. The fixed beam-128 image fits that limit without spills.
template<int Bits, Book Codebook, int Beam = 0>
__global__ __launch_bounds__(kThreads, (Bits == 4 && Beam == 0 ? 3 : 4)) void encode_tiles(
    DeviceStorage *storage, const float *tiles, int width, int count, bool packed) {
    __shared__ BlockState<Bits> shared;
    int tile = int(blockIdx.x);
    while (tile < count) {
        encode_tile<Bits, Codebook, Beam>(storage, tiles, width, tile, int(blockIdx.x), shared, packed);
        if constexpr (Bits >= 4) {
            if (count <= int(gridDim.x)) return;
            if (threadIdx.x == 0) shared.tile = gridDim.x + atomicAdd(&storage->next_tile, 1U);
            __syncthreads();
            tile = int(shared.tile);
        } else {
            tile += int(gridDim.x);
            __syncthreads();
        }
    }
}

thread_local char last_error[768] = {};

int fail(int code, const char *message) {
    std::snprintf(last_error, sizeof(last_error), "%s", message);
    return code;
}

int cuda_failure(cudaError_t error, const char *operation) {
    std::snprintf(last_error, sizeof(last_error), "%s: %s (%s, %d)", operation,
                  cudaGetErrorString(error), cudaGetErrorName(error), int(error));
    return -3;
}

void append_cuda_failure(cudaError_t error, const char *operation) {
    const size_t used = std::strlen(last_error);
    if (used < sizeof(last_error) - 1)
        std::snprintf(last_error + used, sizeof(last_error) - used, "; %s: %s (%d)",
                      operation, cudaGetErrorString(error), int(error));
}

// The host snapshot belongs to one device buffer, not to a tensor or
// caller pointer. Compare raw bytes so even changes of zero sign propagate.
struct RotationSnapshot {
    float data[kDecodeBlocks * 128];
    size_t count = 0;

    bool update(const float *input, size_t n) {
        if (count == n && !std::memcmp(data, input, n * sizeof(float))) return false;
        std::memcpy(data, input, n * sizeof(float));
        count = n;
        return true;
    }
};

struct DecodeRotations {
    RotationSnapshot su, sv;

    cudaError_t upload(DecodeStorage *device, const float *input, size_t inputs,
                       const float *output, size_t rows, cudaStream_t stream) {
        cudaError_t error = cudaSuccess;
        if (su.update(input, inputs))
            error = cudaMemcpyAsync(device->su, su.data, inputs * sizeof(float), cudaMemcpyHostToDevice, stream);
        if (error == cudaSuccess && sv.update(output, rows))
            error = cudaMemcpyAsync(device->sv, sv.data, rows * sizeof(float), cudaMemcpyHostToDevice, stream);
        return error;
    }

    void invalidate() { su.count = sv.count = 0; }
};

// Each in-flight paired decode owns pinned input and output until its
// completion event fires. The first lane reuses the ordinary decoder.
struct PairStaging {
    uint8_t payload[kDecodeValues];
    DecodeRotations rotations;
    float output[kDecodeValues];
};

struct PairPipeline {
    DecodeStorage *extra = nullptr;
    PairStaging *host[2] = {};
    cudaStream_t stream = nullptr;
    cudaEvent_t ready[2] = {};
    bool extra_table_valid = false;
    bool unavailable = false;

    void release() {
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < 2; ++i) {
            if (ready[i]) cudaEventDestroy(ready[i]);
            if (host[i]) cudaFreeHost(host[i]);
        }
        if (extra) cudaFree(extra);
        if (stream) cudaStreamDestroy(stream);
        *this = {};
    }

    int ensure() {
        if (extra || unavailable) return 0;
        cudaError_t error = cudaMalloc(reinterpret_cast<void **>(&extra), sizeof(DecodeStorage));
        for (int i = 0; i < 2 && error == cudaSuccess; ++i) {
            error = cudaHostAlloc(reinterpret_cast<void **>(&host[i]), sizeof(PairStaging), cudaHostAllocDefault);
            if (error == cudaSuccess) {
                new (host[i]) PairStaging;
                error = cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming);
            }
        }
        int least = 0, greatest = 0;
        if (error == cudaSuccess) error = cudaDeviceGetStreamPriorityRange(&least, &greatest);
        if (error == cudaSuccess) error = cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, least);
        if (error == cudaSuccess) return 0;
        release();
        // Optional buffering must not raise the minimum device or pinned RAM.
        unavailable = error == cudaErrorMemoryAllocation;
        return unavailable ? 0 : cuda_failure(error, "initialize paired CUDA transfer pipeline");
    }
};

// Reserve the original single-stream path (including the converter's 8M
// rotated values) before admitting optional buffers. Count both rotation
// lanes even on the first request: they can grow concurrently.
struct VramBudget {
    static constexpr size_t MiB = 1024 * 1024;
    static constexpr size_t base = sizeof(DeviceStorage) + sizeof(I4rStorage)
        + sizeof(Q4Storage) + sizeof(DecodeStorage) + (size_t(1) << 23) * sizeof(float);
    size_t bytes = 0;

    bool configure(const char *setting, size_t free_bytes, size_t total_bytes) {
        size_t limit = 1024;
        if (setting) {
            if (!*setting) return false;
            limit = 0;
            for (; *setting; ++setting) {
                if (*setting < '0' || *setting > '9') return false;
                const size_t digit = size_t(*setting - '0');
                if (limit > (std::numeric_limits<size_t>::max() / MiB - digit) / 10) return false;
                limit = limit * 10 + digit;
            }
        }
        const size_t reserve = total_bytes / 10 > 256 * MiB ? total_bytes / 10 : 256 * MiB;
        const size_t available = free_bytes > reserve ? free_bytes - reserve : 0;
        bytes = available < limit * MiB ? available : limit * MiB;
        return true;
    }

    bool paired_decode() const { return bytes >= base + sizeof(DecodeStorage); }

    bool paired_rotation(size_t values) const {
        constexpr size_t fixed = base + sizeof(DecodeStorage) + 2 * sizeof(I4rStorage);
        return bytes >= fixed && values <= (bytes - fixed) / (2 * sizeof(float));
    }
};

// Internal only: optional allocation failed before any work was submitted.
constexpr int kUseSerialRotation = 1;

// Index by width, exact table match and fixed/generic beam. Preflight
// and occupancy must refer to the very same compiled kernel images.
struct SearchImage {
    const void *function = nullptr;
    int resident = 0;
};

struct Context {
    std::mutex mutex;
    VramBudget budget;
    cudaStream_t stream = nullptr;
    DeviceStorage *storage = nullptr;
    DecodeStorage *decode_storage = nullptr;
    PairPipeline pairs;
    DecodeRotations single_rotations;
    I4rStorage *i4r_storage = nullptr;
    Q4Storage *q4_storage = nullptr;
    float *ht_tiles = nullptr; // Rotated tiles of one GPU-rotated HT call (grow-only).
    size_t ht_tiles_capacity = 0;
    std::array<float, kStates> cached_codebook;
    std::array<float, kStates> decode_cached_codebook;
    // Remains alive while an error path drains a queued D2H transfer.
    std::array<TileStatus, kBatch> tile_status;
    I4rStatus i4r_status{};
    unsigned q4_status = 0;
    bool codebook_valid = false;
    bool decode_codebook_valid = false;
    int multiprocessors = 0;
    SearchImage search[kMaxHtBits - kMinHtBits + 1][3][2] = {
        {
            {{reinterpret_cast<const void *>(encode_tiles<2, Uploaded>)}},
            {{reinterpret_cast<const void *>(encode_tiles<2, Mul1>)}},
        },
        {
            {{reinterpret_cast<const void *>(encode_tiles<3, Uploaded>)}},
            {{reinterpret_cast<const void *>(encode_tiles<3, Mul1>)}},
        },
        {
            {{reinterpret_cast<const void *>(encode_tiles<4, Uploaded>)},
             {reinterpret_cast<const void *>(encode_tiles<4, Uploaded, 128>)}},
            {{reinterpret_cast<const void *>(encode_tiles<4, Mul1>)},
             {reinterpret_cast<const void *>(encode_tiles<4, Mul1, 128>)}},
            {{reinterpret_cast<const void *>(encode_tiles<4, Pk16>)},
             {reinterpret_cast<const void *>(encode_tiles<4, Pk16, 128>)}},
        },
        {
            {{reinterpret_cast<const void *>(encode_tiles<5, Uploaded>)},
             {reinterpret_cast<const void *>(encode_tiles<5, Uploaded, 128>)}},
            {},
            {{reinterpret_cast<const void *>(encode_tiles<5, Pk16>)},
             {reinterpret_cast<const void *>(encode_tiles<5, Pk16, 128>)}},
        },
    };
    bool standard_codebook_cached = false;
    bool pk16_codebook_cached = false;

    int initialize() {
        if (stream) return 0;
        cudaDeviceProp properties{};
        cudaError_t error = cudaGetDeviceProperties(&properties, 0);
        if (error != cudaSuccess) return cuda_failure(error, "query CUDA device 0");
        multiprocessors = properties.multiProcessorCount;
        if (properties.major < 6 || properties.maxThreadsPerBlock < kThreads) {
            std::snprintf(last_error, sizeof(last_error),
                          "CUDA encoding/verification requires compute capability >= 6.0 and %d-thread blocks; "
                          "visible device 0 is %s (sm_%d%d)",
                          kThreads, properties.name, properties.major, properties.minor);
            return -2;
        }
        // Resolve every compiled kernel, including under CUDA_MODULE_LOADING=LAZY.
        // A device query alone cannot detect a missing SASS/PTX image. Attribute
        // queries load/JIT code when needed but never launch inference or kernels.
        const struct {
            const void *function;
            int threads;
        } kernels[] = {
            {reinterpret_cast<const void *>(decode_row_axis<0>), kThreads},
            {reinterpret_cast<const void *>(decode_row_axis<2>), kThreads},
            {reinterpret_cast<const void *>(decode_row_axis<3>), kThreads},
            {reinterpret_cast<const void *>(decode_row_axis<4>), kThreads},
            {reinterpret_cast<const void *>(decode_row_axis<5>), kThreads},
            {reinterpret_cast<const void *>(decode_column_axis), kThreads},
            {reinterpret_cast<const void *>(i4r_forward_rows), kThreads},
            {reinterpret_cast<const void *>(i4r_forward_columns), kThreads},
            {reinterpret_cast<const void *>(i4r_quantize), kI4rThreads},
            {reinterpret_cast<const void *>(ht_forward_rows), kThreads},
            {reinterpret_cast<const void *>(ht_forward_columns), kThreads},
            {reinterpret_cast<const void *>(q4_quantize), kQ4Threads}
        };
        auto resolve = [&](const void *function, int threads) {
            cudaFuncAttributes attributes{};
            error = cudaFuncGetAttributes(&attributes, function);
            if (error != cudaSuccess) {
                cuda_failure(error, "resolve compiled CUDA kernel on device 0; check HGN_CUDA_ARCH/driver");
                return error == cudaErrorNoKernelImageForDevice || error == cudaErrorInvalidDeviceFunction
                    || error == cudaErrorUnsupportedPtxVersion ? -2 : -3;
            }
            if (attributes.maxThreadsPerBlock < threads
                || attributes.sharedSizeBytes > properties.sharedMemPerBlock)
                return fail(-2, "compiled CUDA kernel exceeds device 0's thread/shared-memory limits");
            return 0;
        };
        for (const auto &width : search)
            for (const auto &book : width)
                for (const auto &image : book)
                    if (image.function)
                        if (const int result = resolve(image.function, kThreads)) return result;
        for (const auto &kernel : kernels)
            if (const int result = resolve(kernel.function, kernel.threads)) return result;
        // Device 0 is selected here. Sample once per stream, not in the
        // hot loop, where querying free memory can stall concurrent work.
        size_t free_bytes = 0, total_bytes = 0;
        error = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (error != cudaSuccess) return cuda_failure(error, "query CUDA memory budget");
        if (!budget.configure(std::getenv("HGN_CUDA_VRAM_MIB"), free_bytes, total_bytes))
            return fail(-1, "HGN_CUDA_VRAM_MIB must be a nonnegative integer in MiB");
        int least_priority = 0;
        int greatest_priority = 0;
        error = cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority);
        if (error != cudaSuccess) return cuda_failure(error, "query CUDA stream priorities");
        error = cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, least_priority);
        if (error != cudaSuccess) return cuda_failure(error, "create low-priority CUDA stream");
        return 0;
    }

    int ensure_encoder() {
        if (storage) return 0;
        const cudaError_t error = cudaMalloc(reinterpret_cast<void **>(&storage), sizeof(DeviceStorage));
        if (error != cudaSuccess) {
            storage = nullptr;
            return cuda_failure(error, "allocate bounded CUDA HT workspace");
        }
        return 0;
    }

    int ensure_decoder() {
        if (decode_storage) return 0;
        const cudaError_t error = cudaMalloc(reinterpret_cast<void **>(&decode_storage), sizeof(DecodeStorage));
        if (error != cudaSuccess) {
            decode_storage = nullptr;
            return cuda_failure(error, "allocate bounded CUDA verification workspace");
        }
        return 0;
    }

    int ensure_i4r_encoder(bool optional = false) {
        if (i4r_storage) return 0;
        const cudaError_t error = cudaMalloc(reinterpret_cast<void **>(&i4r_storage), sizeof(I4rStorage));
        if (error != cudaSuccess) {
            i4r_storage = nullptr;
            if (optional && error == cudaErrorMemoryAllocation) {
                budget.bytes = 0; // Do not retry this allocation on every expert.
                return kUseSerialRotation;
            }
            return cuda_failure(error, "allocate bounded 52,756,488-byte CUDA I4R workspace");
        }
        return 0;
    }

    int ensure_q4_encoder() {
        if (q4_storage) return 0;
        const cudaError_t error = cudaMalloc(reinterpret_cast<void **>(&q4_storage), sizeof(Q4Storage));
        if (error != cudaSuccess) {
            q4_storage = nullptr;
            return cuda_failure(error, "allocate bounded CUDA Q4C-P workspace");
        }
        return 0;
    }

    ~Context() {
        // The CUDA runtime can already be unloading at static destruction.
        // Best-effort silent cleanup; never reset a device shared by services.
        if (!stream && !storage && !decode_storage && !i4r_storage && !q4_storage && !ht_tiles) return;
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        if (previous != 0 && cudaSetDevice(0) != cudaSuccess) return;
        if (stream) cudaStreamSynchronize(stream);
        pairs.release();
        if (storage) cudaFree(storage);
        if (decode_storage) cudaFree(decode_storage);
        if (i4r_storage) cudaFree(i4r_storage);
        if (q4_storage) cudaFree(q4_storage);
        if (ht_tiles) cudaFree(ht_tiles);
        if (stream) cudaStreamDestroy(stream);
        if (previous != 0) cudaSetDevice(previous);
    }
};

Context &context() {
    static Context value;
    return value;
}

int check_host_rounding() {
    if (std::fegetround() != FE_TONEAREST)
        return fail(-2, "CUDA byte equivalence requires CPU round-to-nearest floating-point mode");
#if defined(__x86_64__) || defined(__i386__)
    // AVX/SSE honor MXCSR rather than just the C floating-point environment.
    constexpr unsigned rounding_or_flush = (3u << 13) | (1u << 15) | (1u << 6);
    if ((_mm_getcsr() & rounding_or_flush) != 0)
        return fail(-2, "CUDA byte equivalence requires CPU MXCSR round-to-nearest with FTZ/DAZ disabled");
#endif
    return 0;
}

template<class Operation> int with_context(Operation operation, Context &state = context()) {
    try {
        const int rounding = check_host_rounding();
        if (rounding != 0) return rounding;
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.stream) {
            int devices = 0;
            const cudaError_t error = cudaGetDeviceCount(&devices);
            if (error == cudaErrorNoDevice || (error == cudaSuccess && devices == 0))
                return fail(-2, "no visible CUDA device; check CUDA_VISIBLE_DEVICES");
            if (error != cudaSuccess) {
                cuda_failure(error, "enumerate CUDA devices");
                return error == cudaErrorInsufficientDriver ? -2 : -3;
            }
        }
        int previous = 0;
        cudaError_t error = cudaGetDevice(&previous);
        if (error != cudaSuccess) return cuda_failure(error, "read caller's CUDA device");
        if (previous != 0) {
            error = cudaSetDevice(0);
            if (error != cudaSuccess) return cuda_failure(error, "select CUDA device 0");
        }
        int result = state.initialize();
        if (result == 0) result = operation(state);
        if (result != 0 && state.stream) {
            // Do not return while an enqueued transfer could still access a
            // caller-owned buffer. Never trust a partially uploaded cache.
            state.codebook_valid = false;
            state.decode_codebook_valid = false;
            state.pairs.extra_table_valid = false;
            state.single_rotations.invalidate();
            for (PairStaging *host : state.pairs.host)
                if (host) host->rotations.invalidate();
            if (state.pairs.stream) {
                error = cudaStreamSynchronize(state.pairs.stream);
                if (error != cudaSuccess) append_cuda_failure(error, "drain failed paired decode");
            }
            error = cudaStreamSynchronize(state.stream);
            if (error != cudaSuccess) append_cuda_failure(error, "drain failed CUDA operation");
        }
        if (previous != 0) {
            error = cudaSetDevice(previous);
            if (error != cudaSuccess) {
                if (result == 0) result = cuda_failure(error, "restore caller's CUDA device");
                else append_cuda_failure(error, "restore caller's CUDA device");
            }
        }
        return result;
    } catch (const std::exception &error) {
        std::snprintf(last_error, sizeof(last_error), "CUDA HT host exception: %s", error.what());
        return -5;
    } catch (...) {
        return fail(-5, "unknown CUDA HT host exception");
    }
}

bool address_overflows(const void *pointer, size_t bytes) {
    return reinterpret_cast<uintptr_t>(pointer) > std::numeric_limits<uintptr_t>::max() - bytes;
}

// device_tiles: `tiles` is device memory (GPU-rotated) read in place;
// otherwise host tiles are uploaded per batch.
int encode(Context &state, const float *tiles, const float *codebook,
           uint8_t *codes, int count, int beam, int bits, bool device_tiles = false) {
    const int allocation = state.ensure_encoder();
    if (allocation != 0) return allocation;
    const size_t codebook_bytes = sizeof(state.cached_codebook);
    if (!state.codebook_valid || std::memcmp(codebook, state.cached_codebook.data(), codebook_bytes) != 0) {
        // Cache contents, not the caller's address: an in-place changed
        // codebook must take effect on the very next call.
        std::memcpy(state.cached_codebook.data(), codebook, codebook_bytes);
        const cudaError_t error = cudaMemcpyAsync(state.storage->codebook, state.cached_codebook.data(),
                                               codebook_bytes, cudaMemcpyHostToDevice, state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "upload CUDA codebook");
        state.codebook_valid = true;
        auto matches = [&](auto generate) {
            for (unsigned entry = 0; entry < unsigned(kStates); ++entry) {
                const float expected = generate(entry);
                if (std::memcmp(&expected, &state.cached_codebook[entry], sizeof(float)) != 0)
                    return false;
            }
            return true;
        };
        state.standard_codebook_cached = matches(standard_codebook<false>);
        state.pk16_codebook_cached = matches(standard_codebook<true>);
    }
    auto &status = state.tile_status;
    const size_t total = size_t(count);
    const Book book = bits >= 4 && state.pk16_codebook_cached ? Pk16
                    : bits <= 4 && state.standard_codebook_cached ? Mul1 : Uploaded;
    const bool fixed = bits >= 4 && beam == 128;
    SearchImage &image = state.search[bits - kMinHtBits][book][fixed];
    const void *kernel = image.function;
    int &resident = image.resident;
    if (resident == 0) {
        // Block state lives in shared memory; prefer the largest carveout so
        // shared capacity does not cap residency below the register limit.
        cudaError_t error = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 int(cudaSharedmemCarveoutMaxShared));
        if (error != cudaSuccess) return cuda_failure(error, "set CUDA HT shared-memory carveout");
        int per_multiprocessor = 0;
        error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_multiprocessor, kernel, kThreads, 0);
        if (error != cudaSuccess) return cuda_failure(error, "query CUDA HT occupancy");
        resident = per_multiprocessor * state.multiprocessors;
        if (resident < 1) return fail(-2, "CUDA HT kernel cannot be resident on device 0");
    }
    // Grid: one persistent block per workspace slot, at most one full wave.
    const size_t slots = kWorkspaceBytes / tile_workspace_bytes(bits, beam);
    const size_t grid_limit = slots < size_t(resident) ? slots : size_t(resident);
    const size_t batch_limit = size_t(kBatch);
    for (size_t base = 0; base < total; base += batch_limit) {
        int batch = int(total - base < batch_limit ? total - base : batch_limit);
        const unsigned grid = unsigned(size_t(batch) < grid_limit ? size_t(batch) : grid_limit);
        const size_t elements = size_t(batch) * kLength;
        const float *batch_tiles = device_tiles ? tiles + base * kLength : state.storage->tiles;
        // Rotated HT4/5 calls return the wire payload. The raw tile API
        // continues to return one symbol per byte for differential tests.
        bool packed = device_tiles && bits >= 4;
        void *arguments[] = {&state.storage, &batch_tiles, &beam, &batch, &packed};
        cudaError_t error = cudaSuccess;
        if (bits >= 4 && grid < unsigned(batch)) {
            error = cudaMemsetAsync(&state.storage->next_tile, 0, sizeof(unsigned), state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "reset CUDA HT tile queue");
        }
        if (!device_tiles) {
            error = cudaMemcpyAsync(state.storage->tiles, tiles + base * kLength,
                                    elements * sizeof(float), cudaMemcpyHostToDevice, state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "upload CUDA tile batch");
        }
        // Check this launch's direct status: an earlier recoverable runtime
        // error must not become a false launch failure via cudaGetLastError.
        // Fatal asynchronous device errors still fail; never reset the GPU.
        error = cudaLaunchKernel(kernel, dim3(grid), dim3(kThreads), arguments, 0, state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "launch CUDA beam-search batch");
        error = cudaMemcpyAsync(status.data(), state.storage->status, size_t(batch) * sizeof(TileStatus),
                               cudaMemcpyDeviceToHost, state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "download CUDA tile status");
        const size_t tile_bytes = packed ? 32 * bits : kLength;
        error = cudaMemcpyAsync(codes + base * tile_bytes, state.storage->codes, size_t(batch) * tile_bytes,
                               cudaMemcpyDeviceToHost, state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "download CUDA HT output");
        error = cudaStreamSynchronize(state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "complete CUDA beam-search batch");
        for (int tile = 0; tile < batch; ++tile) {
            if (status[tile].code != 0) {
                std::snprintf(last_error, sizeof(last_error),
                              "CUDA HT%d tile %zu has no finite survivor at pass %d, step %d; "
                              "check nonfinite inputs/codebook or squared-error overflow",
                              bits, base + size_t(tile), status[tile].pass + 1, status[tile].step);
                return -4;
            }
        }
    }
    return 0;
}

cudaError_t copy_i4r_rectangle(void *destination, size_t destination_pitch,
                             const void *source, size_t source_pitch,
                             size_t width, size_t rows, cudaMemcpyKind kind,
                             cudaStream_t stream) {
    if (destination_pitch == width && source_pitch == width)
        return cudaMemcpyAsync(destination, source, width * rows, kind, stream);
    // Only widths above the 32768-column workspace need strided copies.
    // Row copies avoid cudaMemcpy2D's device-dependent pitch ceiling for an
    // otherwise valid arbitrarily wide host matrix. Ordinary bands use the
    // single contiguous transfer above, not one transfer per rotation tile.
    for (size_t row = 0; row < rows; ++row) {
        const cudaError_t error = cudaMemcpyAsync(
            static_cast<uint8_t *>(destination) + row * destination_pitch,
            static_cast<const uint8_t *>(source) + row * source_pitch, width, kind, stream);
        if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
}

int encode_i4r(Context &state, const float *source, const float *su, const float *sv,
               uint8_t *codes, uint8_t *scales, int bands, int cols) {
    const int allocation = state.ensure_i4r_encoder();
    if (allocation != 0) return allocation;
    I4rStorage *storage = state.i4r_storage;
    const size_t full_cols = size_t(cols);
    const size_t width_limit = full_cols < size_t(kI4rBlocks * 128)
        ? full_cols : size_t(kI4rBlocks * 128);
    const size_t band_limit = kI4rBlocks / (width_limit / 128);
    bool scale_failed = false;
    size_t scale_band = 0;
    size_t scale_col = 0;
    for (size_t band_base = 0; band_base < size_t(bands);) {
        const size_t remaining = size_t(bands) - band_base;
        const size_t batch_bands = remaining < band_limit ? remaining : band_limit;
        const size_t rows = batch_bands * 128;
        for (size_t col_base = 0; col_base < full_cols; col_base += width_limit) {
            const size_t width = full_cols - col_base < width_limit
                ? full_cols - col_base : width_limit;
            int batch_cols = int(width);
            cudaError_t error = cudaMemsetAsync(&storage->status, 0, sizeof(I4rStatus), state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "clear CUDA I4R batch status");
            error = cudaMemcpyAsync(storage->su, su + col_base, width * sizeof(float),
                                    cudaMemcpyHostToDevice, state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "upload CUDA I4R input signs");
            error = cudaMemcpyAsync(storage->sv, sv + band_base * 128, rows * sizeof(float),
                                    cudaMemcpyHostToDevice, state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "upload CUDA I4R output signs");
            error = copy_i4r_rectangle(storage->values, width * sizeof(float),
                source + band_base * 128 * full_cols + col_base, full_cols * sizeof(float),
                width * sizeof(float), rows, cudaMemcpyHostToDevice, state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "upload CUDA I4R source rectangle");
            void *axis_arguments[] = {&storage, &batch_cols};
            error = cudaLaunchKernel(reinterpret_cast<const void *>(i4r_forward_rows),
                dim3(unsigned(width / 128), unsigned(rows / 16)), dim3(kThreads),
                axis_arguments, 0, state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "launch CUDA I4R row butterflies");
            error = cudaLaunchKernel(reinterpret_cast<const void *>(i4r_forward_columns),
                dim3(unsigned(width / 16), unsigned(batch_bands)), dim3(kThreads),
                axis_arguments, 0, state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "launch CUDA I4R column butterflies");
            if (!scale_failed) {
                void *quantize_arguments[] = {&storage};
                error = cudaLaunchKernel(reinterpret_cast<const void *>(i4r_quantize),
                    dim3(unsigned(rows * width / 128 / kI4rGroups)), dim3(kI4rThreads),
                    quantize_arguments, 0, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "launch CUDA I4R exact quantizer");
                error = copy_i4r_rectangle(codes + band_base * 128 * (full_cols / 2) + col_base / 2,
                    full_cols / 2, storage->codes, width / 2, width / 2, rows,
                    cudaMemcpyDeviceToHost, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "download CUDA I4R codes");
                error = copy_i4r_rectangle(scales + band_base * 128 * (full_cols / 64) + col_base / 64,
                    full_cols / 64, storage->scales, width / 64, width / 64, rows,
                    cudaMemcpyDeviceToHost, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "download CUDA I4R half scales");
            }
            // Context-owned status outlives every failed asynchronous copy
            // while with_context drains the stream before releasing callers.
            error = cudaMemcpyAsync(&state.i4r_status, &storage->status, sizeof(I4rStatus),
                                    cudaMemcpyDeviceToHost, state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "download CUDA I4R batch status");
            error = cudaStreamSynchronize(state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "complete CUDA I4R batch");
            if (state.i4r_status.rotation_overflow) {
                std::snprintf(last_error, sizeof(last_error),
                    "CUDA I4R rotation overflows f32 in band rectangle starting at band %zu, column %zu; "
                    "reduce source magnitude before encoding", band_base, col_base);
                return -4;
            }
            if (!scale_failed && state.i4r_status.scale_overflow) {
                scale_failed = true;
                scale_band = band_base;
                scale_col = col_base;
                // CPU rotation validates the entire request before checking
                // any half scales. Continue rotation only, so a later f32
                // overflow retains that error category across chunk borders.
            }
        }
        band_base += batch_bands;
    }
    if (scale_failed) {
        std::snprintf(last_error, sizeof(last_error),
            "CUDA I4R quantization scale exceeds finite f16 range in band rectangle starting at "
            "band %zu, column %zu; value cannot be represented as a finite f16", scale_band, scale_col);
        return -4;
    }
    return 0;
}

int encode_q4(Context &state, const float *source, const Q4Params &params,
              uint8_t *codes, uint16_t *scales, size_t groups) {
    const int allocation = state.ensure_q4_encoder();
    if (allocation != 0) return allocation;
    Q4Storage *storage = state.q4_storage;
    for (size_t base = 0; base < groups; base += size_t(kQ4Groups)) {
        int batch = int(groups - base < size_t(kQ4Groups) ? groups - base : size_t(kQ4Groups));
        cudaError_t error = cudaMemsetAsync(&storage->scale_overflow, 0, sizeof(unsigned), state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "clear CUDA Q4C-P batch status");
        error = cudaMemcpyAsync(storage->values, source + base * kQ4Group,
                                size_t(batch) * kQ4Group * sizeof(float), cudaMemcpyHostToDevice, state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "upload CUDA Q4C-P source groups");
        void *arguments[] = {&storage, const_cast<Q4Params *>(&params), &batch};
        error = cudaLaunchKernel(reinterpret_cast<const void *>(q4_quantize),
            dim3(unsigned((batch + kQ4Threads - 1) / kQ4Threads)), dim3(kQ4Threads),
            arguments, 0, state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "launch CUDA Q4C-P quantizer");
        error = cudaMemcpyAsync(&state.q4_status, &storage->scale_overflow, sizeof(unsigned),
                                cudaMemcpyDeviceToHost, state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "download CUDA Q4C-P batch status");
        error = cudaMemcpyAsync(codes + base * (kQ4Group / 2), storage->codes,
                                size_t(batch) * (kQ4Group / 2), cudaMemcpyDeviceToHost, state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "download CUDA Q4C-P codes");
        error = cudaMemcpyAsync(scales + base, storage->scales, size_t(batch) * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "download CUDA Q4C-P half scales");
        error = cudaStreamSynchronize(state.stream);
        if (error != cudaSuccess) return cuda_failure(error, "complete CUDA Q4C-P batch");
        if (state.q4_status) {
            std::snprintf(last_error, sizeof(last_error),
                "CUDA Q4C-P quantization scale exceeds finite f16 range in group batch starting at group %zu",
                base);
            return kQ4ScaleOverflow;
        }
    }
    return 0;
}

constexpr int kHtRotationOverflow = -6;

// Rotate one or two (gate/up) source parts on the GPU into trellis tile
// order, then run the unchanged trellis search on those device tiles.
int encode_ht_rows(Context &state, const float *const *sources, const float *su,
                   const float *const *svs, int parts, const float *codebook, uint8_t *symbols,
                   int bands, int cols, int beam, int bits) {
    const bool optional = &state != &context();
    const size_t full_cols = size_t(cols);
    const size_t values = size_t(parts) * size_t(bands) * 128 * full_cols;
    if (optional && !state.budget.paired_rotation(values)) return kUseSerialRotation;
    const int allocation = state.ensure_i4r_encoder(optional);
    if (allocation != 0) return allocation;
    if (state.ht_tiles_capacity < values) {
        if (state.ht_tiles) {
            const cudaError_t error = cudaStreamSynchronize(state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "drain before growing CUDA HT tiles");
            cudaFree(state.ht_tiles);
            state.ht_tiles = nullptr;
            state.ht_tiles_capacity = 0;
        }
        const cudaError_t error = cudaMalloc(reinterpret_cast<void **>(&state.ht_tiles), values * sizeof(float));
        if (error != cudaSuccess) {
            state.ht_tiles = nullptr;
            if (optional && error == cudaErrorMemoryAllocation) {
                state.budget.bytes = 0;
                const cudaError_t released = cudaFree(state.i4r_storage);
                if (released != cudaSuccess) return cuda_failure(released, "release optional rotation scratch");
                state.i4r_storage = nullptr;
                return kUseSerialRotation;
            }
            return cuda_failure(error, "allocate CUDA HT rotated tiles");
        }
        state.ht_tiles_capacity = values;
    }
    I4rStorage *storage = state.i4r_storage;
    const size_t width_limit = full_cols < size_t(kI4rBlocks * 128) ? full_cols : size_t(kI4rBlocks * 128);
    const size_t band_limit = kI4rBlocks / (width_limit / 128);
    const int row_tiles = parts == 2 ? 16 : 8;
    cudaError_t error = cudaMemsetAsync(&storage->status, 0, sizeof(I4rStatus), state.stream);
    if (error != cudaSuccess) return cuda_failure(error, "clear CUDA HT rotation status");
    for (int part = 0; part < parts; ++part) {
        int tile_offset = part * 8;
        for (size_t band_base = 0; band_base < size_t(bands);) {
            const size_t remaining = size_t(bands) - band_base;
            const size_t batch_bands = remaining < band_limit ? remaining : band_limit;
            const size_t rows = batch_bands * 128;
            for (size_t col_base = 0; col_base < full_cols; col_base += width_limit) {
                const size_t width = full_cols - col_base < width_limit ? full_cols - col_base : width_limit;
                int batch_cols = int(width);
                int row_offset = int(band_base * 128);
                int col_offset = int(col_base);
                int all_cols = cols;
                int tiles_per_row = row_tiles;
                error = cudaMemcpyAsync(storage->su, su + col_base, width * sizeof(float),
                                        cudaMemcpyHostToDevice, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "upload CUDA HT input signs");
                error = cudaMemcpyAsync(storage->sv, svs[part] + band_base * 128, rows * sizeof(float),
                                        cudaMemcpyHostToDevice, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "upload CUDA HT row scales");
                error = copy_i4r_rectangle(storage->values, width * sizeof(float),
                    sources[part] + band_base * 128 * full_cols + col_base, full_cols * sizeof(float),
                    width * sizeof(float), rows, cudaMemcpyHostToDevice, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "upload CUDA HT source rectangle");
                void *row_arguments[] = {&storage, &batch_cols};
                error = cudaLaunchKernel(reinterpret_cast<const void *>(ht_forward_rows),
                    dim3(unsigned(width / 128), unsigned(rows / 16)), dim3(kThreads),
                    row_arguments, 0, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "launch CUDA HT row butterflies");
                void *column_arguments[] = {&storage, &state.ht_tiles, &batch_cols, &row_offset,
                                            &col_offset, &all_cols, &tiles_per_row, &tile_offset};
                error = cudaLaunchKernel(reinterpret_cast<const void *>(ht_forward_columns),
                    dim3(unsigned(width / 16), unsigned(batch_bands)), dim3(kThreads),
                    column_arguments, 0, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "launch CUDA HT column butterflies");
            }
            band_base += batch_bands;
        }
    }
    error = cudaMemcpyAsync(&state.i4r_status, &storage->status, sizeof(I4rStatus),
                            cudaMemcpyDeviceToHost, state.stream);
    if (error != cudaSuccess) return cuda_failure(error, "download CUDA HT rotation status");
    error = cudaStreamSynchronize(state.stream);
    if (error != cudaSuccess) return cuda_failure(error, "complete CUDA HT rotation");
    if (state.i4r_status.rotation_overflow)
        return fail(kHtRotationOverflow, "CUDA HT rotation rejected the input; rerun on CPU for the exact error");
    auto search = [&](Context &trellis) {
        return encode(trellis, state.ht_tiles, codebook, symbols, int(values / kLength), beam, bits, true);
    };
    // The rotation lane remains locked until its tiles have been consumed.
    // Only the trellis arena is serialized; another lane can already rotate.
    return &state == &context() ? search(state) : with_context(search);
}

cudaError_t copy_decode_rectangle(void *destination, size_t destination_pitch,
                                const void *source, size_t source_pitch,
                                size_t width, size_t rows, cudaMemcpyKind kind,
                                cudaStream_t stream) {
    if (destination_pitch == width && source_pitch == width)
        return cudaMemcpyAsync(destination, source, width * rows, kind, stream);
    return cudaMemcpy2DAsync(destination, destination_pitch, source, source_pitch,
                            width, rows, kind, stream);
}

int decode_axes(DecodeStorage *storage, const void *row_kernel, int batch_cols, size_t rows,
                int row_tiles, int tile_offset, int per_band_su, cudaStream_t stream) {
    void *row_arguments[] = {&storage, &batch_cols, &row_tiles, &tile_offset};
    cudaError_t error = cudaLaunchKernel(row_kernel, dim3(unsigned(batch_cols / 128), unsigned(rows / 16)),
                                        dim3(kThreads), row_arguments, 0, stream);
    if (error != cudaSuccess) return cuda_failure(error, "launch CUDA verifier row butterflies");
    void *column_arguments[] = {&storage, &batch_cols, &per_band_su};
    error = cudaLaunchKernel(reinterpret_cast<const void *>(decode_column_axis),
        dim3(unsigned(batch_cols / 16), unsigned(rows / 128)), dim3(kThreads), column_arguments, 0, stream);
    return error == cudaSuccess ? 0 : cuda_failure(error, "launch CUDA verifier column butterflies");
}

int decode_pair_pipeline(Context &state, const uint8_t *bytes, const float *su, const float *sv,
                         float *output, int bands, int cols, int bits, const void *row_kernel) {
    PairPipeline &pipe = state.pairs;
    const int capacity = kDecodeValues / 256 / cols;
    const int chunk = (bands + 1) / 2 < capacity ? (bands + 1) / 2 : capacity;
    size_t pending[2] = {}, offsets[2] = {};
    auto finish = [&](int lane) {
        if (!pending[lane]) return 0;
        const cudaError_t error = cudaEventSynchronize(pipe.ready[lane]);
        if (error != cudaSuccess) return cuda_failure(error, "complete paired CUDA decode");
        std::memcpy(output + offsets[lane], pipe.host[lane]->output, pending[lane] * sizeof(float));
        pending[lane] = 0;
        return 0;
    };
    if (!pipe.extra_table_valid) {
        const cudaError_t error = cudaMemcpyAsync(pipe.extra->codebook, state.decode_cached_codebook.data(),
            sizeof(pipe.extra->codebook), cudaMemcpyHostToDevice, pipe.stream);
        if (error != cudaSuccess) return cuda_failure(error, "upload paired verifier codebook");
        pipe.extra_table_valid = true;
    }
    int lane = 0;
    for (int base = 0; base < bands; lane ^= 1) {
        const int waited = finish(lane);
        if (waited) return waited;
        PairStaging *host = pipe.host[lane];
        DecodeStorage *device = lane ? pipe.extra : state.decode_storage;
        cudaStream_t stream = lane ? pipe.stream : state.stream;
        const int take = chunk < bands - base ? chunk : bands - base;
        const size_t rows = size_t(take) * 256;
        const size_t count = rows * cols;
        const size_t offset = size_t(base) * 256 * cols;
        const size_t payload = count / 8 * bits;
        std::memcpy(host->payload, bytes + offset / 8 * bits, payload);
        cudaError_t error = cudaMemcpyAsync(device->payload, host->payload, payload, cudaMemcpyHostToDevice, stream);
        if (error == cudaSuccess)
            error = host->rotations.upload(device, su, cols, sv + size_t(base) * 256, rows, stream);
        if (error != cudaSuccess) return cuda_failure(error, "stage paired CUDA input");
        const int launched = decode_axes(device, row_kernel, cols, rows, 16, -1, 0, stream);
        if (launched) return launched;
        error = cudaMemcpyAsync(host->output, device->output, count * sizeof(float), cudaMemcpyDeviceToHost, stream);
        if (error == cudaSuccess) error = cudaEventRecord(pipe.ready[lane], stream);
        if (error != cudaSuccess) return cuda_failure(error, "queue paired CUDA output");
        pending[lane] = count;
        offsets[lane] = offset;
        base += take;
    }
    const int first = finish(lane);
    return first ? first : finish(lane ^ 1);
}

int decode(Context &state, const uint8_t *bytes, const uint16_t *scales,
           const float *codebook, const float *su, const float *sv, float *output,
           int bands, int cols, int bits, int row_tiles, int tile_offset) {
    const int allocation = state.ensure_decoder();
    if (allocation != 0) return allocation;
    DecodeStorage *storage = state.decode_storage;
    if (bits != 0) {
        const size_t bytes_count = sizeof(state.decode_cached_codebook);
        if (!state.decode_codebook_valid
            || std::memcmp(codebook, state.decode_cached_codebook.data(), bytes_count) != 0) {
            // Verification supplies its own independent codebook. Never use
            // the encoder's cache, nor assume stable pointer means stable data.
            std::memcpy(state.decode_cached_codebook.data(), codebook, bytes_count);
            const cudaError_t error = cudaMemcpyAsync(storage->codebook,
                state.decode_cached_codebook.data(), bytes_count, cudaMemcpyHostToDevice, state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "upload CUDA verifier codebook");
            state.decode_codebook_valid = true;
            state.pairs.extra_table_valid = false;
        }
    }
    const size_t full_cols = size_t(cols);
    const size_t column_bytes = size_t(row_tiles) * size_t(32 * bits);
    // Paired HT5 stages both projections: 20 KiB of input per 16K outputs.
    const size_t payload_per_block = bits == 0 ? 128 * 128 / 2 : (128 / 16) * column_bytes;
    const size_t payload_blocks = sizeof(storage->payload) / payload_per_block;
    const size_t band_rows = tile_offset < 0 ? 256 : 128;
    const size_t output_blocks = kDecodeBlocks * 128 / band_rows;
    const size_t block_limit = payload_blocks < output_blocks ? payload_blocks : output_blocks;
    const size_t width_limit = full_cols < block_limit * 128 ? full_cols : block_limit * 128;
    const size_t band_limit = block_limit / (width_limit / 128);
    int per_band_su = bits != 0 && tile_offset >= 0;
    const void *row_kernel = bits == 0 ? reinterpret_cast<const void *>(decode_row_axis<0>)
        : bits == 2 ? reinterpret_cast<const void *>(decode_row_axis<2>)
        : bits == 3 ? reinterpret_cast<const void *>(decode_row_axis<3>)
        : bits == 4 ? reinterpret_cast<const void *>(decode_row_axis<4>)
        : reinterpret_cast<const void *>(decode_row_axis<5>);
    if (tile_offset < 0 && bands > 1 && full_cols <= width_limit && state.budget.paired_decode()) {
        const int setup = state.pairs.ensure();
        if (setup) return setup;
        if (state.pairs.extra)
            return decode_pair_pipeline(state, bytes, su, sv, output, bands, cols, bits, row_kernel);
    }
    for (size_t band_base = 0; band_base < size_t(bands);) {
        const size_t remaining = size_t(bands) - band_base;
        const size_t batch_bands = remaining < band_limit ? remaining : band_limit;
        const size_t rows = batch_bands * band_rows;
        for (size_t col_base = 0; col_base < full_cols; col_base += width_limit) {
            const size_t width = full_cols - col_base < width_limit
                ? full_cols - col_base : width_limit;
            int batch_cols = int(width);
            // A horizontally split rectangle always contains one band.
            // Otherwise whole bands and their per-band metadata are contiguous.
            const float *input_su = su + (per_band_su ? band_base * full_cols : 0) + col_base;
            // Once pinned staging exists it owns lane zero's snapshot even
            // for intervening dense HT or I4R calls on the same storage.
            auto &rotations = state.pairs.host[0]
                ? state.pairs.host[0]->rotations : state.single_rotations;
            cudaError_t error = rotations.upload(storage, input_su, width * (per_band_su ? batch_bands : 1),
                                                sv + band_base * band_rows, rows, state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "upload CUDA verifier rotations");
            if (bits == 0) {
                error = copy_decode_rectangle(storage->payload, width / 2,
                    bytes + band_base * 128 * (full_cols / 2) + col_base / 2, full_cols / 2,
                    width / 2, rows, cudaMemcpyHostToDevice, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "upload CUDA I4R codes");
                // The ABI's half words are little-endian bytes; the host may
                // supply an unaligned byte plane. No host uint16_t dereference.
                const uint8_t *scale_bytes = reinterpret_cast<const uint8_t *>(scales);
                error = copy_decode_rectangle(storage->scales, width / 64,
                    scale_bytes + band_base * 128 * (full_cols / 64) + col_base / 64,
                    full_cols / 64, width / 64, rows, cudaMemcpyHostToDevice, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "upload CUDA I4R scales");
            } else {
                const size_t offset = (band_base * (full_cols / 16) + col_base / 16) * column_bytes;
                error = cudaMemcpyAsync(storage->payload, bytes + offset,
                    batch_bands * (width / 16) * column_bytes, cudaMemcpyHostToDevice, state.stream);
                if (error != cudaSuccess) return cuda_failure(error, "upload CUDA HT verifier tiles");
            }
            const int launched = decode_axes(storage, row_kernel, batch_cols, rows, row_tiles,
                                             tile_offset, per_band_su, state.stream);
            if (launched) return launched;
            error = copy_decode_rectangle(output + band_base * band_rows * full_cols + col_base,
                full_cols * sizeof(float), storage->output, width * sizeof(float),
                width * sizeof(float), rows, cudaMemcpyDeviceToHost, state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "download CUDA verifier values");
            error = cudaStreamSynchronize(state.stream);
            if (error != cudaSuccess) return cuda_failure(error, "complete CUDA verifier batch");
        }
        band_base += batch_bands;
    }
    return 0;
}

int decode_extent(int bands, int cols, size_t &values) {
    if (bands <= 0 || cols <= 0 || cols % 128 != 0)
        return fail(-1, "CUDA decode requires positive bands and a positive multiple-of-128 column count");
    if (size_t(bands) > std::numeric_limits<size_t>::max() / 128 / size_t(cols) / sizeof(float))
        return fail(-1, "CUDA decode shape overflows the host address space");
    values = size_t(bands) * 128 * size_t(cols);
    return 0;
}
} // namespace

// Error text is per calling thread, valid until its next encode/decode/preflight.
// Failures may leave a partial output buffer; callers must discard it.
extern "C" const char *ht_cuda_last_error() {
    return last_error;
}

extern "C" int ht_cuda_preflight() {
    last_error[0] = '\0';
    // Initializes device, low-priority stream and the fixed workspace only;
    // no encode or large kernel is run by preflight.
    return with_context([](Context &state) { return state.ensure_encoder(); });
}

extern "C" int ht_encode_bits_cuda(const float *tiles, const float *codebook,
                                   uint8_t *codes, int count, int beam, int bits) {
    last_error[0] = '\0';
    if (!is_ht_width(bits)) return fail(-1, "CUDA HT bits must be 2..5");
    if (beam < 1 || beam > kMaxBeam)
        return fail(-1, "CUDA HT beam must be 1..256; exact beam 0 and larger beams are CPU-only");
    if (count < 0) return fail(-1, "CUDA HT tile count must be nonnegative");
    if (count == 0) return 0;
    if (!tiles || !codebook || !codes)
        return fail(-1, "CUDA HT nonempty input requires nonnull tiles, codebook and codes");
    if (size_t(count) > std::numeric_limits<size_t>::max() / kLength / sizeof(float))
        return fail(-1, "CUDA HT tile count overflows the host address space");
    const size_t elements = size_t(count) * kLength;
    if (address_overflows(tiles, elements * sizeof(float)) ||
        address_overflows(codes, elements) || address_overflows(codebook, kStates * sizeof(float)))
        return fail(-1, "CUDA HT buffer extent overflows the host address space");
    return with_context([&](Context &state) {
        return encode(state, tiles, codebook, codes, count, beam, bits);
    });
}

// parts == 1: one or more complete 128-row bands (row_tiles 8).
// parts == 2: matching gate and up bands sharing su (row_tiles 16, up at 8).
// HT4/5 return 128/160 packed bytes per tile; HT2/3 return 256 symbols.
// Returns -6 when the rotation is invalid; callers rerun the CPU reference.
extern "C" int hgn_cuda_encode_ht(const float *const *sources, const float *su,
                                  const float *const *svs, int parts, const float *codebook,
                                  uint8_t *symbols, int bands, int cols, int beam, int bits) {
    last_error[0] = '\0';
    if (!is_ht_width(bits)) return fail(-1, "CUDA HT bits must be 2..5");
    if (beam < 1 || beam > kMaxBeam)
        return fail(-1, "CUDA HT beam must be 1..256; exact beam 0 and larger beams are CPU-only");
    if ((parts != 1 && parts != 2) || bands <= 0 || cols <= 0 || cols % 128 != 0)
        return fail(-1, "CUDA HT encode requires complete bands");
    if (!sources || !su || !svs || !codebook || !symbols)
        return fail(-1, "CUDA HT encode requires nonnull buffers");
    if (size_t(bands) * size_t(parts) > size_t(std::numeric_limits<int>::max()) / 128 / size_t(cols))
        return fail(-1, "CUDA HT encode shape exceeds the native index range");
    for (int part = 0; part < parts; ++part)
        if (!sources[part] || !svs[part]) return fail(-1, "CUDA HT encode requires nonnull part buffers");
    auto run = [&](Context &state) {
        return encode_ht_rows(state, sources, su, svs, parts, codebook, symbols, bands, cols, beam, bits);
    };
    if (bits >= 4 && parts == 2) {
        // Each lane owns a distinct stream, FP64 scratch, status and rotated
        // tiles. Always lock lane -> main, never reverse the order.
        static Context rotations[2];
        static std::atomic<unsigned> next{0};
        return with_context([&](Context &lane) {
            const int result = run(lane);
            return result == kUseSerialRotation ? with_context(run) : result;
        }, rotations[next.fetch_add(1, std::memory_order_relaxed) % 2]);
    }
    return with_context(run);
}

extern "C" int hgn_cuda_i4r_preflight() {
    last_error[0] = '\0';
    // Resolve kernels through the common guarded context, but allocate only
    // I4R storage: this backend is independent of HT beam/encoder selection.
    return with_context([](Context &state) { return state.ensure_i4r_encoder(); });
}

extern "C" int hgn_cuda_encode_i4r(const float *source, const float *su, const float *sv,
                                 uint8_t *codes, uint8_t *scales, int bands, int cols) {
    last_error[0] = '\0';
    if (bands <= 0 || cols <= 0 || cols % 128 != 0)
        return fail(-1, "CUDA I4R encode requires positive bands and a positive multiple-of-128 column count");
    if (size_t(bands) > std::numeric_limits<size_t>::max() / 128 / size_t(cols) / sizeof(float))
        return fail(-1, "CUDA I4R encode shape overflows the host address space");
    if (!source || !su || !sv || !codes || !scales)
        return fail(-1, "CUDA I4R encode requires nonnull buffers");
    const size_t values = size_t(bands) * 128 * size_t(cols);
    if (address_overflows(source, values * sizeof(float))
        || address_overflows(su, size_t(cols) * sizeof(float))
        || address_overflows(sv, size_t(bands) * 128 * sizeof(float))
        || address_overflows(codes, values / 2) || address_overflows(scales, values / 64))
        return fail(-1, "CUDA I4R encode buffer extent overflows the host address space");
    return with_context([&](Context &state) {
        return encode_i4r(state, source, su, sv, codes, scales, bands, cols);
    });
}

extern "C" int hgn_cuda_q4cp_preflight() {
    last_error[0] = '\0';
    return with_context([](Context &state) { return state.ensure_q4_encoder(); });
}

// codebook: 16 strictly increasing finite values; midpoints: the 15 host-rounded
// binary32 midpoints. codes receive groups*16 bytes and scales groups half
// words in group order. Returns -6 when a candidate scale is not a finite
// half; callers rerun the CPU reference for its exact error.
extern "C" int hgn_cuda_encode_q4cp(const float *source, const float *codebook,
                                   const float *midpoints, uint8_t *codes, uint16_t *scales,
                                   size_t groups) {
    last_error[0] = '\0';
    if (groups == 0) return 0;
    if (!source || !codebook || !midpoints || !codes || !scales)
        return fail(-1, "CUDA Q4C-P encode requires nonnull buffers");
    if (groups > std::numeric_limits<size_t>::max() / kQ4Group / sizeof(float))
        return fail(-1, "CUDA Q4C-P encode shape overflows the host address space");
    if (address_overflows(source, groups * kQ4Group * sizeof(float))
        || address_overflows(codes, groups * (kQ4Group / 2))
        || address_overflows(scales, groups * sizeof(uint16_t)))
        return fail(-1, "CUDA Q4C-P encode buffer extent overflows the host address space");
    Q4Params params{};
    std::memcpy(params.codebook, codebook, sizeof(params.codebook));
    std::memcpy(params.midpoints, midpoints, sizeof(params.midpoints));
    for (int index = 0; index < 16; ++index)
        if (!std::isfinite(params.codebook[index]) || (index > 0 && !(params.codebook[index - 1] < params.codebook[index])))
            return fail(-1, "CUDA Q4C-P codebook must be finite and strictly increasing");
    const float low = std::fabs(params.codebook[0]);
    const float high = std::fabs(params.codebook[15]);
    params.cmax = low > high ? low : high;
    return with_context([&](Context &state) {
        return encode_q4(state, source, params, codes, scales, groups);
    });
}

extern "C" int hgn_cuda_decode_preflight() {
    last_error[0] = '\0';
    // Allocate only the bounded decoder workspace; never the encoder's beam
    // storage, and never launch a kernel merely to discover availability.
    return with_context([](Context &state) { return state.ensure_decoder(); });
}

extern "C" int hgn_cuda_decode_i4r(const uint8_t *codes, const uint16_t *scales,
                                  const float *su, const float *sv, float *out,
                                  int bands, int cols) {
    last_error[0] = '\0';
    size_t values = 0;
    const int shape = decode_extent(bands, cols, values);
    if (shape != 0) return shape;
    if (!codes || !scales || !su || !sv || !out)
        return fail(-1, "CUDA I4R decode requires nonnull buffers");
    if (address_overflows(codes, values / 2) || address_overflows(scales, values / 64)
        || address_overflows(su, size_t(cols) * sizeof(float))
        || address_overflows(sv, size_t(bands) * 128 * sizeof(float))
        || address_overflows(out, values * sizeof(float)))
        return fail(-1, "CUDA I4R decode buffer extent overflows the host address space");
    return with_context([&](Context &state) {
        return decode(state, codes, scales, nullptr, su, sv, out, bands, cols, 0, 8, 0);
    });
}

// All paired projections share one input rotation. sv and output are
// interleaved in 128-row gate, up order, just like the verification loop.
extern "C" int hgn_cuda_decode_pairs(const uint8_t *bytes, const float *codebook,
                                     const float *su, const float *sv, float *out,
                                     int pairs, int cols, int bits) {
    last_error[0] = '\0';
    if (!is_ht_width(bits) || pairs <= 0 || pairs > std::numeric_limits<int>::max() / 2)
        return fail(-1, "invalid CUDA paired HT geometry");
    size_t values = 0;
    const int shape = decode_extent(2 * pairs, cols, values);
    if (shape != 0) return shape;
    if (!bytes || !codebook || !su || !sv || !out)
        return fail(-1, "CUDA paired HT decode requires nonnull buffers");
    if (address_overflows(bytes, values / 8 * bits) || address_overflows(out, values * sizeof(float))
        || address_overflows(su, size_t(cols) * sizeof(float))
        || address_overflows(sv, size_t(pairs) * 256 * sizeof(float))
        || address_overflows(codebook, kStates * sizeof(float)))
        return fail(-1, "CUDA paired HT buffer extent overflows the host address space");
    return with_context([&](Context &state) {
        return decode(state, bytes, nullptr, codebook, su, sv, out, pairs, cols, bits, 16, -1);
    });
}

extern "C" int hgn_cuda_decode_ht(const uint8_t *bytes, const float *codebook,
                                 const float *su, const float *sv, float *out,
                                 int bands, int cols, int bits, int row_tiles, int tile_offset) {
    last_error[0] = '\0';
    if (!is_ht_width(bits)) return fail(-1, "invalid HT verifier width");
    if (!((row_tiles == 8 && tile_offset == 0)
          || (row_tiles == 16 && (tile_offset == 0 || tile_offset == 8))))
        return fail(-1, "invalid HT verifier tile geometry");
    size_t values = 0;
    const int shape = decode_extent(bands, cols, values);
    if (shape != 0) return shape;
    if (!bytes || !codebook || !su || !sv || !out)
        return fail(-1, "CUDA HT decode requires nonnull buffers");
    const size_t payload_bytes = size_t(bands) * (size_t(cols) / 16) * size_t(row_tiles) * size_t(32 * bits);
    if (address_overflows(bytes, payload_bytes)
        || address_overflows(codebook, kStates * sizeof(float))
        || address_overflows(su, size_t(bands) * size_t(cols) * sizeof(float))
        || address_overflows(sv, size_t(bands) * 128 * sizeof(float))
        || address_overflows(out, values * sizeof(float)))
        return fail(-1, "CUDA HT decode buffer extent overflows the host address space");
    return with_context([&](Context &state) {
        return decode(state, bytes, nullptr, codebook, su, sv, out, bands, cols, bits, row_tiles, tile_offset);
    });
}
