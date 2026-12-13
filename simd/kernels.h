// SIMD kernels of vcm: one table per instruction set, selected at run time.
#ifndef VCM_KERNELS_H_
#define VCM_KERNELS_H_

#include <cstddef>
#include <cstdint>

namespace vcm {

// Values of the opt setting: -1 picks the best set the CPU supports.
enum Isa { ISA_C = 0, ISA_SSE2 = 1, ISA_SSE41 = 2, ISA_AVX = 3, ISA_AVX2 = 4, ISA_NEON = 5 };

// Row kernels handle the leading samples of a row in whole vectors and return how many they did (the caller's C++ loop does the rest); a null entry means there is no kernel.
template <typename T>
struct TypedKernels {
	// Veed, along the width: wp[j] = sum of sp[j + i] * kr[i]
	int (*veedH)(T *wp, const T *sp, const float *kr, int span, int n);
	// Veed, along the height: the source limited to low below and high above the smoothed value of the row
	int (*veedV)(T *dp, const T *sp, float val, int n, T low, T high);
	// Variance: mean and variance of an xgrid * ygrid window, output written at the window centre
	int (*variance)(T *dp, const T *sp, ptrdiff_t pitch, float gvarsq, int xgrid, int ygrid, int n);
	// MBlur: mean of the samples at the given offsets
	int (*meanOffsets)(T *dp, const T *sp, const int *offsets, int count, int n);
	// Mean: mean of the neighbours, used where it is within the tolerance of the sample (integer formats)
	int (*meanTol)(T *dp, const T *sp, const int *offsets, int count, float tol, int n);
	// GBlur, along the height: dp[j + (ksize / 2) * pitch] = sum of dp[j + k * pitch] * kern[k]
	int (*gblurV)(T *dp, ptrdiff_t pitch, const float *kern, int ksize, int n);
	// GBlur, along the width, for a block of rows (returns the rows done, scratch holds 8 * wd floats): dp[w + ksize / 2] = sum of dp[w + k] * kern[k], w ascending
	int (*gblurH)(T *dp, ptrdiff_t pitch, const float *kern, int ksize, int wd, int rows, float *scratch);
	// StepFilter: mean of the seg samples starting at each position, then the additive or multiplicative correction of the segment centre
	int (*stepSegment)(T *dp, const T *sp, int seg, float corr, T min, T max, bool add, bool limit, int n);
	// Median: 3 x 3 stage of the adaptive median (integer formats, lo and hi are the format limits); flags[j] is set where the C++ code must handle the sample
	int (*median3)(T *wp, const T *fp, const int *lut, T tolr, T lo, T hi, uint8_t *flags, int n);
};

struct Kernels {
	TypedKernels<uint8_t> u8;
	TypedKernels<uint16_t> u16;
	TypedKernels<float> f32;
};

// Table in use.
const Kernels *kernels();
// Selects the instruction set (-1 auto, 0 C++, 1 SSE2, 2 SSE4.1, 3 AVX, 4 AVX2, 5 NEON); returns the set in use, or -1 when the CPU or build lacks it.
int setOpt(int opt);
// Instruction set in use.
int activeOpt();

inline const TypedKernels<uint8_t> *typed(const uint8_t *) { return &kernels()->u8; }
inline const TypedKernels<uint16_t> *typed(const uint16_t *) { return &kernels()->u16; }
inline const TypedKernels<float> *typed(const float *) { return &kernels()->f32; }

extern const Kernels kernels_c;
#if defined(VCM_X86)
extern const Kernels kernels_sse2, kernels_sse41, kernels_avx, kernels_avx2;
#elif defined(VCM_NEON)
extern const Kernels kernels_neon;
#endif

}

#endif
