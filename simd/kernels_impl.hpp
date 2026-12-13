// SIMD kernels, byte-identical to the C++ loops of the filters; each kernel file sets VCM_SIMD_* before including this.
#ifndef VCM_KERNELS_IMPL_HPP_
#define VCM_KERNELS_IMPL_HPP_

#include <cstring>

#include "kernels.h"

#if defined(VCM_SIMD_AVX2)
#include <immintrin.h>
#define VCM_X86_SIMD 1
#elif defined(VCM_SIMD_AVX)
#include <immintrin.h>
#define VCM_X86_SIMD 1
#elif defined(VCM_SIMD_SSE41)
#include <smmintrin.h>
#define VCM_X86_SIMD 1
#elif defined(VCM_SIMD_SSE2)
#include <emmintrin.h>
#define VCM_X86_SIMD 1
#elif defined(VCM_SIMD_NEON)
#include <arm_neon.h>
#else
#error "no instruction set selected"
#endif

namespace vcm {
namespace {

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Vector layer: VF holds VN float lanes, VI VN int32 lanes, VM a lane mask; every lane runs the operations of the C++ code in the same order without fused multiply-add.

#if defined(VCM_SIMD_AVX2)

typedef __m256 VF;
typedef __m256i VI;
typedef __m256 VM;
enum { VN = 8 };

inline VF f_set1(float x) { return _mm256_set1_ps(x); }
inline VF f_zero() { return _mm256_setzero_ps(); }
inline VF f_load(const float *p) { return _mm256_loadu_ps(p); }
inline void f_store(float *p, VF v) { _mm256_storeu_ps(p, v); }
inline VF f_add(VF a, VF b) { return _mm256_add_ps(a, b); }
inline VF f_sub(VF a, VF b) { return _mm256_sub_ps(a, b); }
inline VF f_mul(VF a, VF b) { return _mm256_mul_ps(a, b); }
inline VF f_div(VF a, VF b) { return _mm256_div_ps(a, b); }
inline VM f_gt(VF a, VF b) { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
inline VM f_lt(VF a, VF b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
// m ? b : a
inline VF f_blend(VM m, VF a, VF b) { return _mm256_blendv_ps(a, b, m); }
inline VI i_blend(VM m, VI a, VI b) { return _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), m)); }
inline VM m_or(VM a, VM b) { return _mm256_or_ps(a, b); }
inline VM m_andnot(VM a, VM b) { return _mm256_andnot_ps(b, a); }
inline VI i_set1(int x) { return _mm256_set1_epi32(x); }
inline VI i_add(VI a, VI b) { return _mm256_add_epi32(a, b); }
inline VI i_sub(VI a, VI b) { return _mm256_sub_epi32(a, b); }
inline VI i_and(VI a, VI b) { return _mm256_and_si256(a, b); }
inline VI i_abs(VI a) { return _mm256_abs_epi32(a); }
inline VM i_gt(VI a, VI b) { return _mm256_castsi256_ps(_mm256_cmpgt_epi32(a, b)); }
inline VF i2f(VI a) { return _mm256_cvtepi32_ps(a); }
inline VI f2i(VF a) { return _mm256_cvttps_epi32(a); }

inline VI loadI(const uint8_t *p) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p))); }
inline VI loadI(const uint16_t *p) { return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))); }
inline void storeI(uint8_t *p, VI v) {
	const __m256i s = _mm256_shuffle_epi8(v, _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
		0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
	_mm_storel_epi64(reinterpret_cast<__m128i *>(p), _mm_unpacklo_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)));
}
inline void storeI(uint16_t *p, VI v) {
	const __m256i s = _mm256_shuffle_epi8(v, _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
		0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1));
	_mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm_unpacklo_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)));
}

#elif defined(VCM_X86_SIMD)

typedef __m128 VF;
typedef __m128i VI;
typedef __m128 VM;
enum { VN = 4 };

inline VF f_set1(float x) { return _mm_set1_ps(x); }
inline VF f_zero() { return _mm_setzero_ps(); }
inline VF f_load(const float *p) { return _mm_loadu_ps(p); }
inline void f_store(float *p, VF v) { _mm_storeu_ps(p, v); }
inline VF f_add(VF a, VF b) { return _mm_add_ps(a, b); }
inline VF f_sub(VF a, VF b) { return _mm_sub_ps(a, b); }
inline VF f_mul(VF a, VF b) { return _mm_mul_ps(a, b); }
inline VF f_div(VF a, VF b) { return _mm_div_ps(a, b); }
inline VM f_gt(VF a, VF b) { return _mm_cmpgt_ps(a, b); }
inline VM f_lt(VF a, VF b) { return _mm_cmplt_ps(a, b); }
// m ? b : a
inline VF f_blend(VM m, VF a, VF b) { return _mm_or_ps(_mm_and_ps(m, b), _mm_andnot_ps(m, a)); }
inline VI i_blend(VM m, VI a, VI b) { return _mm_castps_si128(f_blend(m, _mm_castsi128_ps(a), _mm_castsi128_ps(b))); }
inline VM m_or(VM a, VM b) { return _mm_or_ps(a, b); }
inline VM m_andnot(VM a, VM b) { return _mm_andnot_ps(b, a); }
inline VI i_set1(int x) { return _mm_set1_epi32(x); }
inline VI i_add(VI a, VI b) { return _mm_add_epi32(a, b); }
inline VI i_sub(VI a, VI b) { return _mm_sub_epi32(a, b); }
inline VI i_and(VI a, VI b) { return _mm_and_si128(a, b); }
inline VI i_abs(VI a) {
	const __m128i s = _mm_srai_epi32(a, 31);
	return _mm_sub_epi32(_mm_xor_si128(a, s), s);
}
inline VM i_gt(VI a, VI b) { return _mm_castsi128_ps(_mm_cmpgt_epi32(a, b)); }
inline VF i2f(VI a) { return _mm_cvtepi32_ps(a); }
inline VI f2i(VF a) { return _mm_cvttps_epi32(a); }

inline VI loadI(const uint8_t *p) {
	int v;
	std::memcpy(&v, p, 4);
	const __m128i z = _mm_setzero_si128();
	return _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(v), z), z);
}
inline VI loadI(const uint16_t *p) {
	return _mm_unpacklo_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)), _mm_setzero_si128());
}
inline void storeI(uint8_t *p, VI v) {
	const __m128i b = _mm_and_si128(v, _mm_set1_epi32(0xFF));
	const int r = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packs_epi32(b, b), b));
	std::memcpy(p, &r, 4);
}
inline void storeI(uint16_t *p, VI v) {
	const __m128i w = _mm_srai_epi32(_mm_slli_epi32(v, 16), 16);
	_mm_storel_epi64(reinterpret_cast<__m128i *>(p), _mm_packs_epi32(w, w));
}

#else

typedef float32x4_t VF;
typedef int32x4_t VI;
typedef uint32x4_t VM;
enum { VN = 4 };

inline VF f_set1(float x) { return vdupq_n_f32(x); }
inline VF f_zero() { return vdupq_n_f32(0.0f); }
inline VF f_load(const float *p) { return vld1q_f32(p); }
inline void f_store(float *p, VF v) { vst1q_f32(p, v); }
inline VF f_add(VF a, VF b) { return vaddq_f32(a, b); }
inline VF f_sub(VF a, VF b) { return vsubq_f32(a, b); }
inline VF f_mul(VF a, VF b) { return vmulq_f32(a, b); }
inline VF f_div(VF a, VF b) { return vdivq_f32(a, b); }
inline VM f_gt(VF a, VF b) { return vcgtq_f32(a, b); }
inline VM f_lt(VF a, VF b) { return vcltq_f32(a, b); }
// m ? b : a
inline VF f_blend(VM m, VF a, VF b) { return vbslq_f32(m, b, a); }
inline VI i_blend(VM m, VI a, VI b) { return vbslq_s32(m, b, a); }
inline VM m_or(VM a, VM b) { return vorrq_u32(a, b); }
inline VM m_andnot(VM a, VM b) { return vbicq_u32(a, b); }
inline VI i_set1(int x) { return vdupq_n_s32(x); }
inline VI i_add(VI a, VI b) { return vaddq_s32(a, b); }
inline VI i_sub(VI a, VI b) { return vsubq_s32(a, b); }
inline VI i_and(VI a, VI b) { return vandq_s32(a, b); }
inline VI i_abs(VI a) { return vabsq_s32(a); }
inline VM i_gt(VI a, VI b) { return vcgtq_s32(a, b); }
inline VF i2f(VI a) { return vcvtq_f32_s32(a); }
// the C++ code converts to unsigned sample types
inline VI f2i(VF a) { return vreinterpretq_s32_u32(vcvtq_u32_f32(a)); }

inline VI loadI(const uint8_t *p) {
	uint32_t v;
	std::memcpy(&v, p, 4);
	return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(v))))));
}
inline VI loadI(const uint16_t *p) { return vreinterpretq_s32_u32(vmovl_u16(vld1_u16(p))); }
inline void storeI(uint8_t *p, VI v) {
	const uint16x4_t w = vmovn_u32(vreinterpretq_u32_s32(v));
	const uint32_t r = vget_lane_u32(vreinterpret_u32_u8(vmovn_u16(vcombine_u16(w, w))), 0);
	std::memcpy(p, &r, 4);
}
inline void storeI(uint16_t *p, VI v) { vst1_u16(p, vmovn_u32(vreinterpretq_u32_s32(v))); }

#endif

// Samples as float lanes.
template <typename T> inline VF loadF(const T *p) { return i2f(loadI(p)); }
inline VF loadF(const float *p) { return f_load(p); }
// Float lanes to samples like a C++ cast: truncated for the integer types.
template <typename T> inline void storeF(T *p, VF v) { storeI(p, f2i(v)); }
inline void storeF(float *p, VF v) { f_store(p, v); }
// What a sample holds after a float value was assigned to it.
inline VF assigned(const uint8_t *, VF v) { return i2f(i_and(f2i(v), i_set1(0xFF))); }
inline VF assigned(const uint16_t *, VF v) { return i2f(i_and(f2i(v), i_set1(0xFFFF))); }
inline VF assigned(const float *, VF v) { return v; }

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Veed

template <typename T>
int veedH(T *wp, const T *sp, const float *kr, int span, int n) {
	int j = 0;
	for (; j + VN <= n; j += VN) {
		VF val = f_zero();
		for (int i = 0; i < span; i++)
			val = f_add(val, f_mul(loadF(sp + j + i), f_set1(kr[i])));
		storeF(wp + j, val);
	}
	return j;
}

template <typename T>
int veedV(T *dp, const T *sp, float value, int n, T low, T high) {
	const VF lowF = f_set1(static_cast<float>(low)), highF = f_set1(static_cast<float>(high));
	const VI lowI = i_set1(low), highI = i_set1(high);
	const VF val = f_set1(value);
	int j = 0;
	for (; j + VN <= n; j += VN) {
		const VI s = loadI(sp + j);
		const VF sf = i2f(s);
		const VM below = f_gt(f_sub(sf, val), lowF);
		const VM above = f_gt(f_sub(val, sf), highF);
		VI r = f2i(val);
		r = i_blend(above, r, i_add(s, highI));
		r = i_blend(below, r, i_sub(s, lowI));
		storeI(dp + j, r);
	}
	return j;
}

int veedVf(float *dp, const float *sp, float value, int n, float low, float high) {
	const VF lowF = f_set1(low), highF = f_set1(high);
	const VF val = f_set1(value);
	int j = 0;
	for (; j + VN <= n; j += VN) {
		const VF s = f_load(sp + j);
		const VM below = f_gt(f_sub(s, val), lowF);
		const VM above = f_gt(f_sub(val, s), highF);
		VF r = val;
		r = f_blend(above, r, f_add(s, highF));
		r = f_blend(below, r, f_sub(s, lowF));
		f_store(dp + j, r);
	}
	return j;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Variance

template <typename T>
int variance(T *dp, const T *sp, ptrdiff_t pitch, float gvarsq, int xgrid, int ygrid, int n) {
	const ptrdiff_t centre = (ygrid / 2) * pitch + xgrid / 2;
	const VF count = f_set1(static_cast<float>(xgrid * ygrid));
	const VF gv = f_set1(gvarsq);
	int j = 0;
	for (; j + VN <= n; j += VN) {
		VF sum = f_zero();
		for (int h = 0; h < ygrid; h++)
			for (int w = 0; w < xgrid; w++)
				sum = f_add(sum, loadF(sp + h * pitch + j + w));
		const VF mean = f_div(sum, count);
		sum = f_zero();
		for (int h = 0; h < ygrid; h++) {
			for (int w = 0; w < xgrid; w++) {
				const VF d = f_sub(loadF(sp + h * pitch + j + w), mean);
				sum = f_add(sum, f_mul(d, d));
			}
		}
		const VF var = f_div(sum, count);
		const VF c = loadF(sp + centre + j);
		const VF edge = f_sub(c, f_div(f_mul(gv, f_sub(c, mean)), var));
		storeF(dp + centre + j, f_blend(f_gt(var, gv), mean, edge));
	}
	return j;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// MBlur and Mean

template <typename T>
int meanOffsets(T *dp, const T *sp, const int *offsets, int count, int n) {
	const VF countF = f_set1(static_cast<float>(count));
	int j = 0;
	for (; j + VN <= n; j += VN) {
		VF sum = f_zero();
		for (int i = 0; i < count; i++)
			sum = f_add(sum, loadF(sp + j + offsets[i]));
		storeF(dp + j, f_div(sum, countF));
	}
	return j;
}

template <typename T>
int meanTol(T *dp, const T *sp, const int *offsets, int count, float tol, int n) {
	const VF countF = f_set1(static_cast<float>(count));
	const VF tolF = f_set1(tol);
	const VI mask = i_set1(sizeof(T) == 1 ? 0xFF : 0xFFFF);
	int j = 0;
	for (; j + VN <= n; j += VN) {
		VF sum = f_zero();
		for (int i = 0; i < count; i++)
			sum = f_add(sum, loadF(sp + j + offsets[i]));
		const VI mean = i_and(f2i(f_div(sum, countF)), mask);
		const VI toler = i_and(f2i(f_mul(i2f(mean), tolF)), mask);
		const VI s = loadI(sp + j);
		storeI(dp + j, i_blend(i_gt(toler, i_abs(i_sub(mean, s))), s, mean));
	}
	return j;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// GBlur

template <typename T>
int gblurV(T *dp, ptrdiff_t pitch, const float *kern, int ksize, int n) {
	const ptrdiff_t centre = (ksize / 2) * pitch;
	int j = 0;
	for (; j + VN <= n; j += VN) {
		VF sum = f_zero();
		for (int k = 0; k < ksize; k++)
			sum = f_add(sum, f_mul(loadF(dp + j + k * pitch), f_set1(kern[k])));
		storeF(dp + centre + j, sum);
	}
	return j;
}

// VN rows are transposed into scratch (wd vectors), filtered along the width with one row per lane and written back.
template <typename T>
int gblurH(T *dp, ptrdiff_t pitch, const float *kern, int ksize, int wd, int rows, float *scratch) {
	if (rows < VN || wd <= ksize)
		return 0;
	for (int r = 0; r < VN; r++) {
		const T *row = dp + r * pitch;
		for (int w = 0; w < wd; w++)
			scratch[w * VN + r] = static_cast<float>(row[w]);
	}
	VF k[11];
	for (int i = 0; i < ksize; i++)
		k[i] = f_set1(kern[i]);
	const int half = ksize / 2;
	for (int w = 0; w < wd - ksize; w++) {
		VF sum = f_zero();
		for (int i = 0; i < ksize; i++)
			sum = f_add(sum, f_mul(f_load(scratch + (w + i) * VN), k[i]));
		f_store(scratch + (w + half) * VN, assigned(dp, sum));
	}
	for (int r = 0; r < VN; r++) {
		T *row = dp + r * pitch;
		for (int w = half; w < wd - ksize + half; w++)
			row[w] = static_cast<T>(scratch[w * VN + r]);
	}
	return VN;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// StepFilter

template <typename T>
int stepSegment(T *dp, const T *sp, int seg, float corr, T min, T max, bool add, bool limit, int n) {
	const VF segF = f_set1(static_cast<float>(seg));
	const VF corrF = f_set1(corr);
	const VF minF = f_set1(static_cast<float>(min)), maxF = f_set1(static_cast<float>(max));
	const VF zero = f_zero();
	const int half = seg / 2;
	int j = 0;
	for (; j + VN <= n; j += VN) {
		VF sum = f_zero();
		for (int i = 0; i < seg; i++)
			sum = f_add(sum, loadF(sp + j + i));
		const VF avg = f_div(sum, segF);
		const VF lineCorr = add ? f_sub(corrF, avg) : f_div(corrF, avg);
		const VF old = loadF(dp + half + j);
		const VF val = add ? f_add(old, lineCorr) : f_mul(old, lineCorr);
		VF r = f_blend(f_gt(val, maxF), val, maxF);
		r = f_blend(f_lt(val, minF), r, minF);
		if (limit)
			r = f_blend(f_lt(lineCorr, zero), r, old);
		storeF(dp + half + j, r);
	}
	return j;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Median: lanes of the sample width.

#if defined(VCM_SIMD_AVX2)
typedef __m256i VB;
inline VB b_load(const void *p) { return _mm256_loadu_si256(static_cast<const __m256i *>(p)); }
inline void b_store(void *p, VB v) { _mm256_storeu_si256(static_cast<__m256i *>(p), v); }
inline VB b_min(const uint8_t *, VB a, VB b) { return _mm256_min_epu8(a, b); }
inline VB b_max(const uint8_t *, VB a, VB b) { return _mm256_max_epu8(a, b); }
inline VB b_min(const uint16_t *, VB a, VB b) { return _mm256_min_epu16(a, b); }
inline VB b_max(const uint16_t *, VB a, VB b) { return _mm256_max_epu16(a, b); }
inline VB b_eq(const uint8_t *, VB a, VB b) { return _mm256_cmpeq_epi8(a, b); }
inline VB b_eq(const uint16_t *, VB a, VB b) { return _mm256_cmpeq_epi16(a, b); }
inline VB b_subs(const uint8_t *, VB a, VB b) { return _mm256_subs_epu8(a, b); }
inline VB b_subs(const uint16_t *, VB a, VB b) { return _mm256_subs_epu16(a, b); }
inline VB b_set1(const uint8_t *, int x) { return _mm256_set1_epi8(static_cast<char>(x)); }
inline VB b_set1(const uint16_t *, int x) { return _mm256_set1_epi16(static_cast<short>(x)); }
inline VB b_zero() { return _mm256_setzero_si256(); }
inline VB b_and(VB a, VB b) { return _mm256_and_si256(a, b); }
inline VB b_or(VB a, VB b) { return _mm256_or_si256(a, b); }
inline VB b_andnot(VB a, VB b) { return _mm256_andnot_si256(b, a); }
inline VB b_not(VB a) { return _mm256_xor_si256(a, _mm256_set1_epi32(-1)); }
#elif defined(VCM_X86_SIMD)
typedef __m128i VB;
inline VB b_load(const void *p) { return _mm_loadu_si128(static_cast<const __m128i *>(p)); }
inline void b_store(void *p, VB v) { _mm_storeu_si128(static_cast<__m128i *>(p), v); }
inline VB b_subs(const uint8_t *, VB a, VB b) { return _mm_subs_epu8(a, b); }
inline VB b_subs(const uint16_t *, VB a, VB b) { return _mm_subs_epu16(a, b); }
inline VB b_min(const uint8_t *, VB a, VB b) { return _mm_min_epu8(a, b); }
inline VB b_max(const uint8_t *, VB a, VB b) { return _mm_max_epu8(a, b); }
inline VB b_min(const uint16_t *, VB a, VB b) { return _mm_sub_epi16(a, _mm_subs_epu16(a, b)); }
inline VB b_max(const uint16_t *, VB a, VB b) { return _mm_add_epi16(b, _mm_subs_epu16(a, b)); }
inline VB b_eq(const uint8_t *, VB a, VB b) { return _mm_cmpeq_epi8(a, b); }
inline VB b_eq(const uint16_t *, VB a, VB b) { return _mm_cmpeq_epi16(a, b); }
inline VB b_set1(const uint8_t *, int x) { return _mm_set1_epi8(static_cast<char>(x)); }
inline VB b_set1(const uint16_t *, int x) { return _mm_set1_epi16(static_cast<short>(x)); }
inline VB b_zero() { return _mm_setzero_si128(); }
inline VB b_and(VB a, VB b) { return _mm_and_si128(a, b); }
inline VB b_or(VB a, VB b) { return _mm_or_si128(a, b); }
inline VB b_andnot(VB a, VB b) { return _mm_andnot_si128(b, a); }
inline VB b_not(VB a) { return _mm_xor_si128(a, _mm_set1_epi32(-1)); }
#else
typedef uint8x16_t VB;
inline VB b_load(const void *p) { return vld1q_u8(static_cast<const uint8_t *>(p)); }
inline void b_store(void *p, VB v) { vst1q_u8(static_cast<uint8_t *>(p), v); }
inline VB b_subs(const uint8_t *, VB a, VB b) { return vqsubq_u8(a, b); }
inline VB b_subs(const uint16_t *, VB a, VB b) { return vreinterpretq_u8_u16(vqsubq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b))); }
inline VB b_min(const uint8_t *, VB a, VB b) { return vminq_u8(a, b); }
inline VB b_max(const uint8_t *, VB a, VB b) { return vmaxq_u8(a, b); }
inline VB b_min(const uint16_t *, VB a, VB b) { return vreinterpretq_u8_u16(vminq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b))); }
inline VB b_max(const uint16_t *, VB a, VB b) { return vreinterpretq_u8_u16(vmaxq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b))); }
inline VB b_eq(const uint8_t *, VB a, VB b) { return vceqq_u8(a, b); }
inline VB b_eq(const uint16_t *, VB a, VB b) { return vreinterpretq_u8_u16(vceqq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b))); }
inline VB b_set1(const uint8_t *, int x) { return vdupq_n_u8(static_cast<uint8_t>(x)); }
inline VB b_set1(const uint16_t *, int x) { return vreinterpretq_u8_u16(vdupq_n_u16(static_cast<uint16_t>(x))); }
inline VB b_zero() { return vdupq_n_u8(0); }
inline VB b_and(VB a, VB b) { return vandq_u8(a, b); }
inline VB b_or(VB a, VB b) { return vorrq_u8(a, b); }
inline VB b_andnot(VB a, VB b) { return vbicq_u8(a, b); }
inline VB b_not(VB a) { return vmvnq_u8(a); }
#endif

// Sorts two lanes of a pair: a gets the smaller, b the larger value.
template <typename T>
inline void b_sort2(const T *tag, VB &a, VB &b) {
	const VB lo = b_min(tag, a, b);
	b = b_max(tag, a, b);
	a = lo;
}

// First stage on the centre and its eight neighbours: uniform areas and samples inside the range stay, outliers get the median of the first eight samples, a median at the range limit needs a larger grid.
template <typename T>
int median3(T *wp, const T *fp, const int *lut, T tolr, T lo, T hi, uint8_t *flags, int n) {
	const T *tag = fp;
	const int lanes = static_cast<int>(sizeof(VB) / sizeof(T));
	const VB tol = b_set1(tag, tolr);
	const VB one = b_set1(tag, 1);
	T needs[sizeof(VB) / sizeof(T)];
	int j = 0;
	for (; j + lanes <= n; j += lanes) {
		VB t[9];
		for (int i = 0; i < 9; i++)
			t[i] = b_load(fp + j + lut[i]);
		VB mn = b_set1(tag, hi), mx = b_set1(tag, lo);
		for (int i = 0; i < 9; i++) {
			mn = b_min(tag, mn, t[i]);
			mx = b_max(tag, mx, t[i]);
		}
		const VB pval = t[0];
		// sorting network for eight values; t[4] ends as the fifth smallest
		b_sort2(tag, t[0], t[1]); b_sort2(tag, t[2], t[3]); b_sort2(tag, t[4], t[5]); b_sort2(tag, t[6], t[7]);
		b_sort2(tag, t[0], t[2]); b_sort2(tag, t[1], t[3]); b_sort2(tag, t[4], t[6]); b_sort2(tag, t[5], t[7]);
		b_sort2(tag, t[1], t[2]); b_sort2(tag, t[5], t[6]); b_sort2(tag, t[0], t[4]); b_sort2(tag, t[3], t[7]);
		b_sort2(tag, t[1], t[5]); b_sort2(tag, t[2], t[6]);
		b_sort2(tag, t[1], t[4]); b_sort2(tag, t[3], t[6]);
		b_sort2(tag, t[2], t[4]); b_sort2(tag, t[3], t[5]);
		b_sort2(tag, t[3], t[4]);
		const VB med = t[4];
		const VB uniform = b_eq(tag, b_subs(tag, b_subs(tag, mx, mn), tol), b_zero());
		const VB medInside = b_andnot(b_not(b_eq(tag, med, mn)), b_eq(tag, med, mx));
		const VB pInside = b_andnot(b_not(b_eq(tag, pval, mn)), b_eq(tag, pval, mx));
		// replace: not uniform, median inside the range, sample at the range limit
		const VB replace = b_andnot(b_andnot(medInside, uniform), pInside);
		const VB grow = b_andnot(b_not(medInside), uniform);
		const VB old = b_load(wp + j);
		b_store(wp + j, b_or(b_and(replace, med), b_andnot(old, replace)));
		b_store(needs, b_and(grow, one));
		for (int i = 0; i < lanes; i++)
			flags[j + i] = static_cast<uint8_t>(needs[i]);
	}
	return j;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename T>
constexpr TypedKernels<T> makeTyped() {
	TypedKernels<T> k = {};
	k.veedH = veedH<T>;
	k.veedV = veedV<T>;
	k.variance = variance<T>;
	k.meanOffsets = meanOffsets<T>;
	k.meanTol = meanTol<T>;
	k.gblurV = gblurV<T>;
	k.gblurH = gblurH<T>;
	k.stepSegment = stepSegment<T>;
	k.median3 = median3<T>;
	return k;
}

// constexpr: the tables are constant data, no code of this instruction set runs when the library is loaded
constexpr Kernels makeSimdKernels() {
	Kernels k = {};
	k.u8 = makeTyped<uint8_t>();
	k.u16 = makeTyped<uint16_t>();
	k.f32.veedH = veedH<float>;
	k.f32.veedV = veedVf;
	k.f32.variance = variance<float>;
	k.f32.meanOffsets = meanOffsets<float>;
	k.f32.gblurV = gblurV<float>;
	k.f32.gblurH = gblurH<float>;
	k.f32.stepSegment = stepSegment<float>;
	return k;
}

}
}

#endif
