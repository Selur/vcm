// Checks every SIMD kernel table the CPU supports against plain C++ loops that repeat the arithmetic of the filters; --bench also prints timings.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../simd/kernels.h"

namespace {

const int W = 203, H = 24, PITCH = 224;
int failures = 0;

uint32_t rngState = 12345;
uint32_t rnd() {
	rngState = rngState * 1664525u + 1013904223u;
	return rngState >> 8;
}

void fill(std::vector<uint8_t> &v, int) { for (auto &x : v) x = static_cast<uint8_t>(rnd()); }
void fill(std::vector<uint16_t> &v, int bits) { for (auto &x : v) x = static_cast<uint16_t>(rnd() & ((1u << bits) - 1)); }
void fill(std::vector<float> &v, int) { for (auto &x : v) x = (rnd() & 0xFFFF) / 65535.0f; }

// smooth data with single outliers, so every branch of the median is taken
template <typename T>
void fillSmooth(std::vector<T> &v, int maxval) {
	for (size_t i = 0; i < v.size(); i++) {
		const uint32_t r = rnd();
		const int base = static_cast<int>((i % PITCH) * maxval / PITCH);
		int x = base + static_cast<int>(r % 5) - 2;
		if (r % 23 == 0)
			x = (r & 256) ? maxval : 0;
		if (r % 7 == 0)
			x = base;
		// stretches where most samples sit at the lower limit: the median equals the minimum
		if ((i / 16) % 5 == 3 && r % 4 != 0)
			x = 0;
		v[i] = static_cast<T>(x < 0 ? 0 : x > maxval ? maxval : x);
	}
}

template <typename T>
void check(const char *what, const char *type, int isa, const std::vector<T> &ref, const std::vector<T> &out) {
	if (std::memcmp(ref.data(), out.data(), ref.size() * sizeof(T)) != 0) {
		std::printf("FAIL %s %s opt=%d\n", what, type, isa);
		failures++;
	}
}

template <typename T> T limitOf(int bits) { return static_cast<T>((1 << bits) - 1); }
template <> float limitOf<float>(int) { return 1.0f; }

template <typename T>
void veedRef(T *dp, T *wp, const T *sp, int pitch, int ht, int wd, const float *kr, int span, T low, T high) {
	const int span2 = span >> 1;
	for (int h = 0; h < ht; h++)
		for (int w = span2; w < wd - span2; w++) {
			float val = 0;
			for (int i = 0; i < span; i++)
				val += sp[h * pitch + w + i - span2] * kr[i];
			wp[h * pitch + w] = static_cast<T>(val);
		}
	for (int w = span2; w < wd - span2; w++)
		for (int h = span2; h < ht - span2; h++) {
			// the filter takes the smoothed value of a row from the first column of the work plane
			float val = 0;
			for (int i = 0; i < span; i++)
				val += wp[(h + i - span2) * pitch] * kr[i];
			const T s = sp[h * pitch + w];
			if ((s - val) > low)
				dp[h * pitch + w] = static_cast<T>(s - low);
			else if ((val - s) > high)
				dp[h * pitch + w] = static_cast<T>(s + high);
			else
				dp[h * pitch + w] = static_cast<T>(val);
		}
}

template <typename T>
void varianceRef(T *dp, const T *sp, int pitch, float gvarsq, int ht, int wd, int xgrid, int ygrid) {
	const int offset = (ygrid / 2) * pitch + xgrid / 2;
	for (int h = 0; h < ht - ygrid; h++) {
		for (int w = 0; w < wd - xgrid; w++) {
			float sum = 0;
			for (int y = 0; y < ygrid; y++)
				for (int x = w; x < w + xgrid; x++)
					sum += sp[y * pitch + x];
			const float mean = sum / (xgrid * ygrid);
			sum = 0;
			for (int y = 0; y < ygrid; y++)
				for (int x = w; x < w + xgrid; x++)
					sum += (sp[y * pitch + x] - mean) * (sp[y * pitch + x] - mean);
			const float var = sum / (xgrid * ygrid);
			if (var > gvarsq)
				dp[offset + w] = static_cast<T>(sp[offset + w] - (gvarsq * (sp[offset + w] - mean)) / var);
			else
				dp[offset + w] = static_cast<T>(mean);
		}
		sp += pitch;
		dp += pitch;
	}
}

template <typename T>
float meanValue(const T *sp, const int *offsets, int noff) {
	float sum = 0;
	for (int i = 0; i < noff; i++)
		sum += static_cast<float>(sp[offsets[i]]);
	return sum / noff;
}

template <typename T>
void gblurRef(T *dptr, const float *kern, int ksize, int pitch, int ht, int wd) {
	for (int h = 0; h < ht; h++) {
		T *dp = dptr + h * pitch;
		for (int w = 0; w < wd - ksize; w++) {
			float sum = 0.0;
			for (int k = 0; k < ksize; k++)
				sum += dp[w + k] * kern[k];
			dp[w + ksize / 2] = static_cast<T>(sum);
		}
	}
	for (int w = 0; w < wd; w++) {
		T *dp = dptr + w;
		for (int h = 0; h < ht - ksize; h++) {
			float sum = 0.0;
			for (int k = 0; k < ksize; k++)
				sum += dp[k * pitch] * kern[k];
			dp[(ksize / 2) * pitch] = static_cast<T>(sum);
			dp += pitch;
		}
	}
}

template <typename T>
T clampTo(float val, T min, T max) {
	return static_cast<T>(val < min ? min : val > max ? max : val);
}

template <typename T>
void stepRef(T *dp, const T *sp, int seg, float corr, T min, T max, bool add, bool limit, int n) {
	for (int w = 0; w < n; w++) {
		float sum = 0.0;
		for (int i = 0; i < seg; i++)
			sum += sp[w + i];
		sum = sum / seg;
		const float lineCorr = add ? corr - sum : corr / sum;
		if (limit && lineCorr < 0)
			continue;
		T *p = dp + w + seg / 2;
		*p = add ? clampTo(*p + lineCorr, min, max) : clampTo(*p * lineCorr, min, max);
	}
}

// 3 x 3 stage of the adaptive median for one sample: 0 keep, 1 replaced, 2 needs a larger grid
template <typename T>
int medianRef(T *wp, const T *fp, const int *lut, T tolr, T lo, T hi) {
	T t[9];
	T mn = hi, mx = lo;
	for (int i = 0; i < 9; i++) {
		t[i] = fp[lut[i]];
		mn = std::min(mn, t[i]);
		mx = std::max(mx, t[i]);
	}
	if (mx - mn <= tolr)
		return 0;
	std::nth_element(t, t + 4, t + 8);
	const T med = t[4], pval = fp[0];
	if (med > mn && med < mx) {
		if (pval > mn && pval < mx)
			return 0;
		*wp = med;
		return 1;
	}
	return 2;
}

template <typename T>
void testType(const char *type, int bits, int isa, const vcm::TypedKernels<T> &k, bool integer) {
	const T maxv = limitOf<T>(bits);
	std::vector<T> src(PITCH * H), src2(PITCH * H);
	fill(src, bits);
	fill(src2, bits);
	const float kr[7] = { 0.02f, 0.11f, 0.23f, 0.28f, 0.23f, 0.11f, 0.02f };

	if (k.veedH && k.veedV) {
		for (int span = 3; span <= 7; span += 2) {
			const int span2 = span >> 1;
			const T low = static_cast<T>(maxv * 0.02f), high = static_cast<T>(maxv * 0.03f);
			std::vector<T> ref(src), work(src), out(src), work2(src);
			veedRef(ref.data(), work.data(), src.data(), PITCH, H, W, kr, span, low, high);
			for (int h = 0; h < H; h++) {
				const int n = k.veedH(work2.data() + h * PITCH + span2, src.data() + h * PITCH, kr, span, W - 2 * span2);
				for (int w = span2 + n; w < W - span2; w++)
					work2[h * PITCH + w] = work[h * PITCH + w];
			}
			check("veedH", type, isa, work, work2);
			for (int h = span2; h < H - span2; h++) {
				float val = 0;
				for (int i = 0; i < span; i++)
					val += work[(h + i - span2) * PITCH] * kr[i];
				const int n = k.veedV(out.data() + h * PITCH + span2, src.data() + h * PITCH + span2, val, W - 2 * span2, low, high);
				for (int w = span2 + n; w < W - span2; w++)
					out[h * PITCH + w] = ref[h * PITCH + w];
			}
			check("veedV", type, isa, ref, out);
		}
	}

	if (k.variance) {
		const float gv[3] = { maxv * maxv * 0.0005f, maxv * maxv * 0.05f, maxv * maxv * 0.2f };
		for (int g = 0; g < 3; g++) {
			const int xgrid = 3 + 2 * g, ygrid = 5 - g;
			std::vector<T> ref(src), out(src);
			varianceRef(ref.data(), src.data(), PITCH, gv[g], H, W, xgrid, ygrid);
			for (int h = 0; h < H - ygrid; h++) {
				const int n = k.variance(out.data() + h * PITCH, src.data() + h * PITCH, PITCH, gv[g], xgrid, ygrid, W - xgrid);
				const int offset = (ygrid / 2) * PITCH + xgrid / 2;
				for (int w = n; w < W - xgrid; w++)
					out[h * PITCH + offset + w] = ref[h * PITCH + offset + w];
			}
			check("variance", type, isa, ref, out);
		}
	}

	int offsets[25];
	int count = 0;
	for (int y = -2; y <= 2; y++)
		for (int x = -2; x <= 2; x++)
			if (x * x + y * y <= 4)
				offsets[count++] = y * PITCH + x;

	if (k.meanOffsets) {
		std::vector<T> ref(src), out(src);
		for (int h = 2; h < H - 2; h++) {
			for (int w = 2; w < W - 2; w++)
				ref[h * PITCH + w] = static_cast<T>(meanValue(src.data() + h * PITCH + w, offsets, count));
			const int n = k.meanOffsets(out.data() + h * PITCH + 2, src.data() + h * PITCH + 2, offsets, count, W - 4);
			for (int w = 2 + n; w < W - 2; w++)
				out[h * PITCH + w] = ref[h * PITCH + w];
		}
		check("meanOffsets", type, isa, ref, out);
	}

	if (k.meanTol && integer) {
		const float tols[2] = { 0.1f, 0.6f };
		for (int t = 0; t < 2; t++) {
			std::vector<T> ref(src), out(src);
			for (int h = 2; h < H - 2; h++) {
				for (int w = 2; w < W - 2; w++) {
					float sum = 0;
					for (int i = 0; i < count; i++)
						sum += static_cast<int>(src[h * PITCH + w + offsets[i]]);
					const T mean = static_cast<T>(sum / count);
					const T toler = static_cast<T>(mean * tols[t]);
					if (std::abs(static_cast<int>(mean) - static_cast<int>(src[h * PITCH + w])) < toler)
						ref[h * PITCH + w] = mean;
				}
				const int n = k.meanTol(out.data() + h * PITCH + 2, src.data() + h * PITCH + 2, offsets, count, tols[t], W - 4);
				for (int w = 2 + n; w < W - 2; w++)
					out[h * PITCH + w] = ref[h * PITCH + w];
			}
			check("meanTol", type, isa, ref, out);
		}
	}

	if (k.gblurV && k.gblurH) {
		for (int ksize = 3; ksize <= 7; ksize += 2) {
			float kern[11];
			float sum = 0;
			for (int i = 0; i < ksize; i++)
				sum += kern[i] = kr[i + (7 - ksize) / 2];
			for (int i = 0; i < ksize; i++)
				kern[i] /= sum;
			std::vector<T> ref(src), out(src);
			gblurRef(ref.data(), kern, ksize, PITCH, H, W);
			std::vector<float> scratch(8 * W);
			for (int h = 0; h < H;) {
				const int rows = k.gblurH(out.data() + h * PITCH, PITCH, kern, ksize, W, H - h, scratch.data());
				if (rows > 0) {
					h += rows;
					continue;
				}
				T *dp = out.data() + h * PITCH;
				for (int w = 0; w < W - ksize; w++) {
					float s = 0.0;
					for (int i = 0; i < ksize; i++)
						s += dp[w + i] * kern[i];
					dp[w + ksize / 2] = static_cast<T>(s);
				}
				h++;
			}
			for (int h = 0; h < H - ksize; h++) {
				const int n = k.gblurV(out.data() + h * PITCH, PITCH, kern, ksize, W);
				T *dp = out.data() + h * PITCH;
				for (int w = n; w < W; w++) {
					float s = 0.0;
					for (int i = 0; i < ksize; i++)
						s += dp[w + i * PITCH] * kern[i];
					dp[w + (ksize / 2) * PITCH] = static_cast<T>(s);
				}
			}
			check("gblur", type, isa, ref, out);
		}
	}

	if (k.stepSegment) {
		for (int mode = 0; mode < 4; mode++) {
			const bool add = (mode & 1) != 0, limit = (mode & 2) != 0;
			const int seg = 16 + 5 * mode;
			const float corr = add ? maxv * 0.5f : 1.0f * maxv / 2;
			const T lo = static_cast<T>(maxv * 0.06f), hi = static_cast<T>(maxv * 0.92f);
			std::vector<T> ref(src), out(src);
			for (int h = 0; h < H; h++) {
				stepRef(ref.data() + h * PITCH, src2.data() + h * PITCH, seg, corr, lo, hi, add, limit, W - seg);
				const int n = k.stepSegment(out.data() + h * PITCH, src2.data() + h * PITCH, seg, corr, lo, hi, add, limit, W - seg);
				for (int w = n + seg / 2; w < W - seg + seg / 2; w++)
					out[h * PITCH + w] = ref[h * PITCH + w];
			}
			check("stepSegment", type, isa, ref, out);
		}
	}

	if (k.median3 && integer) {
		std::vector<T> smooth(PITCH * H);
		fillSmooth(smooth, static_cast<int>(maxv));
		const int lut[9] = { 0, PITCH - 1, -(PITCH - 1), -1 - PITCH, 1 + PITCH, PITCH, -PITCH, -1, 1 };
		const T tolr = static_cast<T>(maxv * 0.005f);
		const std::vector<T> *inputs[2] = { &src, &smooth };
		for (int in = 0; in < 2; in++) {
			const std::vector<T> &s = *inputs[in];
			std::vector<T> ref(s), out(s);
			std::vector<uint8_t> refFlags(PITCH * H, 0), outFlags(PITCH * H, 0), rowFlags(W);
			int counts[3] = { 0, 0, 0 };
			for (int h = 1; h < H - 1; h++) {
				for (int w = 1; w < W - 1; w++) {
					const int r = medianRef(ref.data() + h * PITCH + w, s.data() + h * PITCH + w, lut, tolr, T(0), maxv);
					refFlags[h * PITCH + w] = r == 2;
					counts[r]++;
				}
				const int n = k.median3(out.data() + h * PITCH + 1, s.data() + h * PITCH + 1, lut, tolr, T(0), maxv, rowFlags.data(), W - 2);
				for (int w = 1; w < W - 1; w++) {
					if (w - 1 < n) {
						outFlags[h * PITCH + w] = rowFlags[w - 1];
					} else {
						out[h * PITCH + w] = ref[h * PITCH + w];
						outFlags[h * PITCH + w] = refFlags[h * PITCH + w];
					}
				}
			}
			check("median3", type, isa, ref, out);
			check("median3 flags", type, isa, refFlags, outFlags);
			if (in == 1 && (!counts[0] || !counts[1] || !counts[2])) {
				std::printf("FAIL median3 test data covers %d/%d/%d cases\n", counts[0], counts[1], counts[2]);
				failures++;
			}
		}
	}
}

template <typename F>
double timeIt(F f) {
	const auto t0 = std::chrono::steady_clock::now();
	f();
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void bench(int isa, const vcm::Kernels *k) {
	const int w = 1920, h = 270, pitch = 1920;
	std::vector<uint8_t> src(pitch * h), dst(pitch * h);
	fill(src, 8);
	const float kr[5] = { 0.1f, 0.2f, 0.4f, 0.2f, 0.1f };
	if (k->u8.variance) {
		const double ms = timeIt([&] {
			for (int y = 0; y < h - 5; y++)
				k->u8.variance(dst.data() + y * pitch, src.data() + y * pitch, pitch, 100.0f, 5, 5, w - 5);
		});
		std::printf("opt=%d variance 5x5 8 bit: %.2f ms per 1920x270\n", isa, ms);
	}
	if (k->u8.veedH) {
		const double ms = timeIt([&] {
			for (int y = 0; y < h; y++)
				k->u8.veedH(dst.data() + y * pitch + 2, src.data() + y * pitch, kr, 5, w - 4);
		});
		std::printf("opt=%d veedH span 5 8 bit: %.2f ms per 1920x270\n", isa, ms);
	}
}

}

int main(int argc, char **argv) {
	const bool doBench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
	int tested = 0;
	for (int opt = 1; opt <= 5; opt++) {
		const int isa = vcm::setOpt(opt);
		if (isa < 0)
			continue;
		const vcm::Kernels *k = vcm::kernels();
		rngState = 12345;
		testType<uint8_t>("8 bit", 8, isa, k->u8, true);
		testType<uint16_t>("10 bit", 10, isa, k->u16, true);
		testType<uint16_t>("16 bit", 16, isa, k->u16, true);
		testType<float>("float", 32, isa, k->f32, false);
		tested++;
		if (doBench)
			bench(isa, k);
	}
	if (vcm::setOpt(0) != 0 || vcm::kernels()->u8.veedH) {
		std::printf("FAIL opt=0 does not select the C++ code\n");
		failures++;
	}
	std::printf("%d instruction set(s) tested, %d failure(s)\n", tested, failures);
	return failures ? 1 : 0;
}
