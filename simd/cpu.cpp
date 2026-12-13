// Run time instruction set selection.
#define _CRT_SECURE_NO_WARNINGS
#include <atomic>
#include <cstdlib>

#include "kernels.h"

#if defined(VCM_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace vcm {

const Kernels kernels_c = {};

namespace {

#if defined(VCM_X86)
void cpuid(int leaf, int sub, unsigned r[4]) {
#if defined(_MSC_VER)
	int t[4];
	__cpuidex(t, leaf, sub);
	for (int i = 0; i < 4; i++)
		r[i] = static_cast<unsigned>(t[i]);
#else
	__cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

unsigned long long xgetbv0() {
#if defined(_MSC_VER)
	return _xgetbv(0);
#else
	unsigned lo, hi;
	__asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
	return (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
}

struct Features {
	bool sse2 = false, sse41 = false, avx = false, avx2 = false;
};

Features detect() {
	Features f;
	unsigned r[4];
	cpuid(0, 0, r);
	const unsigned maxLeaf = r[0];
	cpuid(1, 0, r);
	f.sse2 = (r[3] >> 26) & 1;
	const bool ssse3 = (r[2] >> 9) & 1;
	f.sse41 = f.sse2 && ssse3 && ((r[2] >> 19) & 1);
	const bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
	// the operating system saves the XMM and YMM state
	f.avx = f.sse41 && osxsave && avx && (xgetbv0() & 0x6) == 0x6;
	if (f.avx && maxLeaf >= 7) {
		cpuid(7, 0, r);
		f.avx2 = (r[1] >> 5) & 1;
	}
	return f;
}
#endif

// Resolves an opt value to an instruction set, false when the CPU or build lacks it.
bool selectIsa(int opt, int *isa) {
	if (opt == 0) {
		*isa = ISA_C;
		return true;
	}
#if defined(VCM_X86)
	static const Features f = detect();
	switch (opt) {
	case -1:
		*isa = f.avx2 ? ISA_AVX2 : f.avx ? ISA_AVX : f.sse41 ? ISA_SSE41 : f.sse2 ? ISA_SSE2 : ISA_C;
		return true;
	case 1: *isa = ISA_SSE2; return f.sse2;
	case 2: *isa = ISA_SSE41; return f.sse41;
	case 3: *isa = ISA_AVX; return f.avx;
	case 4: *isa = ISA_AVX2; return f.avx2;
	default: return false;
	}
#elif defined(VCM_NEON)
	if (opt == -1 || opt == 5) {
		*isa = ISA_NEON;
		return true;
	}
	return false;
#else
	if (opt == -1) {
		*isa = ISA_C;
		return true;
	}
	return false;
#endif
}

const Kernels *tableOf(int isa) {
	switch (isa) {
#if defined(VCM_X86)
	case ISA_SSE2: return &kernels_sse2;
	case ISA_SSE41: return &kernels_sse41;
	case ISA_AVX: return &kernels_avx;
	case ISA_AVX2: return &kernels_avx2;
#elif defined(VCM_NEON)
	case ISA_NEON: return &kernels_neon;
#endif
	default: return &kernels_c;
	}
}

struct State {
	std::atomic<const Kernels *> table;
	std::atomic<int> isa;

	// starts with the VCM_OPT environment variable when it names a usable set, else with the best set of the CPU
	State() {
		int chosen = ISA_C;
		const char *text = std::getenv("VCM_OPT");
		if (!text || !*text || !selectIsa(std::atoi(text), &chosen))
			selectIsa(-1, &chosen);
		isa = chosen;
		table = tableOf(chosen);
	}
};

State &state() {
	static State s;
	return s;
}

}

const Kernels *kernels() {
	return state().table.load(std::memory_order_relaxed);
}

int setOpt(int opt) {
	int isa;
	if (!selectIsa(opt, &isa))
		return -1;
	State &s = state();
	s.isa = isa;
	s.table = tableOf(isa);
	return isa;
}

int activeOpt() {
	return state().isa.load(std::memory_order_relaxed);
}

}
