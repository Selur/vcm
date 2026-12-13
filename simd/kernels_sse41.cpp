// Kernels for one instruction set; meson.build passes the compiler flags.
#define VCM_SIMD_SSE41
#include "kernels_impl.hpp"

namespace vcm {
namespace {
constexpr Kernels table = makeSimdKernels();
}
const Kernels kernels_sse41 = table;
}
