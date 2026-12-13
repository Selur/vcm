# vcm

VapourSynth and AviSynth+ plugin by V.C.Mohan with several pixel modifying,
pixel moving, frequency domain and test pattern functions. One library serves
both hosts. This is a maintained fork of
<http://www.avisynth.nl/users/vcmohan/vcm/vcm.html>
(git mirror: <https://github.com/Vapoursynth-Plugins-Gitify/vcm>).

Functions: `Amp`, `Bokeh`, `Circles`, `ColorBox`, `DeBarrel`, `DeJitter`,
`F1QClean`, `F1QLimit`, `F1Quiver`, `F2QBlur`, `F2QBokeh`, `F2QCorr`,
`F2QLimit`, `F2QSharp`, `F2Quiver`, `Fan`, `Fisheye`, `GBlur`, `Grid`,
`Hist`, `Jitter`, `MBlur`, `Mean`, `Median`, `Neural`, `Pattern`, `Reform`,
`Rotate`, `SaltPepper`, `StepFilter`, `Variance`, `Veed`, plus `SetOpt`
(see [SIMD](#simd)).
The documentation of every function is in the [docs](docs/vcm.html) folder.

Changes compared to the original:

- ported to the VapourSynth API 4 (VapourSynth R55 or newer)
- `meson` based build for Windows, Linux and macOS, `fftw3f` is linked statically
- AviSynth+ interface in the same library: every function, same names and parameters
- SSE2, SSE4.1, AVX, AVX2 and NEON code for `GBlur`, `MBlur`, `Mean`, `Median`,
  `StepFilter`, `Variance` and `Veed`, selected at run time, with the same results
  as the C++ code
- several bug fixes (see the git history)

## Installation

Prebuilt wheels for Windows x64, Linux x86_64 and macOS arm64 are attached to
each [GitHub release](https://github.com/Selur/vcm/releases):

    pip install vapoursynth_vcm-*.whl

The wheel installs the plugin next to the `vapoursynth` Python package, from
where it is autoloaded. The plain plugin binaries (`vcm.dll`, `libvcm.so`,
`libvcm.dylib`) for AviSynth+ and for the usual VapourSynth plugin autoload
folders are attached as `vcm-<version>-<platform>.zip`.

## AviSynth+

Load the same library (`vcm.dll`, `libvcm.so`, `libvcm.dylib`) with `LoadPlugin`
or put it into a plugin autoload folder. AviSynth+ 3.6 or newer is needed for
frame properties, older versions work without them.

    LoadPlugin("vcm.dll")
    GBlur(ksize=7, sd=2.0)
    Amp(sh=[2, 2, 2], sm=[2, 2, 2])
    Rotate(last, FlipHorizontal(), angle=15.0)

- Every function has the name and the parameters of the VapourSynth function, in
  the same order. All parameters can be given by position or by name; arrays are
  AviSynth+ arrays (`sh=[2, 2, 2]`). The AviSynth+ name prefix works as usual
  (`vcm_GBlur`).
- The first clip may be left out, the implicit `last` is used then.
- Planar Y, YUV and RGB clips with 8 to 16 bits or 32 bit float are accepted
  where the function accepts the matching VapourSynth format. YUY2 and packed RGB
  are rejected (convert with `ConvertToYV16()` or `ConvertToPlanarRGB()`), so are
  clips with an alpha plane (`RemoveAlphaPlane()`).
- `ColorBox(format=...)` takes the numeric VapourSynth format id, for example
  805830656 (YUV444P8), 805830913 (YUV420P8), 805830912 (YUV422P8),
  805961728 (YUV444P10), 806354944 (YUV444P16) or 824180736 (YUV444PS).
- Functions that are written as parallel filters run as `MT_NICE_FILTER`, the
  others as `MT_SERIALIZED`.
- Float arguments are doubles in AviSynth+ 3.7.4 (interface version 11) and
  newer; older versions pass them with single precision, which can change the
  result of functions with float parameters slightly.
- `Jitter` (type 1) and `ColorBox` draw from the C random number generator, whose
  state belongs to the thread; their pictures are random in both hosts and not
  comparable between them.

## SIMD

`GBlur`, `MBlur`, `Mean`, `Median`, `StepFilter`, `Variance` and `Veed` have
vector code for SSE2, SSE4.1, AVX and AVX2 on x86 and NEON on ARM64. The best
instruction set of the CPU is picked when the plugin is loaded. Every set gives
the same output as the C++ code, bit for bit. The other functions are plain C++
(geometry and table look-ups, drawing, in-place recursions, sorting or FFTW).

`SetOpt` chooses the instruction set for the whole process; it is meant for tests
and benchmarks:

    vcm.SetOpt(opt=0)    # VapourSynth, returns the set in use
    SetOpt(opt=0)        # AviSynth+

| opt | instruction set |
|-----|-----------------|
| -1  | best supported set (default) |
| 0   | C++ code |
| 1   | SSE2 |
| 2   | SSE4.1 |
| 3   | AVX |
| 4   | AVX2 |
| 5   | NEON |

`SetOpt()` without argument returns the current set. A set the CPU or the build
does not have is an error. The environment variable `VCM_OPT` (same values) sets
the start value.

## Testing

`test/test_vcm.py` calls every function on small synthetic clips in several
formats and checks the results. It needs the `vapoursynth` Python module and
`numpy`:

    python3 test/test_vcm.py build/libvcm.so

It also runs the functions with SIMD code in every instruction set of the CPU and
compares them with the C++ code. `meson test -C build` runs `kernel_test`, which
checks every SIMD kernel against plain C++ loops (`kernel_test --bench` prints
timings). `test/test_vcm.avs` calls every function under AviSynth+.

## Compilation

Meson, Ninja and `fftw3f` (single precision FFTW 3) are required. The
VapourSynth API 4 and AviSynth+ headers are bundled, a system installation of
VapourSynth is optional. MSVC, clang-cl, GCC and Apple clang are supported; the
SIMD kernels are compiled with their own instruction set flags, the rest of the
library with the baseline of the platform.

    meson setup build
    ninja -C build

`-Dprefer_static=true` links the static `libfftw3f`. When fftw is not found by
pkg-config, point `-Dfftw3_dir=<prefix>` at a directory containing
`include/fftw3.h` and `lib/libfftw3f.*` (e.g. a vcpkg triplet directory on
Windows). `ci/build-fftw.sh <prefix>` builds a suitable static fftw3f from
source on Linux and macOS.

On macOS the plugin is built as `libvcm.dylib`, which is the only extension
VapourSynth autoloads there.

## Plugin Author

V. C. Mohan - http://www.avisynth.nl/users/vcmohan/

## License

GNU GPL v3, see [LICENSE](LICENSE). The bundled VapourSynth headers are
LGPL 2.1 (see `include/vapoursynth/LICENSE.VapourSynth`), the bundled AviSynth+
headers (`include/avisynth`) are GPL 2 or later with the linking exception stated
in `avisynth.h`.
