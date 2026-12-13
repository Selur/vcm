project('vcm', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++14'],
  meson_version : '>=0.64.0',
  version : '1.1.0'
)

cpp = meson.get_compiler('cpp')

# vcm.cpp includes all filter sources (written against the VapourSynth API); AVSPlugin.cpp runs them under AviSynth+.
sources = ['vcm.cpp', 'AVSPlugin.cpp', 'simd/cpu.cpp']

# One library for both hosts: VapourSynth (VapourSynthPluginInit2) and AviSynth+ (AvisynthPluginInit3, vendored 3.7.5 headers).
avisynth_inc = include_directories('include/avisynth')

version_parts = meson.project_version().split('.')
add_project_arguments(
  '-DVCM_VERSION_MAJOR=' + version_parts[0],
  '-DVCM_VERSION_MINOR=' + version_parts[1],
  '-DVCM_VERSION="' + meson.project_version() + '"',
  '-DSTATIC_FFTW3',  # link fftw3f directly instead of loading libfftw3f-3.dll at run time
  language : 'cpp')

# Prefer system VapourSynth headers, fall back to the vendored API 4 headers.
system_vs_dep = dependency('vapoursynth', version : '>=55', required : false)
if system_vs_dep.found()
  vapoursynth_dep = system_vs_dep.partial_dependency(compile_args : true, includes : true)
else
  vapoursynth_dep = declare_dependency(include_directories : include_directories('include/vapoursynth'))
endif

# fftw3f: either from an explicit prefix (e.g. a vcpkg triplet directory on Windows)
# or through pkg-config. -Dprefer_static=true links the static library when available.
fftw3_dir = get_option('fftw3_dir')
if fftw3_dir != ''
  fftw3f_lib = cpp.find_library('fftw3f', dirs : [fftw3_dir / 'lib'], static : get_option('prefer_static'))
  # compile_args instead of include_directories(): the prefix may be an absolute path (even inside the source tree)
  fftw3f_dep = declare_dependency(
    compile_args : ['-I' + fftw3_dir / 'include'],
    dependencies : fftw3f_lib)
else
  fftw3f_dep = dependency('fftw3f')
endif

deps = [vapoursynth_dep, fftw3f_dep]

msvc = cpp.get_argument_syntax() == 'msvc'
clang_cl = cpp.get_id() == 'clang-cl'

if host_machine.cpu_family().startswith('x86') and not msvc
  add_project_arguments('-mfpmath=sse', '-msse2', language : 'cpp')
endif

# No FMA contraction: every SIMD tier gives the same results as the C++ code, on every platform.
if clang_cl
  add_project_arguments('/clang:-ffp-contract=off', language : 'cpp')
elif not msvc
  add_project_arguments('-ffp-contract=off', language : 'cpp')
endif

# SIMD kernels, each in its own library with its own instruction set flags; selected at run time (simd/cpu.cpp).
cpu = host_machine.cpu_family()
simd_libs = []
if cpu == 'x86_64' or cpu == 'x86'
  add_project_arguments('-DVCM_X86', language : 'cpp')
  simd = {
    'sse2' : {'msvc' : [], 'gcc' : ['-msse2']},
    'sse41' : {'msvc' : [], 'gcc' : ['-msse4.1']},
    'avx' : {'msvc' : ['/arch:AVX'], 'gcc' : ['-mavx']},
    'avx2' : {'msvc' : ['/arch:AVX2'], 'gcc' : ['-mavx2']},
  }
  foreach name, s : simd
    simd_libs += static_library('kernels_' + name, 'simd/kernels_' + name + '.cpp',
      cpp_args : (msvc and not clang_cl) ? s['msvc'] : s['gcc'],
      gnu_symbol_visibility : 'hidden',
      pic : true
    )
  endforeach
elif cpu == 'aarch64'
  add_project_arguments('-DVCM_NEON', language : 'cpp')
  sources += 'simd/kernels_neon.cpp'
endif

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
module_kwargs = {}
if host_machine.system() == 'darwin'
  module_kwargs += {'name_suffix' : 'dylib'}
endif

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure : false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  libdir = join_paths(get_option('prefix'), get_option('libdir'))
  if system_vs_dep.found()
    libdir = system_vs_dep.get_variable(pkgconfig : 'libdir', default_value : libdir)
  endif
  install_dir = join_paths(libdir, 'vapoursynth')
endif

shared_module('vcm', sources,
  dependencies : deps,
  include_directories : [include_directories('.'), avisynth_inc],
  link_with : simd_libs,
  install : true,
  install_dir : install_dir,
  gnu_symbol_visibility : 'hidden',
  kwargs : module_kwargs
)

# Every SIMD tier against plain C++ loops on random planes (meson test); not part of wheel builds.
if not get_option('python_package')
  kernel_sources = ['test/kernel_test.cpp', 'simd/cpu.cpp']
  if cpu == 'aarch64'
    kernel_sources += 'simd/kernels_neon.cpp'
  endif
  kernel_test = executable('kernel_test', kernel_sources,
    link_with : simd_libs,
    install : false
  )
  test('kernels', kernel_test, timeout : 300)
endif
