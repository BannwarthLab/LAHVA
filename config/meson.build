fs = import('fs')
gpu = get_option('gpu')
gpu_static = get_option('gpu_static')
debug = get_option('buildtype')
os = host_machine.system()
c = meson.get_compiler('c')
cc = meson.get_compiler('cpp')
cc_id = cc.get_id()

has_nvcc = add_languages('cuda', native: false, required: gpu)
if has_nvcc == true
  nvcc = meson.get_compiler('cuda')
  if not cc.has_header('cublas_v2.h')
    has_nvcc = false
  endif
  if not cc.has_header('cusolverDn.h')
    has_nvcc = false
  endif
endif

# Silence warnings when built as a subproject
if meson.is_subproject()
  message('LAHVAs known warnings are disabled because LAHVA is built as a subproject')
  if cc_id == 'gcc' or cc_id == 'clang'
    add_project_arguments([
      '-Wno-unused-variable',
      '-Wno-unused-parameter',
      '-Wno-unused-but-set-variable',
      '-Wno-sign-compare',
      '-Wno-reorder',
      '-Wno-narrowing',
    ], language: 'cpp')
  elif cc_id == 'intel'
    add_project_arguments([
      '-diag-disable=2282',
      '-diag-disable=10441',
    ], language: 'cpp')
    if has_nvcc == true
    add_project_arguments([
      '-Xcompiler=-diag-disable=2282',
    ], language: 'cuda')
    endif
  endif
endif

if cc_id == 'gcc'
  add_project_arguments(
    language: 'cpp',
  )
elif cc_id == 'intel'
  add_project_arguments(
    '-traceback',
    language: 'cpp',
  )
elif cc_id == 'pgi' or cc_id == 'nvidia_hpc'
  add_project_arguments(
    '-Mbackslash',
    '-Mallocatable=03',
    '-traceback',
    language: 'cpp',
  )
endif

# MSVC links its C++ library by itself
is_msvc = cc.get_argument_syntax() == 'msvc'
if not is_msvc
  lib_deps += c.find_library('stdc++')
endif

# LAHVA exports nothing from a DLL, and without exports there is no import library to link with
if is_msvc and get_option('default_library') != 'static'
  error('With MSVC, LAHVA is a static library: set -Ddefault_library=static')
endif

if is_msvc
  # Standard C++, as with the other compilers; the sources are UTF-8
  add_project_arguments(['/permissive-', '/utf-8'], language: 'cpp')
endif

code = '''
  extern "C" {void dgetrf_(
    int const* m, int const* n,
    double* A, int const* lda, int* ipiv,
    int* info );}
  int main() { 
  int n = 2;
  int *ipiv = new int[n];
  int info = 0;
  double* a = new double[n*n]; 
  dgetrf_(&n, &n, a, &n, ipiv, &info); }
  '''


omp_dep = dependency('openmp', language: 'cpp', required: false)

if cc_id == 'intel' or cc_id == 'intel-llvm'
  # Use Intel's OpenMP for Intel compilers
  message('Using Intel OpenMP')
  intel_omp = cc.find_library('iomp5', required: false)
  if intel_omp.found()
    lib_deps += intel_omp
    # The library alone is not enough: without this flag the OpenMP pragmas are ignored
    add_project_arguments(['-qopenmp'], language: 'cpp')
  elif omp_dep.found()
    lib_deps += omp_dep
  endif
elif omp_dep.found()
  # Use system OpenMP (GCC's libgomp, Clang's libomp, etc.)
  lib_deps += omp_dep
elif build_machine.system() == 'darwin' and cc_id == 'clang'
  add_project_arguments(['-Xpreprocessor','-fopenmp'],language: 'cpp')
  add_project_arguments(['-I/opt/homebrew/opt/libomp/include'], language: 'cpp')
  add_project_link_arguments(['-lomp'],language: 'cpp')
  add_project_link_arguments(['-L/opt/homebrew/opt/libomp/lib'], language: 'cpp')
endif

# Disable C++ assertions in CUDA to avoid __builtin_printf errors with GCC 11+
if has_nvcc == true
  add_project_arguments(['-U_GLIBCXX_ASSERTIONS'], language: 'cuda')
endif

lapack_vendor = get_option('lapack')
if lapack_vendor == 'auto'
  if cc_id == 'intel'
    lapack_vendor = 'mkl'
  endif

  if cc_id == 'intel-llvm' or cc_id == 'intel-llvm-cl'
    lapack_vendor = 'mkl'
  endif
 
  if build_machine.system() == 'darwin'
    lapack_vendor = 'apple'
    
  endif
endif

if lapack_vendor == 'mkl'
  add_project_arguments(['-DW_MKL'], language: 'cpp')
  if has_nvcc == true
    add_project_arguments(['-DW_MKL'], language:  'cuda')
  endif
  mkl_dep = []
  if cc_id == 'intel' or cc_id == 'intel-llvm'
    mkl_dep += cc.find_library('mkl_intel_lp64')
    mkl_dep += cc.find_library('mkl_tbb_thread')
    mkl_dep += cc.find_library('intlc', required: false)
  elif cc_id == 'gcc'
    mkl_dep += cc.find_library('mkl_gf_lp64')
    mkl_dep += cc.find_library('mkl_gnu_thread')
  elif is_msvc
    # MSVC, and Intel's compiler on Windows: MKL's DLLs, and the OpenMP they use
    mkl_dep += cc.find_library('mkl_intel_lp64_dll')
    mkl_dep += cc.find_library('mkl_intel_thread_dll')
    mkl_dep += cc.find_library('libiomp5md')
    if cc_id == 'msvc'
      # Intel's OpenMP also does the work of MSVC's own (vcomp): with both, each would start its threads
      mkl_dep += declare_dependency(link_args: ['/NODEFAULTLIB:vcomp', '/NODEFAULTLIB:vcompd'])
    endif
  else
    error('MKL not supported for this compiler')
  endif

  mkl_dep += cc.find_library(is_msvc ? 'mkl_core_dll' : 'mkl_core')
  lib_deps += mkl_dep

elif lapack_vendor == 'mkl-rt'
  mkl_dep = cc.find_library('mkl_rt')
  lib_deps += mkl_dep

elif lapack_vendor == 'openblas'
  openblas_dep = dependency('openblas', required: false)
  if not openblas_dep.found()
    message('OpenBLAS not found, trying to find it using cc.find_library')
    openblas_dep = cc.find_library('openblas', required: false)
  endif
  lib_deps += openblas_dep
  
  if fs.exists('/usr/include/openblas')
    inc_dirs += include_directories('/usr/include/openblas')
  endif
  if fs.exists('/usr/include/x86_64-linux-gnu/openblas')
    inc_dirs += include_directories('/usr/include/x86_64-linux-gnu/openblas')
  endif
  if not cc.links(code, dependencies: openblas_dep, name: 'lapack_dsytrs', args: is_msvc ? [] : ['-lopenblas'])
    lapack_dep = dependency('lapack', required: false)
    
    if not lapack_dep.found()
      lapack_dep = cc.find_library('lapack')
    endif
    lib_deps += lapack_dep
  endif
elif lapack_vendor == 'custom'
  foreach lib: get_option('custom_libraries')
    lib_deps += cc.find_library(lib)
  endforeach
elif lapack_vendor == 'apple'
  openblas_dep = dependency('openblas', required: false)
  if not openblas_dep.found()
    add_project_link_arguments(['-framework','Accelerate'], language: 'cpp')
    add_project_arguments(['-D_APPLE'],language: 'cpp') 
  else
    lib_deps += openblas_dep
  endif
  

else
  
  blas_dep = dependency('blas', required: false, method : 'cmake')
  if not blas_dep.found()
    blas_dep = dependency('blas', required: false, method : 'pkg-config')
  endif
  if not blas_dep.found()
    blas_dep = dependency('blas', required: false, method : 'system')
  endif
  if not blas_dep.found()
    if fs.exists('/usr/include/cblas')
      include_directories('/usr/include/cblas')
    endif
    if fs.exists('/usr/include/x86_64-linux-gnu/cblas')
      include_directories('/usr/include/x86_64-linux-gnu/cblas')
    endif
    blas_dep = cc.find_library('blas')
  endif
  lib_deps += blas_dep
  if not cc.links(code, dependencies: blas_dep)
    lapack_dep = dependency('lapack', required: false, method : 'cmake')
    if not lapack_dep.found()
      lapack_dep = dependency('lapack', required: false, method : 'pkg-config')
    endif
    if not lapack_dep.found()
      lapack_dep = dependency('lapack', required: false, method : 'system')
    endif
  
    if not lapack_dep.found()
      if fs.exists('/usr/include/lapack')
        include_directories('/usr/include/lapack')
      endif
      if fs.exists('/usr/include/x86_64-linux-gnu/lapack')
        include_directories('/usr/include/x86_64-linux-gnu/lapack')
      endif
      lapack_dep = cc.find_library('lapack')
    endif
    lib_deps += lapack_dep
  endif
endif

if lapack_vendor != 'mkl'
if cc.has_header('lapack.h')
  message('LAPACK header found')
else
  message('LAPACK not found, using netlib headers')
  add_project_arguments(['-DNETLIB_HEADER'], language: 'cpp')
  if has_nvcc == true
    add_project_arguments(['-DNETLIB_HEADER'], language: 'cuda')
  endif
endif
endif

if cc.has_header('cblas/cblas.h')
  message('CBLAS header found')
  add_project_arguments(['-DCBLAS_HEADER'], language: 'cpp')
endif

has_gpu = false
if has_nvcc == true
  has_gpu = true
  arches = get_option('gpu_arch')
  cublas = nvcc.find_library('cublas', required: gpu)
  if not cublas.found()
    has_gpu = false
  else
    cusolver = nvcc.find_library('cusolver', required: gpu)
    if not cusolver.found()
      has_gpu = false
    else
      cusparse = nvcc.find_library('cusparse', required: gpu)
      if not cusparse.found()
        has_gpu = false
      endif
    endif
  endif
endif

if has_gpu == true and gpu_static == false
  lib_deps += cublas
  lib_deps += cusolver
  lib_deps += cusparse
  cuda = dependency('cuda', modules: ['cudart'])
  lib_deps += cuda
elif has_gpu == true and gpu_static == true
  # If user requested static linking of NVIDIA libraries, try to find and prefer the static variants.
    cudart_static = nvcc.find_library('cudart_static', required: false)
    cublas_static = nvcc.find_library('cublas_static', required: false)
    cublasLt_static = nvcc.find_library('cublasLt_static', required: false)
    cusolver_static = nvcc.find_library('cusolver_static', required: false)
    cusparse_static = nvcc.find_library('cusparse_static', required: false)
    culibos = nvcc.find_library('culibos', required: false)
    if cudart_static.found() and cublas_static.found() and cublasLt_static.found() and cusolver_static.found() and cusparse_static.found() and culibos.found()
      lib_deps += cudart_static
      lib_deps += cublas_static
      lib_deps += cublasLt_static
      lib_deps += cusolver_static
      lib_deps += cusparse_static
      lib_deps += culibos
      message('LAHVA: using static NVIDIA CUDA libraries')
    else
      message('LAHVA: gpu_static requested but static NVIDIA libraries not found; falling back to dynamic libraries')
    endif
endif
if has_gpu == true
  foreach arch : arches
    if arch == 'native'
      add_project_arguments(['-arch=@0@'.format(arch)], language: 'cuda')
    else
      add_project_arguments(['-gencode=arch=compute_@0@,code=sm_@1@'.format(arch, arch)], language: 'cuda')
    endif
  endforeach
  if cc_id != 'gcc'
    cc_bin = find_program(cc.cmd_array()[0])
    add_project_arguments(['--allow-unsupported-compiler', '-ccbin', cc_bin.full_path()], language: 'cuda')
  endif
  add_project_arguments(['-D_CUDA'], language: ['cuda', 'cpp'])
endif


if debug == 'release'
  add_project_arguments('-DNDEBUG', language: 'cpp')
  if has_nvcc == true
    add_project_arguments('-DNDEBUG', language: 'cuda')
  endif
endif

