import config.package
import os

class Configure(config.package.CMakePackage):
  def __init__(self, framework):
    config.package.CMakePackage.__init__(self, framework)
    self.name             = 'Umpire'
    self.gitcommit        = 'v2025.03.1'
    self.download         = ['git://https://github.com/LLNL/Umpire.git',
                             'https://github.com/LLNL/Umpire/archive/'+self.gitcommit+'.tar.gz']
    self.gitsubmodules    = ['blt', 'src/tpl/umpire/camp', 'src/tpl/umpire/fmt']
    self.includes         = ['umpire/Allocator.hpp']
    self.doNotCheckIncludes = 1
    self.liblist          = [['libumpire.a','libcamp.a'], ['libumpire.a']]
    self.buildLanguages   = ['Cxx']
    self.minCxxVersion    = 'c++17'
    self.precisions       = ['single','double']
    self.minCmakeVersion  = (3,23,0)
    return

  def setupDependencies(self, framework):
    config.package.CMakePackage.setupDependencies(self, framework)
    self.cuda   = framework.require('config.packages.CUDA', self)
    self.hip    = framework.require('config.packages.HIP', self)
    self.sycl   = framework.require('config.packages.SYCL', self)
    self.openmp = framework.require('config.packages.OpenMP', self)
    self.mpi    = framework.require('config.packages.MPI', self)
    self.deps   = []
    self.odeps  = [self.cuda, self.hip, self.sycl, self.openmp, self.mpi]
    return

  def formCMakeConfigureArgs(self):
    args = config.package.CMakePackage.formCMakeConfigureArgs(self)

    # Umpire common toggles
    # Default: build shared consistent with PETSc, disable examples/tests/tools
    if self.checkSharedLibrariesEnabled():
      args.append('-DBUILD_SHARED_LIBS=ON')
    else:
      args = self.rmArgsStartsWith(args,'-DBUILD_SHARED_LIBS')
      args.append('-DBUILD_SHARED_LIBS=OFF')

    # Turn on C interface
    args.append('-DUMPIRE_ENABLE_C=ON')

    # Turn off extras to speed the build in PETSc context
    args.append('-DUMPIRE_ENABLE_TOOLS=OFF')
    args.append('-DENABLE_TESTS=OFF')
    args.append('-DENABLE_BENCHMARKS=OFF')
    args.append('-DENABLE_EXAMPLES=OFF')

    # Backends
    args.append('-DENABLE_CUDA={}'.format('ON' if self.cuda.found else 'OFF'))
    args.append('-DENABLE_HIP={}'.format('ON' if self.hip.found else 'OFF'))
    args.append('-DENABLE_SYCL={}'.format('ON' if self.sycl.found else 'OFF'))
    args.append('-DENABLE_OPENMP={}'.format('ON' if self.openmp.found else 'OFF'))
    if hasattr(self, 'mpi') and self.mpi.found and not self.mpi.usingMPIUni:
      args.append('-DENABLE_MPI=ON')
    else:
      args.append('-DENABLE_MPI=OFF')

    # CUDA specifics
    if self.cuda.found:
      # Prefer cmake CUDA arch propagation
      args.extend(self.cuda.getCmakeCUDAArchFlag())

    # HIP specifics
    if self.hip.found:
      # Umpire relies on HIP toolchain; set HIP_ROOT_DIR if available
      if hasattr(self.hip,'hipDir'):
        args.append('-DHIP_ROOT_DIR='+self.hip.hipDir)
      # Set offload arch if available
      if hasattr(self.hip,'hipArch'):
        args.append('-DCMAKE_HIP_ARCHITECTURES='+self.hip.hipArch)
      # Help BLT/CMake locate hip-config.cmake explicitly
      try:
        hip_cmake_candidates = [
          os.path.join(self.hip.hipDir,'lib','cmake','hip'),
          os.path.join(self.hip.hipDir,'hip','lib','cmake','hip'),
        ]
        for cm_dir in hip_cmake_candidates:
          if os.path.isdir(cm_dir):
            args.append('-Dhip_DIR='+cm_dir)
            break
      except Exception:
        pass

    # TODO: SYCL specifics

    # Install layout consistent with PETSc external packages
    if self.argDB['prefix'] and not 'package-prefix-hash' in self.argDB:
      args.append('-DCMAKE_INSTALL_PREFIX:PATH='+os.path.abspath(os.path.expanduser(self.argDB['prefix'])))
    else:
      args.append('-DCMAKE_INSTALL_PREFIX:PATH='+self.installDir)

    # Allow users to pass extra cmake arguments
    dl_key   = 'download-'+self.downloadname.lower()+'-cmake-arguments'
    with_key = 'with-'+self.downloadname.lower()+'-cmake-arguments'
    if dl_key in self.argDB and self.argDB[dl_key]:
      args.append(self.argDB[dl_key])
    if with_key in self.argDB and self.argDB[with_key]:
      args.append(self.argDB[with_key])

    return args

  def configureLibrary(self):
    # Discover an externally-provided Umpire (and camp), if user specifies --with-umpire
    config.package.CMakePackage.configureLibrary(self)
    # If libs were found, try to augment with camp from same libdir
    try:
      if getattr(self, 'lib', None):
        libdirs = {os.path.dirname(p) for p in self.lib if isinstance(p, str) and p and os.path.dirname(p)}
        for d in list(libdirs):
          camp_static = os.path.join(d, 'libcamp.a')
          camp_shared = os.path.join(d, 'libcamp.' + self.setCompilers.sharedLibraryExt)
          if os.path.exists(camp_static) and camp_static not in self.lib:
            self.lib.append(camp_static)
          elif os.path.exists(camp_shared) and camp_shared not in self.lib:
            self.lib.append(camp_shared)
      # Expose macros for external case as well
      if getattr(self, 'include', None):
        incarg = '-I' + self.include[0]
      else:
        incarg = ''
      self.addDefine('HAVE_UMPIRE', 1)
      self.addMakeMacro('UMPIRE_INCLUDE', incarg)
      if getattr(self, 'lib', None):
        self.addMakeMacro('UMPIRE_LIB', ' '.join(map(self.libraries.getLibArgument, self.lib)))
      self.addMakeMacro('UMPIRE', 'yes')
    except Exception:
      pass
    return

  def Install(self):
    # Save version string if available
    try:
      output,err,ret = config.package.Package.executeShellCommand('git describe --abbrev=12 --dirty --always --tags', cwd=self.packageDir)
      if not err and not ret:
        self.foundversion = output
    except Exception:
      pass

    args = ' '.join(self.formCMakeConfigureArgs())
    conffile = os.path.join(self.packageDir,self.package+'.petscconf')
    fd = open(conffile, 'w')
    fd.write(args)
    fd.close()

    if not self.installNeeded(conffile):
      return self.installDir
    if not self.cmake.found:
      raise RuntimeError('CMake not found, needed to build '+self.PACKAGE+'. Rerun configure with --download-cmake.')

    # clean build dir
    folder = os.path.join(self.packageDir, 'petsc-build')
    if os.path.isdir(folder):
      import shutil
      shutil.rmtree(folder)
    os.mkdir(folder)

    if not hasattr(self.framework, 'packages'):
      self.framework.packages = []
    self.framework.packages.append(self)

    # these checks are usually done in configureLibrary; emulate minimal vars for make macros
    if self.argDB['prefix'] and not 'package-prefix-hash' in self.argDB:
      self.directory = os.path.abspath(os.path.expanduser(self.argDB['prefix']))
      self.include_a = '-I'+os.path.join(self.directory,'include')
      libdir         = os.path.join(self.directory,'lib')
    else:
      self.directory = self.petscdir.dir
      self.include_a = '-I'+os.path.join(self.petscdir.dir,self.arch,'include')
      libdir         = os.path.join(self.petscdir.dir,self.arch,'lib')
    # Collect libraries: always include umpire and camp
    self.lib_a = []
    need_link_dir = False
    for lname in ('umpire','camp'):
      static_p = os.path.join(libdir, 'lib'+lname+'.a')
      shared_p = os.path.join(libdir, 'lib'+lname+'.'+self.setCompilers.sharedLibraryExt)
      if os.path.exists(static_p):
        self.lib_a.append(static_p)
      elif os.path.exists(shared_p):
        self.lib_a.append(shared_p)
      else:
        self.lib_a.append('-l'+lname)
        need_link_dir = True
    if need_link_dir:
      self.lib_a.insert(0, '-L'+libdir)
    self.found_a = 1
    self.addDefine('HAVE_UMPIRE', 1)
    self.addMakeMacro('UMPIRE_LIB',' '.join(map(self.libraries.getLibArgument, self.lib_a)))
    self.addMakeMacro('UMPIRE_INCLUDE',self.include_a)

    # Configure and build immediately to satisfy dependent packages (e.g., hypre)
    self.addMakeMacro('UMPIRE','yes')
    try:
      self.logPrintBox('Compiling and installing Umpire; this may take several minutes')
      config.package.Package.executeShellCommand(self.cmake.cmake + ' .. ' + args, cwd=folder, timeout=2500, log=self.log)
      config.package.Package.executeShellCommand(self.cmake.cmake + ' --build . --parallel ' + str(self.make.make_np), cwd=folder, timeout=2500, log=self.log)
      config.package.Package.executeShellCommand(self.cmake.cmake + ' --install .', cwd=folder, timeout=2500, log=self.log)
    except RuntimeError as e:
      raise RuntimeError('Error building Umpire: '+str(e))
    return self.installDir