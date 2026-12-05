from setuptools import setup, find_packages, Extension
import subprocess
import os

libraries = ['boost_python','boost_numpy']
extra_objects = []

if 'VIRTUAL_ENV' in os.environ:
    # use local copy of boost libs
    boost_lib = os.path.join(os.environ['VIRTUAL_ENV'],'lib','libboost_python.so')
    if os.path.exists(boost_lib):
        extra_objects.append(boost_lib)
        libraries.remove('boost_python')
    boost_lib = os.path.join(os.environ['VIRTUAL_ENV'],'lib','libboost_numpy.so')
    if os.path.exists(boost_lib):
        extra_objects.append(boost_lib)
        libraries.remove('boost_numpy')

def check_output(*popenargs, **kwargs):
    return subprocess.check_output(*popenargs, text=True, **kwargs)

# For GEANT4.9.4 built without cmake
try:
    clhep_libs = check_output(['clhep-config', '--libs']).split()
except (OSError, subprocess.CalledProcessError):
    clhep_libs = []

include_dirs = ['src']
if 'VIRTUAL_ENV' in os.environ:
    include_dirs.append(os.path.join(os.environ['VIRTUAL_ENV'], 'include'))
try:
    import numpy
    include_dirs.append(numpy.get_include())
except ImportError:
    pass

try:
    geant4_cflags = check_output(['geant4-config', '--cflags']).split()
    geant4_libs = check_output(['geant4-config', '--libs']).split()
    ext_modules = [
        Extension('chroma.generator._g4chroma',
                  ['src/G4chroma.cc', 'src/GLG4Scint.cc'],
                  include_dirs=include_dirs,
                  extra_compile_args=['--std=c++11'] + geant4_cflags,
                  extra_link_args=geant4_libs + clhep_libs,
                  extra_objects=extra_objects,
                  libraries=libraries,
                  ),
        Extension('chroma.generator.mute',
                  ['src/mute.cc'],
                  include_dirs=include_dirs,
                  extra_compile_args=geant4_cflags,
                  extra_link_args=geant4_libs + clhep_libs,
                  extra_objects=extra_objects,
                  libraries=libraries),
    ]
except (OSError, subprocess.CalledProcessError):
    print('Building without Geant4')
    geant4_cflags = []
    geant4_libs = []
    ext_modules = []

setup(
    name = 'Chroma',
    version = '0.7',
    packages = find_packages(),
    include_package_data=True,

    scripts = ['bin/chroma-sim', 'bin/chroma-cam',
               'bin/chroma-geo', 'bin/chroma-bvh',
               'bin/chroma-server', 'bin/chroma-server-rat'],

    ext_modules = ext_modules,

    setup_requires = [],
    install_requires = ['pycuda', 'pytools', 'numpy>=1.6'],
    extras_require = {
        'camera': ['pygame'],
        'server': ['pyzmq'],
        'gdml': ['gmsh'],
        'analysis': ['uncertainties', 'scipy'],
        'docs': ['sphinx'],
    },
)
