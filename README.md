# jiplib

jiplib is a C++ library with a Python wrapper for image processing for geospatial data implemented in JRC Ispra. Python users are encouraged to use [pyjeo](https://github.com/ec-jrc/jeolib-pyjeo), which includes jiplib and [miallib](https://github.com/ec-jrc/jeolib-miallib) as dependency submodules and provides the maintained Python interface. Standalone jiplib builds are mainly for legacy users and Linux system packaging.

# License

jiplib is released under the [GPLv3](https://www.gnu.org/licenses) license.

# Dependencies
 ## libraries: 

* gdal: MIT/X style https://gdal.org/license.html
* PROJ: MIT https://proj.org/about.html
* GNU compiler selection (gcc/g++): GPL v.3 https://gcc.gnu.org/onlinedocs/libstdc++/manual/license.html
* cmake: BSD 3 https://cmake.org/licensing/
* GNU Scientific library: GPL https://www.gnu.org/software/gsl/
* FANN: LGPL http://leenissen.dk/fann/wp/
* libsvm: modified BSD license https://www.csie.ntu.edu.tw/~cjlin/libsvm/COPYRIGHT
* libLAS: BSD https://liblas.org/
* jsoncpp: MIT https://github.com/open-source-parsers/jsoncpp/blob/master/LICENSE
* doxygen: GPL v.2 https://github.com/doxygen/doxygen/blob/master/LICENSE
* boost: BSD/MIT like https://www.boost.org/users/license.html
* SWIG: GPL v.3 http://www.swig.org/Release/LICENSE
* Python: Python Software Foundation License https://docs.python.org/3/license.html
* numpy: BSD https://numpy.org/license.html
* scipy: BSD https://www.scipy.org/scipylib/license.html
* Sphinx: BSD http://www.sphinx-doc.org/en/master/


# Installation procedure

For new Python installations, [pyjeo](https://github.com/ec-jrc/jeolib-pyjeo) is encouraged: it includes jiplib and [miallib](https://github.com/ec-jrc/jeolib-miallib) as submodules and builds them together. The standalone recipes below are mainly for legacy users and Linux system packagers; in that case miallib must be installed first.

## Understanding `STANDALONE_BUILD`

`CMakeLists.txt` defines `STANDALONE_BUILD` (default `OFF`):

| Value | Meaning |
| --- | --- |
| `OFF` (default) | **Subproject mode**, used when jiplib is built inside pyjeo. miallib is provided as an internal CMake target; `find_package(MIALLIB 1.2.1 QUIET NO_DEFAULT_PATH)` deliberately ignores `CMAKE_PREFIX_PATH`, and `cmake --install` does not install the C++ library. |
| `ON` | **Standalone mode**. `find_package(MIALLIB 1.2.1 REQUIRED)` searches the normal CMake prefixes (including `CMAKE_PREFIX_PATH`), and `cmake --install` installs `libjiplib.so`, headers and `jiplib.pc`; Python wheel creation is also enabled. |

**Always pass `-DSTANDALONE_BUILD=ON` when configuring jiplib by itself.** With the default `OFF` your `CMAKE_PREFIX_PATH` to miallib is ignored and `cmake --install` installs nothing.

Other useful options:

* `BUILD_WITH_PYTHON` (default `ON`): build the SWIG Python bindings and wheel (requires SWIG). Set to `OFF` for a C++-only installation, in which case no wheel is built or installed. Python development headers and NumPy are still required by the build-time code generators even when this option is `OFF`.
* `CREATE_WHEEL` (default `TRUE` when `BUILD_WITH_PYTHON=ON`): build `jiplib-<version>-py3-none-any.whl` during `cmake --build`. Set to `OFF` if you do not want the wheel.
* `CMAKE_INSTALL_PREFIX`: destination of the C++ library, headers and pkg-config file (default `/usr/local`, requires root; set to e.g. `$HOME/.local` for a rootless install).
* `CMAKE_PREFIX_PATH`: where to find installed miallib (and other CMake dependencies).
* `Python_EXECUTABLE`: Python interpreter used for the bindings and wheel. **Set this to your virtual environment's `python3`** when using a venv.
* `BUILD_WITH_FANN` (default `ON`), `BUILD_WITH_LIBLAS` (default `OFF`), `PROCESS_IN_PARALLEL` (default `ON`).

## 1. Install system build dependencies (requires root once)

On Debian/Ubuntu, have an administrator install:

```
sudo apt update
sudo apt install -yq \
  build-essential \
  cmake \
  pkg-config \
  libgsl-dev \
  libfann-dev \
  libgdal-dev \
  libjsoncpp-dev \
  libboost-filesystem-dev \
  libboost-serialization-dev \
  libpython3-dev \
  python3-numpy \
  python3-pip \
  python3-venv \
  swig
```

If you have no root access, ask your system administrator to install these packages, or provide them through Conda/conda-forge.

## 2. Build and install miallib first

```
git clone https://github.com/ec-jrc/jeolib-miallib.git
cd jeolib-miallib
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=<PREFIX>
cmake --build build
cmake --install build
```

Choose `<PREFIX>`:

* `/usr/local` for a system-wide install (prepend `sudo` to `cmake --install build` only).
* `$HOME/.local` (or any directory you own) for a user install — **no `sudo` anywhere**.

Using the same `<PREFIX>` for miallib and jiplib keeps everything together. For a rootless install you can set `export PREFIX="$HOME/.local"` once and reuse it in all commands below.

## 3. Build and install jiplib

Start from the root of the cloned `jeolib-jiplib` directory:

```
git clone https://github.com/ec-jrc/jeolib-jiplib.git
cd jeolib-jiplib
```

Then follow the scenario that matches your setup.

### Scenario A: System-wide install, with Python (root available)

A virtual environment is recommended for the Python part (it also avoids Debian's "externally-managed-environment" pip error):

```
python3 -m venv ~/.venvs/jiplib
source ~/.venvs/jiplib/bin/activate
pip install numpy

cmake -S . -B build \
  -DSTANDALONE_BUILD=ON \
  -DCMAKE_PREFIX_PATH=/usr/local \
  -DPython_EXECUTABLE="$(which python3)"
cmake --build build
sudo cmake --install build --component libraries  # libjiplib.so and jiplib.pc -> /usr/local
sudo cmake --install build --component headers    # headers -> /usr/local/include/jiplib
cmake --install build --component wheels          # Python wheel -> active venv (no sudo)
```

Using `--component` keeps the `wheels` step (which runs `pip install`) unprivileged so your venv stays owned by your user; plain `sudo cmake --install build` would also run pip as root.

### Scenario B: System-wide install, C++ only (no Python bindings)

```
cmake -S . -B build \
  -DSTANDALONE_BUILD=ON \
  -DCMAKE_PREFIX_PATH=/usr/local \
  -DBUILD_WITH_PYTHON=OFF
cmake --build build
sudo cmake --install build
```

### Scenario C: User directory, no root, with Python in a virtual environment

```
export PREFIX="$HOME/.local"
python3 -m venv ~/.venvs/jiplib
source ~/.venvs/jiplib/bin/activate
pip install numpy

# miallib must be installed in $PREFIX (see step 2)
cmake -S . -B build \
  -DSTANDALONE_BUILD=ON \
  -DCMAKE_PREFIX_PATH="$PREFIX" \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DPython_EXECUTABLE="$(which python3)"
cmake --build build
cmake --install build                     # -> $PREFIX/lib, $PREFIX/include, ...
cmake --install build --component wheels  # Python wheel -> active venv
```

The wheel bundles `libjiplib.so.1` and `libmiallib.so.2`, so `import jiplib` works after activating the venv. When importing from the build tree instead of the installed wheel, make miallib discoverable:

```
export LD_LIBRARY_PATH="$PREFIX/lib:$LD_LIBRARY_PATH"
```

### Scenario D: User directory, no root, C++ only

```
export PREFIX="$HOME/.local"
cmake -S . -B build \
  -DSTANDALONE_BUILD=ON \
  -DCMAKE_PREFIX_PATH="$PREFIX" \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DBUILD_WITH_PYTHON=OFF
cmake --build build
cmake --install build
```

Other C++ projects can then use this installation with `-DCMAKE_PREFIX_PATH="$PREFIX"`, and executables need `LD_LIBRARY_PATH="$PREFIX/lib:$LD_LIBRARY_PATH"` unless `$PREFIX/lib` is in the system linker path.

**Note for Python installations without a venv:** on Debian/Ubuntu with an "externally managed" system Python, `cmake --install build --component wheels` (which runs `pip install --force-reinstall`) is refused by pip. Either use a venv (recommended) or pass `-D_pip_args=--break-system-packages` (or `--user`) when configuring, so that flag is forwarded to pip.

## 4. Test the installation

From the repository root, run:

```
ctest --test-dir build --output-on-failure
```

`ctest` uses the interpreter given by `Python_EXECUTABLE`: keep the same virtual environment active, and set `LD_LIBRARY_PATH` to include `$PREFIX/lib` when miallib was installed in a user directory.

# Build documentation (users are encouraged to use pyjeo documentation)

Go to directory `doc` and run `make html`.
```
cd doc
make html
```
