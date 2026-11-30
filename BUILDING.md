# Building the Windows CUDA wheel

These are the exact steps used for the published wheel. Run everything from
**Developer PowerShell for VS 2022**.

## Requirements

| Component | Used | Notes |
|---|---|---|
| Visual Studio 2022 Build Tools | MSVC 19.44 | C++ workload. **VS 2026 fails** (`Conan: Unknown MSVC compiler version`) |
| CUDA Toolkit | 12.9 | 12.8 or newer is needed for `sm_120`. **CUDA 13 fails** (CCCL needs C++17; Aer builds with `-std=c++14`) |
| Python | 3.12 (`py -3.12`) | 3.14 is not supported by this toolchain |
| CMake | 3.31.x (`cmake<4`) | CMake 4 is rejected by the old scikit-build / Conan setup |
| Conan | 1.66 (`conan<2`) | |
| pybind11 | 3.1.0 (`>=3`) | Aer needs `pybind11/native_enum.h`, present only in 3.x |
| scikit-build | 0.19.1 | |

## Source changes

Both fixes are already committed on the `windows-cuda` branch. Apply them by hand only
if you build from vanilla upstream (commit `cb25c058`).

**`CMakeLists.txt`**: the regex that derives `CMAKE_CUDA_ARCHITECTURES` matched exactly
two digits, so `sm_120` became `12` and nvcc failed with
`Unsupported gpu architecture 'compute_12'`.

```diff
-string(REGEX MATCHALL "sm_[0-9][0-9]" CUDA_SM "${AER_CUDA_ARCH_FLAGS}")
+string(REGEX MATCHALL "sm_[0-9]+" CUDA_SM "${AER_CUDA_ARCH_FLAGS}")
```

**`qiskit_aer/backends/wrappers/aer_controller_binding.hpp`**: nvcc rejects the chained
`.cast<...>()` calls in `read_value` when combined with pybind11 3.x (errors
`type name is not allowed` and `expected an expression`). Use `py::cast<...>(...)`:

```diff
 template <typename T>
 void read_value(const py::tuple &t, size_t index, optional<T> &v) {
-  if (t[index].cast<py::tuple>()[0].cast<bool>())
-    v.value(t[index].cast<py::tuple>()[1].cast<T>());
+  if (py::cast<bool>(py::cast<py::tuple>(t[index])[0]))
+    v.value(py::cast<T>(py::cast<py::tuple>(t[index])[1]));
 }
```

## 1. CUDA path without spaces

The final link step breaks on spaces (`cannot open input file 'Files\NVIDIA.obj'`).
Create a junction:

```powershell
cmd /c mklink /J C:\CUDA129 "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
```

## 2. Environment

```powershell
git clone https://github.com/antodellarte/qiskit-aer-cuda-windows.git
cd qiskit-aer-cuda-windows
git checkout windows-cuda

py -3.12 -m venv build-venv
.\build-venv\Scripts\Activate.ps1
python -m pip install -U pip setuptools wheel
pip install -r requirements-dev.txt
pip install "cmake<4" ninja scikit-build "pybind11>=3" "conan<2"      # pins last

$env:CUDA_PATH = "C:\CUDA129"
$env:PATH = "C:\CUDA129\bin;$env:PATH"
nvcc --version        # must report 12.9
```

## 3. Patch CMake's FindCUDA (outside the repository)

The legacy `FindCUDA` module only accepts single digit architectures such as `8.6`, not `12.0` (`Unknown CUDA Architecture Name 12.0`). 

Allow more than one digit:

```powershell
$d = python -c "import cmake; print(cmake.CMAKE_DATA)"
$m = Get-ChildItem "$d\share\cmake-*\Modules\FindCUDA\select_compute_arch.cmake"
Copy-Item $m.FullName "$($m.FullName).bak"
$t = [IO.File]::ReadAllText($m.FullName)
$old = '^([0-9]\\.[0-9](\\([0-9]\\.[0-9]\\))?)$'
$new = '^([0-9]+\\.[0-9]+(\\([0-9]+\\.[0-9]+\\))?)$'
[IO.File]::WriteAllText($m.FullName, $t.Replace($old, $new))
```

## 4. Build

```powershell
python setup.py bdist_wheel --build-type=Release -- `
  -G Ninja `
  '-DAER_THRUST_BACKEND=CUDA' `
  '-DCUDA_TOOLKIT_ROOT_DIR=C:/CUDA129' `
  '-DAER_CUDA_ARCH=7.5;8.6;8.9;12.0+PTX' 2>&1 | Tee-Object build.log
```

A multi-architecture build takes much longer than a single-architecture one.

## 5. Verify

```powershell
Select-String build.log -Pattern 'CMAKE_CUDA_ARCHITECTURES' | Select-Object -First 1
```

Expected: `CMAKE_CUDA_ARCHITECTURES = 75;86;89;120`.

Install the wheel in a clean environment, then inspect the binary (as described in README.md):

```powershell

pip install --force-reinstall --no-deps (Get-ChildItem dist\*.whl).FullName
cd C:\
$pyd = python -c "import os; os.add_dll_directory(r'C:\CUDA129\bin'); import qiskit_aer.backends.controller_wrappers as m; print(m.__file__)"
cuobjdump --list-elf $pyd
cuobjdump --list-ptx $pyd
```

Expected: cubins for `sm_75`, `sm_86`, `sm_89` and `sm_120`, and a PTX entry for each of them. Each appears twice (two CUDA translation units), so 8 entries per command. 

Then run a real GPU simulation:

```python
import os
os.add_dll_directory(r"C:\CUDA129\bin")
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

sim = AerSimulator(method="statevector", device="GPU")
qc = QuantumCircuit(25); qc.h(range(25)); qc.measure_all()
print(sim.run(transpile(qc, sim), shots=100).result().success)
```

Run it from a directory other than the source tree, otherwise Python imports the
uncompiled sources (`No module named ...controller_wrappers`).

## 6. Checksums

```powershell
$w = Get-ChildItem dist\*.whl
"$((Get-FileHash $w -Algorithm SHA256).Hash.ToLower())  $($w.Name)" | Set-Content dist\SHA256SUMS.txt -Encoding ascii
```

## Troubleshooting

| Error | Cause / fix |
|---|---|
| `Conan: Unknown MSVC compiler version [1951]` | VS 2026; use VS 2022 Build Tools |
| `Unknown CUDA Architecture Name 12.0` | Apply the FindCUDA patch (step 3) |
| `Unsupported gpu architecture 'compute_12'` | Use the `CMakeLists.txt` fix on the `windows-cuda` branch |
| `cannot open input file 'Files\NVIDIA.obj'` | CUDA path contains spaces (step 1) |
| `C1189 ... /Zc:preprocessor` | CUDA 13.x; use 12.9 |
| `pybind11/native_enum.h: No such file` | pybind11 < 3 |
| `type name is not allowed` in `aer_controller_binding.hpp` | Missing the `read_value` fix |
