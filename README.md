# qiskit-aer-cuda-windows

**Unofficial Windows x64 CUDA build of [Qiskit Aer](https://github.com/Qiskit/qiskit-aer).**
*Not affiliated with or endorsed by IBM or the Qiskit project.*

[![License](https://img.shields.io/github/license/antodellarte/qiskit-aer-cuda-windows?style=popout-square)](https://github.com/antodellarte/qiskit-aer-cuda-windows/blob/windows-cuda/LICENSE.txt) [![Build](https://github.com/antodellarte/qiskit-aer-cuda-windows/actions/workflows/build-windows-cuda.yml/badge.svg?branch=windows-cuda)](https://github.com/antodellarte/qiskit-aer-cuda-windows/actions/workflows/build-windows-cuda.yml)[![GPU Tests](https://github.com/antodellarte/qiskit-aer-cuda-windows/actions/workflows/test-windows-cuda-gpu.yml/badge.svg?branch=windows-cuda)](https://github.com/antodellarte/qiskit-aer-cuda-windows/actions/workflows/test-windows-cuda-gpu.yml)[![Python](https://img.shields.io/badge/Python-3.12-blue?style=popout-square&logo=python)](https://www.python.org/) [![CUDA](https://img.shields.io/badge/CUDA-12.9-green?style=popout-square&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit) [![GPU Architectures](https://img.shields.io/badge/GPU-RTX%2020%2F30%2F40%2F50%20Series-76B900?style=popout-square&logo=nvidia)](https://github.com/antodellarte/qiskit-aer-cuda-windows) [![Platform](https://img.shields.io/badge/Platform-Windows%20x64-blue?style=popout-square&logo=windows)](https://github.com/antodellarte/qiskit-aer-cuda-windows) [![GitHub Release](https://img.shields.io/github/v/release/antodellarte/qiskit-aer-cuda-windows?style=popout-square)](https://github.com/antodellarte/qiskit-aer-cuda-windows/releases)




Qiskit Aer's official GPU wheels are published for Linux only. This fork provides a prebuilt Windows wheel with the CUDA (Thrust) backend, plus the small source fixes and the notes needed to build it yourself.

## Download

Get the wheel and `SHA256SUMS.txt` from the **Releases** page of this repository.

| | |
|---|---|
| Platform | Windows x64 |
| Python | 3.12 (`cp312`) |
| CUDA toolkit used to build | 12.9 (runtime libraries are **not** bundled) |
| GPU architectures (native code) | `sm_75` (RTX 20 / GTX 16), `sm_86` (RTX 30), `sm_89` (RTX 40), `sm_120` (RTX 50); PTX is embedded for each of them |
| No native code | Data-center parts such as `sm_80` / `sm_90` / `sm_100`, and GPUs older than Turing. They might run through the driver's PTX JIT, but this is untested |

## Install
Verify the download first:

```powershell
(Get-FileHash .\qiskit_aer-*.whl -Algorithm SHA256).Hash.ToLower()
```

and compare with `SHA256SUMS.txt`.

Use a fresh virtual environment: the wheel replaces any CPU-only `qiskit-aer`.

```powershell
py -3.12 -m venv aer-cuda
.\aer-cuda\Scripts\Activate.ps1
pip install qiskit
pip install --force-reinstall --no-deps .\qiskit_aer-<version>-cp312-cp312-win_amd64.whl
```



## Use

You need an NVIDIA driver and the CUDA 12.x runtime libraries. Make the CUDA `bin`
folder visible to Python before importing Aer:

```python
import os
os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin")

from qiskit_aer import AerSimulator
print(AerSimulator().available_devices())          # ('CPU', 'GPU')

sim = AerSimulator(method="statevector", device="GPU")
```

Statevector memory grows as $2^n \times C$: with 8 GB of VRAM, about
28 qubits in double precision and 29 in single precision.

## Testing status

Only the following configurations have been tested on real hardware:

| GPU | Architecture | Driver | CUDA | Python |
|---|---|---|---|---|
| RTX 5060 Laptop (8 GB) | sm_120 | 617.42 (Studio)| 12.9 | 3.12 |
|RTX 3080 (10 GB) | sm_86 | 621.40 (Game-Ready)| 12.9 | 3.12|

The other architectures are compiled into the wheel but **have not been run on
physical hardware**. Reports from other GPUs are welcome as issues.

## Changes with respect to upstream

- `CMakeLists.txt`: the regex that derives `CMAKE_CUDA_ARCHITECTURES` matched exactly
  two digits (`sm_[0-9][0-9]`), so `sm_120` was truncated to `12` and nvcc failed.
  Now `sm_[0-9]+`. This is a candidate for an upstream pull request.
- `qiskit_aer/backends/wrappers/aer_controller_binding.hpp`: `read_value` uses
  `py::cast<...>(...)` instead of chained `.cast<...>()` calls, which nvcc rejected
  together with pybind11 3.x.

Building also needs a one-line patch to CMake's legacy `FindCUDA` module, which lives
outside this repository. See [BUILDING.md](BUILDING.md).

## Build from source

See [BUILDING.md](BUILDING.md).

## License

Qiskit Aer is licensed under the Apache License 2.0 (see `LICENSE.txt`). This fork
keeps that license and the upstream copyright notices. The modifications are listed
above and are visible in the commit history.
