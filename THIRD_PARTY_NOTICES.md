# Third-party notices

pqx_ext contains unmodified copies of the files listed in `PROVENANCE.txt`. Their licenses follow.

## exllamav3 v1.7.4 (commit 813d9d3f), MIT

Source: https://github.com/turboderp-org/exllamav3
Files: `csrc/vendor/exllamav3_ext/` (except `rocm/vendor/`). License file: `csrc/vendor/LICENSE`.
`csrc/bindings.cpp`, `csrc/pqx_compat.cuh` and the `csrc/optionb/` and `csrc/ext_rates/` files are derived from
this code and carry the same MIT notice, except `csrc/optionb/optionb_moe_plan.h`, `csrc/optionb/optionb_moe_bind.cpp`,
`csrc/ext_rates/ext_rates_plan.h` and `csrc/ext_rates/ext_rates_bind.cpp`, which are original code under `LICENSE`.

```
MIT License

Copyright (c) 2025 Turboderp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## rocm_wmma_gemm (vendored by exllamav3 for its ROCm WMMA GEMM), MIT

Files: `csrc/vendor/exllamav3_ext/rocm/vendor/rocm_wmma_gemm/`. License file in the same directory.
ROCm builds only.

```
MIT License

Copyright (c) 2024 Adel Johar

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
