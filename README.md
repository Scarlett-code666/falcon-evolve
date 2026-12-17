# falcon-evolve

在 Falcons 的三维压缩路径上，我测试了四类改动，目标是在满足逐点绝对误差上限的前提下，减少完整码流字节数或缩短编解码时间。

**主要发现**　主线复用原有试压结果来分配各插值层的误差预算，无需额外试压。开发集节省约 1%，留出场 density 三档合计只省 94 B。换到三个新完整场后，码流和均方根误差（RMSE）均增加。

| 改动与实验记录 | 方法 | 留出结果 |
| --- | --- | --- |
| [三维误差分配](evaluations/three_dimensional/README.md) · 主线 | 样本压缩比 ≤ 8 时各层使用相同容差，否则收紧粗层容差 | density 码流减少 0.019%，RMSE 增加 9.3%～20.6% |
| [插值轴序](https://github.com/Scarlett-code666/falcon-evolve/blob/cb10fb3b9bef7dee4e9d79c12c9b9dc978809624/evaluations/axis_order/README.md) · 分支可选 | 按插值残差筛出一个额外轴序与插值方式，再做样本比较 | 码流减少 0.23%，编码耗时增加 8.75% |
| [熵编码选择](https://github.com/Scarlett-code666/falcon-evolve/blob/f79aa55b92cf6be02cc294e4f552b18a6c8bacd1/evaluations/entropy/README.md) · 实验构建 | 按零值率和逃逸率选择差分与熵编码路径 | 重建逐字节一致，码流增加 0.43%，解码耗时减少 2.78% |
| [OpenMP 调度](https://github.com/Scarlett-code666/falcon-evolve/blob/874b1227a942499f849e863a0884a371566d3066/evaluations/openmp/README.md) · 评估器 | 四线程共享编码团队，串行复制输出，保留原解码调度 | 小块往返耗时减少 0.61%，大块增加 0.95% |

后三项各测了 100 组策略，均以 `12ff00f` 为起点，未合入主线。[云端完整场复测](https://github.com/Scarlett-code666/falcon-evolve/blob/5c1df19f8b8ea98aed6d739e44347a3e16e2603f/evaluations/cloud-cpu-2026-12-17/README.md)只比较主线误差分配与上游 `c107f204`。在值域的 0.1% 逐点上限下，Miranda 压力、Nyx x 向速度和 CESM CLOUD 码流分别增加 0.14%、3.86%、1.57%，双方都满足误差上限。

**下一步**　对照样本与完整场的实际节省率，统计误选率，测试分层抽样和保守回退能否同时控制码流大小、RMSE 与试压耗时。

---

# Falcons: Pushing the Speed-Ratio Limits of Lossy Compression for Parallel Scientific Applications

Falcons 1.1 writes data version 1.1.0 and does not check the recorded data
version when decoding. Streams from earlier versions are not supported;
decoding them may fail or produce incorrect results.

## Build & install

```bash
mkdir build && cd build
cmake -DCMAKE_INSTALL_PREFIX:PATH=[INSTALL_DIR] .. -DENABLE_AVX2=ON
make
make install
```

Executables land in `[INSTALL_DIR]/bin`, headers in `[INSTALL_DIR]/include`.

**SIMD / AVX2**
* `-DENABLE_AVX2=ON` turns on the AVX2 code paths (x86, needs CPU support) — a large speedup.
* On ARM use `-DENABLE_SVE2=ON` instead.
* With neither flag you get a portable scalar build. **Scalar, AVX2 and SVE2 all produce bit-identical output.**
* The SIMD flag is attached to the `Falcons` CMake target, so **everything that links `Falcons` inherits it automatically** — the `falcons` binary and the HDF5 filter. You only set it once, at configure time.

**Optional components**
* `-DBUILD_H5Z_FILTER=ON` also builds the HDF5 filter (requires the HDF5 development package).

## How to run

### Falcons executable
`tools/falcons/falcons` — command-line compression / decompression. Run it with no arguments to see usage.

### C++ API
* After installation, CMake consumers can use:

  ```cmake
  find_package(Falcons CONFIG REQUIRED)
  target_link_libraries(my_application PRIVATE Falcons::Falcons)
  ```

  The exported target provides the required FSE library and Zstd dependency.
* Include `Falcons/api/falcons.hpp` with a C++17 compiler. Configuration types live in namespace `Falcons`; the public entry points are `Falcons_compress` and `Falcons_decompress`.
```cpp
#include "Falcons/api/falcons.hpp"

Falcons::Config conf(dim0, dim1, dim2);          // n-D dimensions
conf.errorBoundMode = Falcons::EB_ABS;
conf.absErrorBound  = 1e-3;

size_t outSize;
char  *comp = Falcons_compress(conf, data, outSize);          // T* data -> compressed bytes
T     *dec  = Falcons_decompress<T>(conf, comp, outSize);     // -> reconstructed data

delete[] comp;
delete[] dec;
```
* **AVX2/SVE2:** compile the translation unit that includes the header with `-mavx2 -mfma` (x86) or `-march=armv8.6-a+sve2` (ARM). If you build through this project's CMake, linking the `Falcons` target adds the flag for you.

### Python API (pyfalcons)
* Install from this source tree with `pip install ./tools/pyfalcons`. See [the Python bindings](tools/pyfalcons).
```python
import numpy as np
from pyfalcons import falcons, falconsConfig, falconsErrorBoundMode, falconsAlgorithm

data   = np.random.rand(100, 200, 300).astype(np.float32)
config = falconsConfig()
config.errorBoundMode = falconsErrorBoundMode.ABS
config.absErrorBound  = 1e-3
# optional: config.cmprAlgo = falconsAlgorithm.INTERP_LORENZO

compressed, ratio       = falcons.compress(data, config, copy=True)
decompressed, config    = falcons.decompress(compressed, np.float32, data.shape)
max_err, psnr, nrmse    = falcons.verify(data, decompressed.reshape(data.shape))
```
* `falcons.compress` passes the NumPy buffer directly by default (`copy=False`), so Falcons may overwrite the input array in place. Pass `copy=True` to compress a private C-contiguous copy and leave the input unchanged. `falcons.decompress(compressed, dtype, shape)` recovers the Falcons configuration from the compressed stream, so passing the original `config` is optional.
* The wheel builds Falcons from source (with bundled Zstd). For a source build, `setup.py` **auto-detects the build machine's SIMD** — `-march=native` enables AVX2 on x86 and SVE2 on ARM, and stays scalar otherwise. Set `PYFALCONS_SIMD` to force a target (`avx2`, `sve2`, `native`, `none`, or a custom `-march=…`); see [`tools/pyfalcons/README.md`](tools/pyfalcons/README.md) for details.

### HDF5 filter (H5Z-Falcons)
* For C/C++, h5py, and DataLoader setup and examples, see the [H5Z-Falcons guide](tools/H5Z-Falcons/README.md).
* Located in `tools/H5Z-Falcons`; library target `hdf5falcons`. Build with `-DBUILD_H5Z_FILTER=ON` (requires HDF5).
* Add `-DENABLE_AVX2=ON` to vectorize the compression that runs *inside* the filter — the filter's CMake sets the SIMD flags explicitly, so it is AVX2/SVE2-accelerated just like the rest of Falcons.
* `falconsToHDF5` and `HDF5ToFalcons` (under `tools/H5Z-Falcons/test`) are provided for testing — e.g. `falconsToHDF5 -f data.dat 100 100 100` writes `data.dat.falcons.h5`, and `HDF5ToFalcons data.dat.falcons.h5` reconstructs it. The type flag is `-f` (float), `-d` (double), or `-i8/-u8/-i16/-u16/-i32/-u32/-i64/-u64` for integers.
* To use it as a dynamically-loaded HDF5 filter, point `HDF5_PLUGIN_PATH` at the built `libhdf5falcons`, then request filter id `40024` on your dataset-creation property list.

## Citation

If you use Falcons in your research, please cite:

```bibtex
@inproceedings{falcons2027,
  title     = {Falcons: Pushing the Speed-Ratio Limits of Lossy Compression for Parallel Scientific Applications},
  author    = {Bing Lu, Jinyang Liu, Xinyang Ma, Quantong Fu, Chenwei Hou, Zedong Liu, Wenjing Huang, Yida Gu, Xingchen Liu, Zheng Wei, Anbang Wu, Xiaofeng Hou, Chao Li, Guangming Tan, Minyi Guo, Dingwen Tao},
  booktitle = {Proceedings of the 32nd ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP '27)},
  year      = {2027},
  note      = {arXiv:2610.41209},
  url       = {https://arxiv.org/abs/2610.41209}
}
```

Paper: [arXiv:2610.41209](https://arxiv.org/abs/2610.41209)
