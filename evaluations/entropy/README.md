# 熵编码选择实验

以 `12ff00f` 为基线，比较三种已有编码器与两种差分选项。编码路径的数字标识为 RLE+FSE（0）、一阶 tANS（1）和 byte-split FSE（2），第二位表示是否使用 16 位差分。原有插值调参及最终 Zstd 在全部测量中照常执行。

候选策略沿用原有窗口抽样，并统计差分后的零值比例和 tANS 逃逸比例。根据差分增加的零值比例决定是否差分，然后用相应的零值比例选择 RLE，用相应的逃逸比例在 tANS 与 byte-split FSE 间选择。策略沿用小码流 RLE 回退。候选仅在以 `Falcons_ENTROPY_EXPERIMENT` 构建的评估器中启用，常规构建继续使用原选择规则。

## 结果

100 组阈值在开发集的 15 个配置上产生了 32 种不同的编码路径组合。开发集选出的 [第 026 组](iterations/026.json) 使用 RLE 阈值 0.65、byte-split 阈值 0.03 和差分阈值 0.005。直接复测时，该策略在全部开发配置上与基线选择了同一路径。

| 数据 | 基线总字节 | 026 总字节 | 编码耗时变化 | 解码耗时变化 |
|---|---:|---:|---:|---:|
| 开发集，5 个字段 × 3 档误差 | 1,122,433 | 1,122,433 | −0.59% | +0.06% |
| 留出集，5 个独立字段 × 3 档误差 | 954,030 | 958,113 | +1.44% | −2.78% |

留出集上，Hurricane 气压场在 `1e-3` 档的码流缩小 3.22%，NYX 重子密度场在 `1e-4` 档增大 6.17%。重建值逐字节与基线一致。耗时变化取每例七次测量的中位数，再对各例相对基线的比值求几何平均。计时仅覆盖本机串行路径和这些子体积。逐例结果见[开发集](results/dev.json)和[留出集](results/holdout.json)。

## 复现

先用共享数据准备脚本生成 `manifest.tsv`。分隔符为制表符，字段为 `split dataset field dtype d0 d1 d2 path`。形状按 C 顺序，数据为本机可读的 little-endian float32 或 float64。

```sh
cmake -S evaluations/entropy -B build/entropy -DCMAKE_BUILD_TYPE=Release \
  '-DCMAKE_PREFIX_PATH=/opt/homebrew/opt/libomp;/opt/homebrew/opt/zstd'
cmake --build build/entropy -j2

python3 evaluations/entropy/run.py measure build/entropy/evaluate_entropy \
  /path/to/manifest.tsv build/entropy/matrix.csv
python3 evaluations/entropy/run.py sweep build/entropy/matrix.csv build/entropy/replay

winner=evaluations/entropy/iterations/026.json
python3 evaluations/entropy/run.py measure build/entropy/evaluate_entropy \
  /path/to/manifest.tsv build/entropy/dev.csv --policy "$winner" --repeat 7
python3 evaluations/entropy/run.py report build/entropy/dev.csv build/entropy/dev.json --replay "$winner"
python3 evaluations/entropy/run.py measure build/entropy/evaluate_entropy \
  /path/to/manifest.tsv build/entropy/holdout.csv --split holdout --policy "$winner" --repeat 7
python3 evaluations/entropy/run.py report build/entropy/holdout.csv build/entropy/holdout.json
```

上面的 `winner` 路径复测本分支的第 026 组，重新搜索时可以指定 `sweep` 输出的候选文件。测量排除文件读取、输入拷贝与误差校验，包含公共 API 的分配。每个数据场测试相对值域误差界 `1e-2`、`1e-3`、`1e-4`。每例先预热，在后续重复中轮转路径顺序，按配置取时间中位数。每次解码均校验逐点误差界，重建结果也逐字节对照基线。

100 个候选是 5 个 RLE 门槛 × 5 个 byte-split 门槛 × 4 个差分门槛。搜索在开发集上完成，按规则从六条已实际执行的完整压缩路径中选取每个场和误差档的结果。保留回放的路径、完整码流字节数和时间比。直接重跑胜出的规则，核对开发集的路径及字节数与回放一致，再只用这一规则测留出集。

筛选条件为总码流增幅 ≤2%、单例码流增幅 ≤8%、编码耗时比几何平均增幅 ≤10%。满足条件的候选用码流、编码时间和解码时间三项的对数加权评分（权重分别为 0.40、0.15、0.45），分数越小越优。耗时按同样本基线归一化。没有通过筛选的候选时，评分最优的规则仍可作为对照复测。
