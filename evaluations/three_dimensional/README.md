# Falcons 三维插值误差预算搜索

目标是在给定逐点绝对误差上限时缩小完整 Falcons 码流。以 OpenSDC-Bench 锁定的 opensdc-org/Falcons 提交 `c107f20463a157a2cc6024058108f6f592e58ea5` 为基线。实验借用 AlphaEvolve 的候选生成、自动评分和迭代筛选方法，由 Codex 提出候选，本地 C++ 评估器调用 Falcons 公共 API。方法来源见 [AlphaEvolve 技术报告](https://arxiv.org/abs/2506.13131)。

## 搜索

开发集使用 SPERR 示例中的完整 wmag128 和三维 vorticity，均为 float32。绝对容差取每个场值域的 1%、0.1%、0.01%。候选须逐点通过有限值及绝对误差检查，然后按六条完整码流的总字节数排名。基线总计 4,242,877 字节。

| 轮次 | 比较内容 | 本轮最优 | 开发集总字节 |
|---|---|---|---:|
| 一 | 用四组固定 α、β 替换原值 (1.25, 2)，再选择插值算法与方向 | (1, 1) | 4,210,072 |
| 二 | 保留原版的方向选择，再试压一组参数，按样本收益决定是否切换 | (1, 1)，样本压缩比有提升就切换 | 4,220,938 |
| 三 | 依据原版四次试压中的最佳样本压缩比，在第一轮的两组较优参数间切换；比较阈值 4、8、12、16、24 | 阈值 8 | 4,199,825 |

第一轮固定 (1, 1) 在最宽容差的 wmag 上使码流增大 3.37%。第二轮表明样本上胜出也可能使完整码流变大。第三轮保留原版的算法和方向搜索，复用其样本压缩比。比值 ≤ 8 时选择 (1, 1)，各插值层使用同一误差上限；比值 > 8 时选择 (1.1, 1.5)，较粗插值层使用稍紧的上限。最终规则没有增加试压次数，仅在执行自动调参的三维数据上生效。对应三轮的逐例结果为 fixed.csv、adaptive.csv、gates.csv。

## 验证与取舍

Apple arm64、Apple Clang 17、Zstd 1.5.7，Release，串行编译路径，关闭浮点乘加融合。选定阈值后再评估完整 float64 density。基线和选定版本按轮交替先后，每个配置测量七次，计时包括 API 的分配与计算，排除文件读写。每个配置的字节数只计一次。

| 数据 | 原版总字节 | 优化总字节 | 节省 |
|---|---:|---:|---:|
| wmag128，128 × 128 × 128 | 3,235,955 | 3,203,069 | 1.02% |
| vorticity，41 × 128 × 128 | 1,006,922 | 996,756 | 1.01% |
| 留出 density，256 × 128 × 128 | 492,771 | 492,677 | 0.019% |

九组重建均满足给定的逐点误差上限。开发集各配置 RMSE 增加 2.5%～6.4%，留出集增加 9.3%～20.6%。density 宽、中、紧三档的码流大小分别变化 +1.90%、+0.10%、−0.22%。在该留出场上，累计只节省 94 字节，且牺牲了平均精度。按配置取耗时中位数再求和，density 编码耗时增加 0.28%，解码耗时增加 2.87%。测量范围限于本机串行路径，详见 dev.csv 和 holdout.csv。另测了 17³ 奇数尺寸及常数场，三档的字节数和误差均与基线相同，见 edge.csv；常数场按值域计算的绝对容差为零。上游 v11_tuning_test 亦已通过。

## 复现

从 Falcons-evolve 根目录执行以下命令。数据目录指向 NCAR/SPERR 的 test_data。评估器使用 Python 标准库以及本机的 Zstd、OpenMP 头文件和库。示例使用 Apple Silicon 上的 Homebrew 路径。

```sh
evaldir=evaluations/three_dimensional
prefix='/opt/homebrew/opt/libomp;/opt/homebrew/opt/zstd'
data=../SPERR-evolve/test_data
git worktree add --detach build/upstream c107f204
cmake -S "$evaldir" -B build/base-eval -DSOURCE="$PWD/build/upstream" -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_BUILD_TYPE=Release
cmake --build build/base-eval -j4
cmake -S "$evaldir" -B build/eval -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_BUILD_TYPE=Release
cmake --build build/eval -j4
for split in dev holdout edge; do
  python3 "$evaldir/compare.py" "$data" "$split" "build/$split.csv" baseline=build/base-eval/evaluate selected=build/eval/evaluate --repeat 7
done
```

如需重放三轮搜索，将 search.patch 应用到另一份基线源码，在配置评估器时用 SOURCE 指向该目录。compare.py 的参数采用「候选名=可执行文件」格式。以 fixed.csv、adaptive.csv 或 gates.csv 的 variant 列为候选名，baseline 指向原版，其余指向搜索版。搜索版才读取 FALCONS_SEARCH，最终编码器直接执行选定规则。
