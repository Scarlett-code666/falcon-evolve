# Three-dimensional interpolation axis order

Falcons at `12ff00f` automatically tests the two endpoint orders 012 and 210 in
both linear and cubic mode. Its serial encoder and decoder also support 021,
102, 120 and 201 through the generic interpolation kernel. This experiment
measures all 12 fixed-mode combinations and the public automatic path. It
keeps the automatic path's anchor stride and its selected α and β for the
fixed trials so that level bounds stay comparable.

## Search

The primary metric is the sum of complete stream sizes at relative error
bounds of 1%, 0.1% and 0.01% of each array's range. All runs check the decoded
shape, finite reconstruction, and the absolute pointwise bound. Each
measurement includes compressed bytes, errors, and median encode/decode
times, with file I/O, input copying, and validation outside the timers.
Alternating candidates across repetitions reduces order effects. This serial
Apple arm64 experiment uses scalar kernels and measures the codec API.

Each policy adds a shortlist to the four stock candidates. It ranks the
other eight candidates by the 1:2:4 weighted residual statistic along their
three interpolation passes, computed on the stock sample blocks. Linear and
cubic costs use their respective interpolating stencils. The five choices are
mean absolute normalized error, mean squared normalized error, mean log
error, fraction exceeding the tolerance, and mean error clipped at one
tolerance. For each statistic the search tries five shortlist sizes and four
required sample savings (0%, 0.5%, 2%, 5%), making 100 policy replays.
A policy tries its shortlist on the original sample and uses the best extra
candidate when it clears its threshold against the actual stock sample score.

Each replay commit records the policy and selects from independently measured
complete streams, reports the selected candidate's errors, and estimates
encode time by adding the measured feature/extra trials and the stock
tuning overhead (when replacing the stock codec path). Timing from replays
is an estimate. Distinct policies can select identical candidates on a
given development corpus.

The winning policy is chosen on aggregate development bytes, then maximum
per-case byte increase, estimated encode time and iteration number. It is
frozen before opening the holdout measurements. We require the final
validation to reproduce complete stream bytes and quality metrics through
the public API. A measured lower bound from trying every fixed candidate
on each field quantifies the possible gains of improving the shortlist.
The default Falcon configuration is retained pending evidence of a
generalizable improvement in both rate and performance.

## Run

The input manifest is a TSV with columns `split`, `dataset`, `field`, `dtype`,
`d0`, `d1`, `d2` and `path`. Dtypes are `f32` and `f64`. Input fields use
little-endian values, C-order dimensions and disjoint development and holdout
fields. Paths can be absolute or relative to the manifest.

```sh
cmake -S evaluations/axis_order -B build/axis -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH='/opt/homebrew/opt/libomp;/opt/homebrew/opt/zstd'
cmake --build build/axis --target axis_order -j4
python3 evaluations/axis_order/search.py collect build/axis/axis_order \
  /path/to/manifest.tsv dev evaluations/axis_order/dev.csv --repeats 3
python3 evaluations/axis_order/search.py search evaluations/axis_order/dev.csv
```

## Frozen policy and direct measurements

Iteration 001 selected one additional candidate using the mean absolute normalized residual.
It accepted that candidate whenever its sample compression ratio exceeded the best stock ratio.
The 100 policies produced 22 different vectors of choices on the 15 development cases.

C++ callers can enable the frozen policy by setting `config.explore3DAxisOrder = true` on
the automatic serial 3D compression path. The selected order and interpolation type are
handled by the existing stream format. To reproduce the fresh public-API comparison, run:

```sh
python3 evaluations/axis_order/search.py paired build/axis/axis_order \
  /path/to/manifest.tsv build/axis/paired.csv --repeats 9
```

Each case had a warm-up and nine paired repetitions with alternating order. The table sums
case medians. Encoding includes the residual calculation and the additional sample trial.
All 30 field/tolerance cases reproduced replayed byte counts, maximum error and RMSE in both
modes, and respected the pointwise error bound. Raw repetitions are in `paired.csv`.

| Split | Stock bytes | Policy bytes | Stock encode ms | Policy encode ms | Stock decode ms | Policy decode ms |
|---|---:|---:|---:|---:|---:|---:|
| Development | 1,122,433 | 1,117,138 | 32.94 | 37.74 | 22.79 | 23.56 |
| Holdout | 954,030 | 951,832 | 32.61 | 35.46 | 22.76 | 23.40 |

The policy switched the order on five development cases and three holdout cases. One
development stream grew 8.38%. The held-out streams together shrank 0.23% while encoding
time rose 8.75% and decoding time rose 2.80% in this run. The tested configuration is opt-in.
