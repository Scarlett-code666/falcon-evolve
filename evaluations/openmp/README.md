# OpenMP strong-scaling experiment

The experiment measures the cost of scheduling the lossless stages around the
existing OpenMP interpolation. It uses the public Falcons API on three-dimensional
float32 and float64 fields and compares each candidate with the existing schedule
at the same thread count. The evaluator requires a byte-identical stream and a
bit-identical reconstruction, then verifies the requested pointwise error bound.

## Candidates

The development search uses 2, 4, 6, and 8 compression threads. At each thread
count it combines five compression schedules with five decompression schedules,
replacing the unchanged control with an additional shared-team schedule. This
produces 100 trials, each with a dedicated Git commit and JSON record.

| ID | Compression schedule | Decompression schedule |
| --- | --- | --- |
| 0 | Existing separate teams for encoding and copying blocks | Existing separate teams for Zstd and entropy decoding |
| 1 | Serial copy after parallel encoding | Same team for Zstd, shared metadata and entropy decoding |
| 2 | Same team for encoding, offsets and block copy | Inflate the last block first, then pair Zstd and entropy work within each block |
| 3 | Separate teams with copy work assigned by byte count | Half the stored thread count for both lossless stages |
| 4 | Same team for encoding, offsets and byte-balanced copy | Serial lossless decoding |
| 5 | Same team for encoding and a serial copy | |

Experimental plans are available only when built with the evaluator flag
`FALCONS_OMP_EVALUATION`. Standard library builds use the existing schedule.
All experimental thread limits are for the lossless stages. Interpolation uses
the stream's thread count and the experiment does not change the stream format.

## Reproduce

```sh
cmake -S evaluations/openmp -B build/omp-eval -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(brew --prefix libomp);$(brew --prefix zstd)"
cmake --build build/omp-eval -j2
OMP_WAIT_POLICY=PASSIVE build/omp-eval/test_openmp_api
```

The runner reads a TSV manifest with the columns `split`, `dataset`, `field`,
`dtype`, `d0`, `d1`, `d2`, and `path`. Arrays are contiguous,
little-endian and use C-order dimensions. The search uses `dev` fields with
relative tolerances of 1%, 0.1% and 0.01% of each input's value range. The original
schedule and candidate are warmed once and timed in alternating order in the
same process, with two pairs per trial by default. The runner starts a separate
process for each field and tolerance to bound memory use with the base
commit's OpenMP allocation behavior. It uses `OMP_WAIT_POLICY=PASSIVE` and
`KMP_BLOCKTIME=0`. Loading input, restoring the input buffer, allocating caller
buffers and checking results are outside the measured interval. The JSON stores
the raw paired timings and geometric means of each case's median paired time
ratio. Ratios below 1 correspond to lower elapsed time.

To generate all 100 commits, run the following from a fresh branch rooted in
the experiment setup commit.

```sh
python3 evaluations/openmp/search.py build/omp-eval/evaluate_openmp /path/to/manifest.tsv
```

To rerun a single plan, specify `--candidate THREADS ENCODE DECODE`. Use
`--split holdout --mode tuned --repeats 5` to time the normal auto-tuned
interpolation API on disjoint fields. An output JSON path is optional for
single-plan runs. Existing iteration records are skipped only if committed.

## Results

All 100 schedules passed the stream, reconstruction and pointwise error checks on
all 15 development cases. Ranking by the lowest geometric mean of paired
round-trip time ratios selected iteration 090. It uses four threads, a shared
encoding team, a serial output copy and the default decoder (plan 4 5 0).
Development used fixed interpolation and two timed pairs per case.

The selected plan was then tested using automatic interpolation tuning at the
same four-thread count against the default schedule. Each holdout size used
five fields, three tolerances and seven paired measurements per case on Apple
Silicon. The larger slabs contain 23–33 MiB from the same five held-out fields.

| Corpus | Encode time ratio | Decode time ratio | Round-trip time ratio | Cases with shorter round-trip time |
| --- | ---: | ---: | ---: | ---: |
| Development | 0.9639 | 0.9579 | 0.9581 | |
| Held-out subvolumes | 0.9675 | 1.0036 | 0.9939 | 7/15 |
| Larger held-out slabs | 0.9980 | 0.9956 | 1.0095 | 5/15 |

All 30 validation cases produced the same compressed bytes and reconstruction
as the paired baseline and met the requested error bound. Round-trip times
include both API calls. The round-trip column is aggregated from paired totals
independently of the two phase columns. The development time reduction shrank
to 0.61% on the small holdout and reversed to a 0.95% time increase on larger
slabs. The candidate is available through the evaluator flag.

Reproduce both holdout runs using the [shared input recipe](../sdrbench/README.md)
and replace DATA with the directory containing the generated manifests.

```sh
for corpus in manifest large; do
  python3 evaluations/openmp/search.py build/omp-eval/evaluate_openmp "DATA/$corpus.tsv" \
    --split holdout --mode tuned --repeats 7 --candidate 4 5 0 \
    --output "build/omp-eval/$corpus.json"
done
```
