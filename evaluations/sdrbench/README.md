# SDRBench benchmark inputs

Each row in `inputs.json` pins a public SDRBench field to a mirror revision and
records its published SHA-256, C-order dimensions, data type and crop coordinates.
The small and large sample hashes identify the actual inputs to the search and
validation. The Basilisk arrays use time as their first dimension.

The development set contains Miranda velocityx, Hurricane Isabel U, NYX
velocity_x, SCALE-LETKF RH and Basilisk u. The held-out fields are Miranda
density, Hurricane Isabel P, NYX baryon_density, SCALE-LETKF V and Basilisk v.
The larger held-out files contain contiguous planes from those same five held-out
fields. A small and large crop from the same field are related validation
inputs. The raw files can be obtained under the providers' terms on the
[SDRBench dataset page](https://sdrbench.github.io/datasets.html).

## Prepare the data

Use Python 3.8 or later and curl. From the Falcons repository root, run:

```sh
python3 evaluations/sdrbench/prepare_data.py evaluations/sdrbench/inputs.json /path/to/benchmark-data
```

`manifest.tsv` lists the development and held-out subvolumes. `large.tsv` lists
the larger held-out slabs. Both give the data type, dimensions and absolute path
expected by the evaluation programs. Choose a writable output directory
outside the repository to keep binary data out of Git.

If you already have complete SDRBench fields, pass `--full-cache /path/to/cache`
with files named by their source basenames. The preparation script validates
complete cached files against the SDRBench hashes. For range downloads, it checks
the byte ranges and verifies the generated subvolume and slab hashes against
the lock file.
