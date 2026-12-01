"""Run the executables in alternating order and save full-stream and error metrics."""
import argparse
import csv
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path, help="SPERR test_data directory")
parser.add_argument("split", choices=["dev", "holdout", "edge"])
parser.add_argument("output", type=Path)
parser.add_argument("variants", nargs="+", help="name=executable")
parser.add_argument("--repeat", type=int, default=1)
args = parser.parse_args()
cases = {
    "dev": [("wmag128.float", "f32", (128, 128, 128)),
            ("vorticity.128_128_41", "f32", (41, 128, 128))],
    "holdout": [("density_128x128x256.d64", "f64", (256, 128, 128))],
    "edge": [("wmag17.float", "f32", (17, 17, 17)),
             ("const32x20x16.float", "f32", (16, 20, 32))]
}
with args.output.open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["variant", "field", "alpha", "repeat", "bytes", "bound", "max_error",
                     "rmse", "encode_s", "decode_s"])
    for name, dtype, shape in cases[args.split]:
        for alpha in [0.01, 0.001, 0.0001]:
            for rep in range(args.repeat):
                for entry in (args.variants if rep % 2 == 0 else reversed(args.variants)):
                    variant, exe = entry.split("=", 1)
                    proc = subprocess.run([exe, dtype, args.data / name, *map(str, shape), str(alpha)],
                                          env=dict(os.environ, OMP_NUM_THREADS="1", FALCONS_SEARCH=variant),
                                          capture_output=True, text=True)
                    metrics = next((line.split(",")[1:] for line in proc.stdout.splitlines()
                                    if line.startswith("RESULT,")), None)
                    if metrics:
                        writer.writerow([variant, name, alpha, rep + 1, *metrics])
                        output.flush()
                    if proc.returncode or not metrics:
                        raise RuntimeError(f"{entry} {name} {alpha}: {proc.stderr} {proc.stdout}")
