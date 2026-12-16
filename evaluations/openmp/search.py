#!/usr/bin/env python3
"""Run paired OpenMP trials and commit one record per measured candidate."""
import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
ITERATIONS = Path(__file__).resolve().parent / "iterations"
ENCODE = (
    "baseline", "serial_copy", "shared_team", "balanced_copy",
    "shared_balanced_copy", "shared_serial_copy",
)
DECODE = ("baseline", "shared_team", "last_first", "half_workers", "serial")
THREADS = (2, 4, 6, 8)
TOLERANCES = (1e-2, 1e-3, 1e-4)


def matrix():
    plans = [
        (threads, encode, decode)
        for threads, encode, decode in itertools.product(THREADS, range(5), range(5))
        if (encode, decode) != (0, 0)
    ]
    plans.extend((threads, 5, 0) for threads in THREADS)
    random.Random(7392).shuffle(plans)
    return plans


def load_fields(manifest, split):
    with manifest.open(newline="") as source:
        fields = [row for row in csv.DictReader(source, delimiter="\t") if row["split"] == split]
    if not fields:
        raise ValueError(f"no {split} fields in {manifest}")
    columns = ("dataset", "field", "dtype", "d0", "d1", "d2", "path")
    if any(not field.get(column) for field in fields for column in columns):
        raise ValueError("incomplete manifest rows")
    return fields


def trial(binary, fields, tolerances, plan, repeats, mode, reverse):
    threads, encode, decode = plan
    env = os.environ.copy()
    env.update(OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0")
    record = {
        "parameters": {
            "threads": threads,
            "encode": ENCODE[encode],
            "decode": DECODE[decode],
            "repeats": repeats,
            "algorithm": mode,
            "initial_order": "candidate-first" if reverse else "baseline-first",
        },
        "cases": [],
    }
    for index, (field, tolerance) in enumerate(itertools.product(fields, tolerances)):
        row = {
            "dataset": field["dataset"],
            "field": field["field"],
            "dtype": field["dtype"],
            "shape": [int(field[f"d{d}"]) for d in range(3)],
            "relative_error": tolerance,
        }
        record["cases"].append(row)
        order = "reverse" if bool(index % 2) != reverse else "forward"
        cmd = [
            str(binary.resolve()), field["dtype"], field["path"], *map(str, row["shape"]),
            str(tolerance), str(threads), str(encode), str(decode), str(repeats), mode, order,
        ]
        try:
            run = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=60)
        except subprocess.TimeoutExpired:
            row.update(valid=False, error="benchmark exceeded 60 seconds")
            continue
        if run.returncode:
            row.update(valid=False, error=run.stderr.strip()[-500:] or f"exit {run.returncode}")
            continue
        result = list(csv.reader(run.stdout.splitlines()))
        verification = [line for line in result if line and line[0] == "VERIFY"]
        times = {
            variant: [[float(line[3]), float(line[4])] for line in result
                      if line and line[0] == "TIME" and line[2] == variant]
            for variant in ("baseline", "candidate")
        }
        if len(verification) != 1 or any(len(values) != repeats for values in times.values()):
            row.update(valid=False, error="benchmark output omitted expected measurements")
            continue
        _, input_size, stream_size, bound, error, rmse, actual_threads = verification[0]
        row.update(
            valid=True, input_bytes=int(input_size), stream_bytes=int(stream_size),
            absolute_error_bound=float(bound), max_absolute_error=float(error), rmse=float(rmse),
            stream_threads=int(actual_threads), seconds=times,
        )
    record["valid"] = all(row["valid"] for row in record["cases"])
    if record["valid"]:
        record["summary"] = summary(record["cases"])
    return record


def summary(cases):
    ratios = {key: [] for key in ("encode", "decode", "round_trip")}
    for case in cases:
        for phase, index in (("encode", 0), ("decode", 1), ("round_trip", None)):
            def duration(values):
                return sum(values) if index is None else values[index]

            ratios[phase].append(statistics.median(
                duration(candidate) / duration(baseline)
                for baseline, candidate in zip(case["seconds"]["baseline"], case["seconds"]["candidate"])
            ))
    return {
        f"{phase}_time_ratio": math.exp(statistics.mean(math.log(value) for value in values))
        for phase, values in ratios.items()
    }


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def commit(path, message):
    relative = path.relative_to(ROOT)
    subprocess.run(["git", "add", "--", str(relative)], cwd=ROOT, check=True)
    subprocess.run(["git", "commit", "--quiet", "-m", message, "--", str(relative)],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--mode", choices=("fixed", "tuned"), default="fixed")
    parser.add_argument("--tolerances", nargs="+", type=float, default=TOLERANCES)
    parser.add_argument("--candidate", type=int, nargs=3, metavar=("THREADS", "ENCODE", "DECODE"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(value <= 0 for value in args.tolerances):
        parser.error("expected positive repeats and tolerances")
    if args.candidate:
        threads, encode, decode = args.candidate
        if threads < 1 or not 0 <= encode < len(ENCODE) or not 0 <= decode < len(DECODE):
            parser.error("invalid candidate")
        fields = load_fields(args.manifest, args.split)
        record = trial(args.binary, fields, args.tolerances, args.candidate, args.repeats, args.mode, False)
        if args.output:
            write_json(args.output, record)
        else:
            print(json.dumps(record, ensure_ascii=False, indent=2))
        return 0 if record["valid"] else 1
    if args.split != "dev" or args.output or args.mode != "fixed":
        parser.error("the committed grid uses the fixed interpolation path and the development split")
    fields = load_fields(args.manifest, "dev")
    for number, plan in enumerate(matrix(), 1):
        path = ITERATIONS / f"{number:03}.json"
        if path.exists():
            relative = path.relative_to(ROOT)
            subprocess.run(["git", "cat-file", "-e", f"HEAD:{relative}"], cwd=ROOT, check=True)
            continue
        record = trial(args.binary, fields, args.tolerances, plan, args.repeats, args.mode, bool(number % 2))
        record["iteration"] = number
        write_json(path, record)
        threads, encode, decode = plan
        commit(path, f"OpenMP iteration {number:03}: {threads} threads, {ENCODE[encode]} / {DECODE[decode]}")
        ratio = record.get("summary", {}).get("round_trip_time_ratio")
        print(f"{number:03}, {threads} threads, {ENCODE[encode]} / {DECODE[decode]}, round-trip ratio {ratio}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
