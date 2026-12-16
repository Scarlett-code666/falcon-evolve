#!/usr/bin/env python3
"""Measure 3D interpolation configurations and commit one replay per policy."""

import argparse
import csv
import itertools
import json
import math
import pathlib
import statistics
import subprocess

BOUNDS = (0.01, 0.001, 0.0001)
STOCK_CANDIDATES = (0, 5, 6, 11)
EXTRAS = tuple(i for i in range(12) if i not in STOCK_CANDIDATES)
FEATURES = ("mean", "square", "log", "outlier", "clipped")
DIRECTORY = pathlib.Path(__file__).resolve().parent
ROOT = DIRECTORY.parent.parent
MEASUREMENT_HEADER = (
    "dataset", "field", "dtype", "shape", "relative_bound", "stock_id",
    "sample_blocks", "alpha", "beta", "features_ms", "candidate", "sample_ratio",
    "sample_ms", *FEATURES, "bytes", "absolute_bound", "max_error", "rmse",
    "encode_ms", "decode_ms", "repetitions",
)
NUMBERS = {
    "stock_id": int, "sample_blocks": int, "candidate": int, "bytes": int, "repetitions": int,
    **{key: float for key in ("relative_bound", "alpha", "beta", "features_ms",
                              "sample_ratio", "sample_ms", *FEATURES, "absolute_bound",
                              "max_error", "rmse", "encode_ms", "decode_ms")},
}


def fields(manifest, split):
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError(f"empty {split} split in {manifest}")
    for row in selected:
        row["path"] = str(manifest.parent / row["path"])
    return selected


def invoke(executable, row, bound, repeats, candidate=None):
    shape = [row[f"d{axis}"] for axis in range(3)]
    args = [str(executable.resolve()), row["dtype"], row["path"],
            *shape, str(bound), str(repeats)]
    if candidate is not None:
        args.append(str(candidate))
    completed = subprocess.run(args, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(f"{row['dataset']}/{row['field']} {bound}: {completed.stderr.strip()}")
    cases = {}
    for values in csv.reader(completed.stdout.splitlines()):
        if values[0] == "STOCK":
            stock_id, blocks, alpha, beta, features_ms = values[1:]
            info = (int(stock_id), int(blocks), float(alpha), float(beta), float(features_ms))
        elif values[0] == "CASE":
            identifier, repetition = map(int, values[1:3])
            numeric = [float(value) for value in values[3:]]
            numeric[7] = int(values[10])
            cases.setdefault(identifier, {})[repetition] = numeric
    expected = {-1, *range(12)} if candidate is None else {-1, candidate}
    if cases.keys() != expected:
        raise ValueError(f"unexpected candidates {cases.keys()}, expected {expected}")
    records = {}
    for identifier, readings in cases.items():
        if readings.keys() != set(range(repeats)):
            raise ValueError(f"missing repetition for candidate {identifier}")
        rows = list(readings.values())
        first = rows[0]
        if any(not all(math.isfinite(v) for v in row) or row[:11] != first[:11] for row in rows):
            raise ValueError(f"nonfinite or nondeterministic code stream metrics for candidate {identifier}")
        values = [*first[:11], *(statistics.median(column) for column in zip(*[r[11:] for r in rows]))]
        record = (*info, identifier, *values, repeats)
        keys = MEASUREMENT_HEADER[5:]
        if len(keys) != len(record):
            raise ValueError("unexpected probe response length")
        records[identifier] = dict(zip(keys, record))
    return records


def collect(args):
    rows = fields(args.manifest, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MEASUREMENT_HEADER, lineterminator="\n")
        writer.writeheader()
        for row, bound in itertools.product(rows, BOUNDS):
            records = invoke(args.executable, row, bound, args.repeats)
            stock = records[-1]
            if stock["stock_id"] >= 0:
                fixed = records[stock["stock_id"]]
                for key in ("bytes", "max_error", "rmse"):
                    if stock[key] != fixed[key]:
                        raise ValueError(f"sample replay disagrees with stock {key} for "
                                         f"{row['dataset']}/{row['field']} at {bound}")
            shape = "x".join(row[f"d{axis}"] for axis in range(3))
            for record in records.values():
                writer.writerow({
                    **{key: row[key] for key in ("dataset", "field", "dtype")},
                    "shape": shape, "relative_bound": bound, **record,
                })
            stream.flush()
            print(f"{args.split} {row['dataset']}/{row['field']} {shape} {bound:g}", flush=True)
    temporary.replace(args.output)


def load_measurements(path):
    problems = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            converted = {key: NUMBERS.get(key, str)(value) for key, value in row.items()}
            problem = tuple(converted[key] for key in ("dataset", "field", "shape", "relative_bound"))
            candidates = problems.setdefault(problem, {})
            candidate = converted["candidate"]
            if candidate in candidates:
                raise ValueError(f"duplicate candidate {candidate} for {problem}")
            if converted["max_error"] > converted["absolute_bound"]:
                raise ValueError(f"pointwise bound exceeded for {problem}")
            candidates[candidate] = converted
    if not problems or any(cases.keys() != {-1, *range(12)} for cases in problems.values()):
        raise ValueError(f"incomplete candidate measurements in {path}")
    return problems


def decision(cases, policy):
    stock_id = cases[-1]["stock_id"]
    if stock_id < 0:
        return -1, []
    ranked = sorted(EXTRAS, key=lambda index: (cases[index][policy["feature"]], index))
    shortlist = ranked[:policy["shortlist"]]
    best = max(shortlist, key=lambda index: cases[index]["sample_ratio"])
    saving = 1 - cases[stock_id]["sample_ratio"] / cases[best]["sample_ratio"]
    return (best if saving > policy["min_sample_saving"] else -1), shortlist


def replay(problems, policy):
    results = []
    for (dataset, field, shape, relative_bound), cases in sorted(problems.items()):
        chosen, shortlist = decision(cases, policy)
        base = cases[-1]
        candidate = cases[chosen]
        trial_ms = sum(cases[index]["sample_ms"] for index in shortlist)
        features_ms = base["features_ms"] if shortlist else 0
        fixed_stock = cases[base["stock_id"]]
        overhead = max(0.0, base["encode_ms"] - fixed_stock["encode_ms"])
        estimated_encode = candidate["encode_ms"] + trial_ms + features_ms
        if chosen >= 0:
            estimated_encode += overhead
        results.append({
            "dataset": dataset, "field": field, "shape": shape, "relative_bound": relative_bound,
            "candidate": chosen, "shortlist": shortlist, "baseline_bytes": base["bytes"],
            "bytes": candidate["bytes"], "absolute_bound": candidate["absolute_bound"],
            "max_error": candidate["max_error"], "baseline_rmse": base["rmse"], "rmse": candidate["rmse"],
            "baseline_encode_ms": base["encode_ms"], "encode_ms_estimate": estimated_encode,
            "baseline_decode_ms": base["decode_ms"], "decode_ms": candidate["decode_ms"],
        })
    return results


def totals(results):
    return {
        "cases": len(results),
        "selected_extra": sum(result["candidate"] >= 0 for result in results),
        "baseline_bytes": sum(result["baseline_bytes"] for result in results),
        "bytes": sum(result["bytes"] for result in results),
        "baseline_encode_ms": sum(result["baseline_encode_ms"] for result in results),
        "encode_ms_estimate": sum(result["encode_ms_estimate"] for result in results),
        "baseline_decode_ms": sum(result["baseline_decode_ms"] for result in results),
        "decode_ms": sum(result["decode_ms"] for result in results),
        "worst_case_extra_bytes": max(result["bytes"] / result["baseline_bytes"] - 1 for result in results),
    }


def search(args):
    measured = load_measurements(args.measurements)
    output = DIRECTORY / "iterations"
    output.mkdir(exist_ok=True)
    for i, (feature, shortlist, gate) in enumerate(
        itertools.product(FEATURES, range(1, 6), (0.0, 0.005, 0.02, 0.05)), 1
    ):
        policy = {"feature": feature, "shortlist": shortlist, "min_sample_saving": gate}
        results = replay(measured, policy)
        summary = {"iteration": i, "policy": policy, "metrics": totals(results), "results": results}
        path = output / f"{i:03}.json"
        serialized = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        relative = str(path.relative_to(ROOT))
        if path.exists():
            tracked = subprocess.run(["git", "show", f"HEAD:{relative}"], cwd=ROOT,
                                     capture_output=True, text=True)
            if tracked.returncode == 0:
                if tracked.stdout != serialized:
                    raise ValueError(f"committed iteration {i} differs from current measurements")
                continue
        path.write_text(serialized)
        subprocess.run(["git", "add", "--", relative], cwd=ROOT, check=True)
        message = f"Axis order iteration {i:03}: {feature}, top {shortlist}, gate {gate:.1%}"
        subprocess.run(["git", "commit", "-q", "--only", "-m", message, "--", relative],
                       cwd=ROOT, check=True)
        print(f"{i:03}: {summary['metrics']['bytes']:,} bytes, "
              f"{summary['metrics']['selected_extra']} extra selections", flush=True)


def select(args):
    iterations = sorted((DIRECTORY / "iterations").glob("*.json"))
    if len(iterations) != 100:
        raise ValueError(f"expected 100 selections, found {len(iterations)}")
    records = [json.loads(path.read_text()) for path in iterations]
    winner = min(records, key=lambda row: (
        row["metrics"]["bytes"], row["metrics"]["worst_case_extra_bytes"],
        row["metrics"]["encode_ms_estimate"], row["iteration"],
    ))
    picked = {key: winner[key] for key in ("iteration", "policy", "metrics")}
    picked["distinct_decisions"] = len({
        tuple(result["candidate"] for result in record["results"]) for record in records
    })
    args.output.write_text(json.dumps(picked, indent=2, sort_keys=True) + "\n")
    print(f"Frozen iteration {picked['iteration']:03}: {picked['policy']}", flush=True)


def validate(args):
    winner = json.loads(args.winner.read_text())
    measured = load_measurements(args.measurements)
    decoded = replay(measured, winner["policy"])
    holdout = {
        (row["dataset"], row["field"], "x".join(row[f"d{i}"] for i in range(3))): row
        for row in fields(args.manifest, "holdout")
    }
    oracle = {
        "stock_orders_bytes": sum(min(cases[index]["bytes"] for index in STOCK_CANDIDATES)
                                  for cases in measured.values()),
        "all_orders_bytes": sum(min(cases[index]["bytes"] for index in range(12))
                                for cases in measured.values()),
    }
    for result in decoded:
        key = tuple(result[name] for name in ("dataset", "field", "shape"))
        bound = result["relative_bound"]
        chosen = result["candidate"]
        new_run = invoke(args.executable, holdout[key], bound, args.repeats, chosen)
        for index, previous in ((-1, "baseline_bytes"), (chosen, "bytes")):
            if new_run[index]["bytes"] != result[previous]:
                raise ValueError(f"fresh encoding disagrees with measured stream bytes on {key} at {bound}")
            original = measured[(*key, bound)][index]
            if any(new_run[index][name] != original[name] for name in ("max_error", "rmse")):
                raise ValueError(f"fresh decoding disagrees with measured error on {key} at {bound}")
        result["verify_stock_encode_ms"] = new_run[-1]["encode_ms"]
        result["verify_codec_only_encode_ms"] = new_run[chosen]["encode_ms"]
        result["verify_stock_decode_ms"] = new_run[-1]["decode_ms"]
        result["verify_decode_ms"] = new_run[chosen]["decode_ms"]
        print(f"verified {key[0]}/{key[1]} {bound:g}: {chosen}", flush=True)
    validation = {
        "iteration": winner["iteration"], "policy": winner["policy"], "metrics": totals(decoded),
        "oracle": oracle, "verification_repetitions": args.repeats, "results": decoded,
    }
    args.output.write_text(json.dumps(validation, indent=2, sort_keys=True, allow_nan=False) + "\n")

def paired(args):
    """Check stock and opt-in public API calls against the frozen selection."""
    policy = json.loads((DIRECTORY / "winner.json").read_text())["policy"]
    columns = ("split", "dataset", "field", "bound", "pass", "policy", "bytes",
               "max_error", "rmse", "encode_ms", "decode_ms")
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns)
        for split in ("dev", "holdout"):
            measured = load_measurements(DIRECTORY / f"{split}.csv")
            for row, bound in itertools.product(fields(args.manifest, split), BOUNDS):
                shape = [row[f"d{i}"] for i in range(3)]
                cases = measured[(row["dataset"], row["field"], "x".join(shape), bound)]
                chosen, _ = decision(cases, policy)
                command = [str(args.executable.resolve()), row["dtype"], row["path"],
                           *shape, str(bound), str(args.repeats), "paired"]
                result = subprocess.run(command, text=True, capture_output=True, check=True)
                seen = set()
                for line in csv.reader(result.stdout.splitlines()):
                    if line[:1] != ["PAIR"]:
                        continue
                    _, rep, option, size, err, rmse, encode, decode = line
                    seen.add((int(rep), int(option)))
                    ref = cases[chosen if int(option) else -1]
                    if (int(size), float(err), float(rmse)) != (
                            ref["bytes"], ref["max_error"], ref["rmse"]):
                        raise ValueError(f"direct result disagrees with replay for {row['field']} at {bound}")
                    writer.writerow((split, row["dataset"], row["field"], bound, rep,
                                     option, size, err, rmse, encode, decode))
                if seen != set(itertools.product(range(args.repeats), range(2))):
                    raise ValueError("missing paired measurement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("collect")
    measure.add_argument("executable", type=pathlib.Path)
    measure.add_argument("manifest", type=pathlib.Path)
    measure.add_argument("split", choices=["dev", "holdout"])
    measure.add_argument("output", type=pathlib.Path)
    measure.add_argument("--repeats", type=int, default=3)
    measure.set_defaults(run=collect)
    tune = commands.add_parser("search")
    tune.add_argument("measurements", type=pathlib.Path)
    tune.set_defaults(run=search)
    choose = commands.add_parser("select")
    choose.add_argument("output", type=pathlib.Path)
    choose.set_defaults(run=select)
    verify = commands.add_parser("validate")
    verify.add_argument("executable", type=pathlib.Path)
    verify.add_argument("manifest", type=pathlib.Path)
    verify.add_argument("winner", type=pathlib.Path)
    verify.add_argument("measurements", type=pathlib.Path)
    verify.add_argument("output", type=pathlib.Path)
    verify.add_argument("--repeats", type=int, default=3)
    verify.set_defaults(run=validate)
    pair = commands.add_parser("paired")
    pair.add_argument("executable", type=pathlib.Path)
    pair.add_argument("manifest", type=pathlib.Path)
    pair.add_argument("output", type=pathlib.Path)
    pair.add_argument("--repeats", type=int, default=9)
    pair.set_defaults(run=paired)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
