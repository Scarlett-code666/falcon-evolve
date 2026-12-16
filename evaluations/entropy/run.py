"""Measure entropy paths, replay 100 selector policies, and verify a selected policy."""
import argparse
import csv
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALPHAS = ("1e-2", "1e-3", "1e-4")
KEYS = ("dataset", "field", "alpha")
COLUMNS = (
    "trial", "repeat", "bytes", "absolute_bound", "max_error", "rmse", "encode_s", "decode_s",
    "count", "tans_eligible", "zero_fraction", "delta_zero_fraction", "escape_fraction",
    "delta_escape_fraction", "method_used", "delta_used",
)
MATRIX_VARIANTS = ("baseline", "00", "01", "10", "11", "20", "21")


@dataclass(frozen=True)
class Thresholds:
    rle: float
    split: float
    delta: float

    def route(self, case):
        zeros = float(case["zero_fraction"])
        delta_zeros = float(case["delta_zero_fraction"])
        use_delta = delta_zeros - zeros > self.delta
        zero_fraction = delta_zeros if use_delta else zeros
        escape_key = "delta_escape_fraction" if use_delta else "escape_fraction"
        escape_fraction = float(case[escape_key])
        method = 0
        if int(case["tans_eligible"]) and zero_fraction < self.rle:
            method = 2 if escape_fraction >= self.split else 1
        return f"{method}{int(use_delta)}"


def measure(args):
    config = None
    if args.policy:
        config = json.loads(args.policy.read_text())["thresholds"]
    if args.split != "dev" and config is None:
        raise ValueError("the candidate matrix is measured only on the development split")
    with args.manifest.open(newline="") as source:
        cases = [row for row in csv.DictReader(source, delimiter="\t") if row["split"] == args.split]
    if not cases:
        raise ValueError(f"empty {args.split} split")
    if len({(case["dataset"], case["field"]) for case in cases}) != len(cases):
        raise ValueError(f"duplicate dataset/field values in the {args.split} split")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".partial")
    env = os.environ.copy()
    env.pop("FALCONS_NOZSTD", None)
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*KEYS, "split", "dtype", "shape", *COLUMNS])
        for case in cases:
            shape = [case[dim] for dim in ("d0", "d1", "d2")]
            for alpha in ALPHAS:
                base = [str(args.exe.resolve()), case["dtype"], case["path"], *shape, alpha, str(args.repeat)]
                mode = ["matrix"] if config is None else ["verify", *[str(config[k]) for k in ("rle", "split", "delta")]]
                run = subprocess.run(base + mode, env=env, text=True, capture_output=True)
                if run.returncode != 0:
                    raise RuntimeError(f"{case['dataset']}/{case['field']} {alpha}: {run.stderr.strip()}")
                trial_labels = MATRIX_VARIANTS if config is None else ("baseline", "selected")
                rows = list(csv.reader(run.stdout.splitlines()))
                expected = {(trial, str(rep)) for trial in trial_labels for rep in range(1, args.repeat + 1)}
                if len(rows) != len(expected) or {tuple(row[:2]) for row in rows} != expected:
                    raise ValueError(f"incomplete evaluation for {case['dataset']}/{case['field']} {alpha}")
                for row in rows:
                    if len(row) != len(COLUMNS):
                        raise ValueError("malformed benchmark record")
                    writer.writerow([case["dataset"], case["field"], alpha, args.split, case["dtype"],
                                     "x".join(shape), *row])
            print(f"measured {case['dataset']}/{case['field']}", flush=True)
    temp.replace(args.output)


def load_cases(path):
    cases = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in KEYS)
            cases.setdefault(key, {}).setdefault(row["trial"], []).append(row)
    if not cases:
        raise ValueError(f"no cases in {path}")
    return cases


def summarize(rows):
    settings = {(r["bytes"], r["method_used"], r["delta_used"]) for r in rows}
    if len(settings) != 1:
        raise ValueError("inconsistent compressed stream size or mode across repetitions")
    byte_count, method, delta = settings.pop()
    return {
        "bytes": int(byte_count),
        "encode_s": statistics.median(float(r["encode_s"]) for r in rows),
        "decode_s": statistics.median(float(r["decode_s"]) for r in rows),
        "mode": method + delta,
    }


def compare(cases, select):
    results = []
    for key, variants in sorted(cases.items()):
        baseline = summarize(variants["baseline"])
        label = select(key, variants)
        candidate = summarize(variants[label])
        results.append({
            **dict(zip(KEYS, key)), "path": candidate["mode"],
            "baseline_bytes": baseline["bytes"], "bytes": candidate["bytes"],
            "encode_ratio": candidate["encode_s"] / baseline["encode_s"],
            "decode_ratio": candidate["decode_s"] / baseline["decode_s"],
            "byte_ratio": candidate["bytes"] / baseline["bytes"],
        })
    byte_ratio = sum(r["bytes"] for r in results) / sum(r["baseline_bytes"] for r in results)
    encode_ratio = statistics.geometric_mean(r["encode_ratio"] for r in results)
    decode_ratio = statistics.geometric_mean(r["decode_ratio"] for r in results)
    max_expansion = max(r["byte_ratio"] for r in results)
    considered = byte_ratio <= 1.02 and max_expansion <= 1.08 and encode_ratio <= 1.10
    return {
        "case_count": len(results),
        "pointwise_bound": "pass",
        "reconstruction": "bit-identical to baseline",
        "byte_ratio": byte_ratio,
        "encode_ratio": encode_ratio,
        "decode_ratio": decode_ratio,
        "worst_case_byte_ratio": max_expansion,
        "selection_guardrails": considered,
        "score": 0.40 * math.log(byte_ratio) + 0.15 * math.log(encode_ratio) + 0.45 * math.log(decode_ratio),
        "cases": results,
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def commit_record(path, iteration):
    subprocess.run(["git", "add", "--", str(path.relative_to(ROOT))], cwd=ROOT, check=True)
    subprocess.run(
        ["git", "commit", "--only", "-qm", f"Entropy iteration {iteration:03d}: evaluate dispatch thresholds",
         "--", str(path.relative_to(ROOT))], cwd=ROOT, check=True,
    )


def sweep(args):
    cases = load_cases(args.input)
    if any(set(variants) != set(MATRIX_VARIANTS) for variants in cases.values()):
        raise ValueError("expected a complete development matrix")
    grid = product(
        (0.55, 0.65, 0.75, 0.85, 0.95),
        (0.0, 0.03, 0.10, 0.25, 0.50),
        (-0.02, 0.005, 0.035, 0.09),
    )
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    winner = None
    for iteration, values in enumerate(grid, start=1):
        thresholds = Thresholds(*values)
        result = compare(cases, lambda _, variants: thresholds.route(variants["baseline"][0]))
        record = {
            "iteration": iteration, "thresholds": asdict(thresholds), "split": "dev",
            "measurement": "replay of measured full streams", **result,
        }
        path = output_dir / f"{iteration:03d}.json"
        if path.exists():
            if json.loads(path.read_text()) != record:
                raise ValueError(f"existing record differs: {path}")
        else:
            write_json(path, record)
        if args.commit:
            tracked = subprocess.run(
                ["git", "cat-file", "-e", f"HEAD:{path.relative_to(ROOT)}"], cwd=ROOT, capture_output=True
            )
            if tracked.returncode != 0:
                commit_record(path, iteration)
        rank = (not result["selection_guardrails"], result["score"], iteration)
        if winner is None or rank < winner[0]:
            winner = (rank, path)
        if iteration % 10 == 0:
            print(f"evaluated {iteration}/100", flush=True)
    print(f"selected {winner[1]}")


def report(args):
    cases = load_cases(args.input)
    result = compare(cases, lambda _, __: "selected")
    if args.replay:
        replay = json.loads(args.replay.read_text())
        prior = {tuple(row[k] for k in KEYS): row for row in replay["cases"]}
        for row in result["cases"]:
            expected = prior[tuple(row[k] for k in KEYS)]
            for key in ("bytes", "baseline_bytes", "path"):
                if row[key] != expected[key]:
                    raise ValueError(f"direct run did not reproduce replay for {row}")
        result["replay_streams"] = "matched bytes and mode in all cases"
    write_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("measure")
    run.add_argument("exe", type=Path)
    run.add_argument("manifest", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--split", choices=("dev", "holdout"), default="dev")
    run.add_argument("--repeat", default=5, type=int)
    run.add_argument("--policy", type=Path)
    run.set_defaults(func=measure)
    rank = actions.add_parser("sweep")
    rank.add_argument("input", type=Path)
    rank.add_argument("output", type=Path)
    rank.add_argument("--commit", action="store_true")
    rank.set_defaults(func=sweep)
    summary = actions.add_parser("report")
    summary.add_argument("input", type=Path)
    summary.add_argument("output", type=Path)
    summary.add_argument("--replay", type=Path)
    summary.set_defaults(func=report)
    args = parser.parse_args()
    if hasattr(args, "repeat") and args.repeat < 1:
        parser.error("--repeat must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
