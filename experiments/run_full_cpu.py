"""Run the full CPU comparison with configuration-aware restart and time limits."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT = ROOT / "experiments" / "results_full_cpu_corrected"
DATASETS = ("Grocery_and_Gourmet_Food", "ML_1MTOPK")
METRICS = ("HR@10", "NDCG@10", "HR@20", "NDCG@20")

MODEL_ARGS = {
    "BPRMF": ["--emb_size", "64"],
    "LightGCN": ["--emb_size", "64", "--n_layers", "3"],
    "SimGCL": [
        "--emb_size", "64", "--n_layers", "3", "--cl_rate", "0.2",
        "--temperature", "0.2", "--eps", "0.1", "--include_ego", "0",
    ],
}


def parse_metrics(log_path: Path) -> dict[str, float]:
    text = log_path.read_bytes().decode("utf-8", errors="ignore")
    final = re.findall(r"Test After Training: \(([^\n]+)\)", text)
    if not final:
        raise RuntimeError(f"Missing final test metrics in {log_path}")
    metrics = dict(pair.strip().split(":") for pair in final[-1].split(","))
    result = {name: float(metrics[name]) for name in METRICS}
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError(f"Non-finite test metrics in {log_path}")
    return result


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


@contextmanager
def output_lock(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another experiment is using {output}") from exc
        yield  # Closing the file also releases the OS lock.


def command_args(dataset: str, model: str, args: argparse.Namespace) -> list[str]:
    model_args = MODEL_ARGS[model].copy()
    if model == "SimGCL":
        model_args[model_args.index("--cl_rate") + 1] = str(args.simgcl_cl_rate)
    return [
        "--model_name", model, "--dataset", dataset,
        "--path", str(args.data_dir), "--cache_corpus", "0", "--gpu", "",
        "--lr", "0.001", "--l2", "0.0001",
        "--batch_size", "2048", "--eval_batch_size", "512",
        "--epoch", str(args.epochs), "--early_stop", str(args.patience),
        "--num_workers", "0", "--random_seed", str(args.seed),
        "--topk", "10,20", "--metric", "NDCG,HR", "--main_metric", "NDCG@20",
        "--save_final_results", "0",
    ] + model_args


def completed_run(run_dir: Path, config: dict) -> dict | None:
    result_path = run_dir / "result.json"
    model_path = run_dir / "best.pt"
    if not result_path.is_file() or not model_path.is_file():
        return None
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result["config"] != config or result["checkpoint_sha256"] != file_hash(model_path):
        return None
    return result["row"]


def write_rows(output: Path, rows: list[dict]) -> None:
    fields = [
        "dataset", "model", "status", "seed", "max_epochs", "patience",
        "elapsed_seconds", *METRICS,
    ]
    temporary = output / "results.tmp"
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "results.csv")


def run_plan(args: argparse.Namespace) -> int:
    output = args.output_dir
    data_hashes = {
        dataset: {split: file_hash(args.data_dir / dataset / f"{split}.csv")
                  for split in ("train", "dev", "test")}
        for dataset in args.datasets
    }
    source = hashlib.sha256()
    for path in sorted(SRC.rglob("*.py")):
        source.update(path.relative_to(SRC).as_posix().encode("utf-8"))
        source.update(file_hash(path).encode("ascii"))

    environment = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)}
    ledger = output / "budget.json"
    spent = json.loads(ledger.read_text(encoding="utf-8"))["charged_seconds"] if ledger.exists() else 0.0
    budget = args.time_limit_hours * 3600

    pending, rows = [], []
    for dataset in dict.fromkeys(args.datasets):
        for model in dict.fromkeys(args.models):
            config = {
                "arguments": command_args(dataset, model, args),
                "dataset_sha256": data_hashes[dataset],
                "source_sha256": source.hexdigest(),
                "threads": args.threads,
                "python": sys.version,
                "packages": {name: version(name) for name in ("torch", "numpy", "pandas", "scipy")},
            }
            key = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
            run_dir = output / "runs" / dataset / model / key[:16]
            cached = completed_run(run_dir, config)
            if cached is None:
                pending.append((dataset, model, run_dir, config))
            else:
                rows.append(cached)
                print(f"SKIP verified: {dataset} / {model}", flush=True)

    status = "partial"
    exit_code = 0
    planned_runs = len(rows) + len(pending)
    for dataset, model, run_dir, config in pending[:args.runs_per_invocation]:
        remaining = budget - spent
        if remaining <= 0:
            status, exit_code = "time-limit", 124
            break
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / f"attempt-{time.time_ns()}.txt"
        model_path = run_dir / "best.pt"
        resume_path = run_dir / "resume.pt"
        command = [
            sys.executable, "main.py", *config["arguments"], "--log_file", str(log_path),
            "--model_path", str(model_path), "--resume_state", str(resume_path),
        ]
        # Reserve before launching. A killed supervisor leaves the reservation
        # charged because the attempt's actual end cannot be established.
        write_json(ledger, {"charged_seconds": budget, "active_attempt": str(log_path)})
        start = time.monotonic()
        try:
            subprocess.run(command, cwd=SRC, env=environment, check=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            status, exit_code = "time-limit", 124
            break
        finally:
            elapsed = time.monotonic() - start
            spent += elapsed
            write_json(ledger, {"charged_seconds": spent})

        row = {
            "dataset": dataset, "model": model, "status": "completed",
            "seed": args.seed, "max_epochs": args.epochs, "patience": args.patience,
            "elapsed_seconds": round(elapsed, 2), **parse_metrics(log_path),
        }
        write_json(run_dir / "result.json", {
            "config": config, "checkpoint_sha256": file_hash(model_path),
            "log": log_path.name, "row": row,
        })
        rows.append(row)
        write_rows(output, rows)

    rows.sort(key=lambda row: (args.datasets.index(row["dataset"]), list(MODEL_ARGS).index(row["model"])))
    write_rows(output, rows)
    if len(rows) == planned_runs:
        status = "completed"
    summary = {
        "status": status, "completed_runs": len(rows), "planned_runs": planned_runs,
        "charged_seconds": round(spent, 2), "budget_hours": args.time_limit_hours,
    }
    write_json(output / "status.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit-hours", type=float, default=10.0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--runs-per-invocation", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--models", nargs="+", choices=MODEL_ARGS, default=list(MODEL_ARGS))
    parser.add_argument("--simgcl-cl-rate", type=float, default=0.2)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not math.isfinite(args.time_limit_hours) or args.time_limit_hours <= 0:
        parser.error("--time-limit-hours must be finite and positive")
    if min(args.epochs, args.patience, args.runs_per_invocation, args.threads) < 1:
        parser.error("epochs, patience, runs per invocation and threads must be positive")
    if not math.isfinite(args.simgcl_cl_rate) or args.simgcl_cl_rate < 0:
        parser.error("--simgcl-cl-rate must be finite and nonnegative")
    args.data_dir = args.data_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.output_dir == ROOT / "experiments" / "results_full_cpu":
        parser.error("Use a different output directory from the historical results.")
    if args.output_dir == OUTPUT and args.simgcl_cl_rate != 0.2:
        parser.error("Use a separate --output-dir when changing the SimGCL contrastive weight.")
    for dataset in args.datasets:
        for split in ("train", "dev", "test"):
            path = args.data_dir / dataset / f"{split}.csv"
            if not path.is_file():
                parser.error(f"Missing {path}. Prepare the dataset as described in README.md.")
    with output_lock(args.output_dir):
        return run_plan(args)


if __name__ == "__main__":
    raise SystemExit(main())
