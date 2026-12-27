"""Check the paper's prepared splits and run its CNN1D experiments."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "uo": dict(directory="uo_medium", classes=5, channels=2, batch_size=128,
               alpha=0.25, stride=4096, train_ratio=0.7, test_samples=8640,
               split="source_chunk_train_test_then_client_allocation", history_lambda=0.6),
    "hust": dict(directory="hust_balanced_medium", classes=4, channels=1, batch_size=128,
                 alpha=0.40, stride=128, train_ratio=0.7, test_samples=7712,
                 split="source_chunk_train_test_then_client_allocation", history_lambda=0.6),
    "pu": dict(directory="pu", classes=4, channels=1, batch_size=512,
               alpha=0.05, stride=512, train_ratio=0.8, test_samples=29760,
               split="by_source_file", history_lambda=0.8),
}
ALGORITHMS = (
    "FedAvg", "FedProx", "MOON", "FedProto", "FedSimGHHistNoSize",
    "FedAvgSimNormNoSize", "FedAvgSimNormHistNoSize", "FedGH", "FedSimGH",
    "FedSimGHHistRawNoSize",
)


def check_dataset(key):
    profile = DATASETS[key]
    directory = ROOT / "dataset" / profile["directory"]
    with (directory / "config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    expected = dict(num_clients=20, num_classes=profile["classes"], seed=42,
                    window_size=2048, window_stride=profile["stride"],
                    train_ratio=profile["train_ratio"], dirichlet_alpha=profile["alpha"],
                    split_strategy=profile["split"])
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"{directory.name}: {field}={config.get(field)!r}; paper requires {value!r}")
    counts = {}
    for split in ("train", "test"):
        count = 0
        for client in range(20):
            path = directory / split / f"{client}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing paper dataset file: {path}")
            with np.load(path, allow_pickle=True) as archive:
                data = archive["data"].tolist()
            x, y = np.asarray(data["x"]), np.asarray(data["y"])
            if x.shape != (len(y), 2048, profile["channels"]) or y.ndim != 1 or not len(y):
                raise ValueError(f"Invalid input or label shape in {path}: {x.shape}, {y.shape}")
            if not np.issubdtype(y.dtype, np.integer) or np.any(y < 0) or np.any(y >= profile["classes"]):
                raise ValueError(f"Invalid class labels in {path}")
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite signal values in {path}")
            count += len(y)
        counts[split] = count
    if counts["test"] != profile["test_samples"]:
        raise ValueError(f"{directory.name}: test sample count {counts['test']} differs from paper ({profile['test_samples']})")
    print(f"OK {key.upper()}: {directory.name}, 20 clients, "
          f"train={counts['train']}, test={counts['test']}, channels={profile['channels']}", flush=True)


def build_command(args, key, algorithm, run_tag):
    profile = DATASETS[key]
    sim_tau = 4.0 if key == "pu" and algorithm in {"FedAvgSimNormNoSize", "FedAvgSimNormHistNoSize"} else 3.0
    history_lambda = 0.8 if key == "uo" and algorithm == "FedAvgSimNormHistNoSize" else profile["history_lambda"]
    if args.sim_tau is not None:
        sim_tau = args.sim_tau
    if args.history_lambda is not None:
        history_lambda = args.history_lambda
    rounds = args.rounds if args.rounds is not None else (2 if args.mode == "smoke" else 5000)
    command = [sys.executable, "main.py", "-data", profile["directory"],
               "-ncl", str(profile["classes"]), "-m", "CNN1D", "-dev", args.device,
               "-lbs", str(profile["batch_size"]), "-lr", "0.001", "-gr", str(rounds),
               "-ls", "1", "-nc", "20", "-jr", str(args.join_ratio),
               "-eg", "1" if args.mode == "smoke" else "10",
               "-pg", "1" if args.mode == "smoke" else "10", "-t", "1",
               "-algo", algorithm, "-stau", str(sim_tau),
               "--sim_history_lambda", str(history_lambda), "--gh_conflict_threshold", "0",
               "-go", f"paper_{args.mode}_{profile['directory']}_{algorithm}_{run_tag}"]
    # Baseline defaults follow the existing strict PU comparison scripts.
    if algorithm == "FedProx":
        command += ["-mu", "0.01"]
    elif algorithm == "MOON":
        command += ["-mu", "1.0", "-tau", "1.0"]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all",
                        help="hust always selects the paper's hust_balanced_medium split")
    parser.add_argument("--mode", choices=["check", "smoke", "paper"], default="check",
                        help="check: validate data; smoke: 2 rounds; paper: 5000 rounds")
    parser.add_argument("--algorithm", nargs="+", choices=ALGORITHMS, default=["FedSimGHHistNoSize"])
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--join-ratio", type=float, default=0.2)
    parser.add_argument("--sim-tau", type=float)
    parser.add_argument("--history-lambda", type=float)
    parser.add_argument("--dry-run", action="store_true", help="validate data and print training commands")
    args = parser.parse_args()
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be at least 1")
    if not 0 < args.join_ratio <= 1 or int(20 * args.join_ratio) < 1:
        parser.error("--join-ratio must select at least one of the 20 clients and be at most 1")
    if args.history_lambda is not None and not 0 <= args.history_lambda <= 1:
        parser.error("--history-lambda must be between 0 and 1")
    keys = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for key in keys:
        check_dataset(key)
    if args.mode == "check":
        return
    environment = os.environ.copy()
    environment.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for key in keys:
        for algorithm in args.algorithm:
            command = build_command(args, key, algorithm, run_tag)
            print(f"\n{key.upper()} / {algorithm} / {args.mode}", flush=True)
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=ROOT / "system", env=environment, check=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
