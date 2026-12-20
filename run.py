#!/usr/bin/env python3
"""One-command task runner for the lane-change decision repo.

Every task is a single command, executed from the repo root with the right
environment and prerequisite checks:

    python run.py doctor                  # environment / data / artifact self-check
    python run.py build-scenes            # raw highD -> SceneDB (shared by all models)
    python run.py train-cnn               # train DOP CNN
    python run.py test-cnn                # evaluate DOP CNN on held-out recordings
    python run.py train-rnn               # train LSTM
    python run.py test-rnn                # evaluate LSTM on held-out recordings
    python run.py train-rl --algo dqn     # train RL agent (dqn/double_dqn/dueling_dqn/ppo)
    python run.py test-rl  --algo dqn     # evaluate RL agent
    python run.py pipeline                # scenes -> train CNN + RNN + RL
    python run.py list                    # list tasks

Data root resolution (highest priority first):
    1. ``--data-root`` CLI flag
    2. ``LC_DATASET__ROOT`` environment variable
    3. ``dataset.root`` in ``configs/base.yaml``
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
OUTPUT = REPO_ROOT / "output"
DB = OUTPUT / "scenes" / "scenes.db"
FEATURES_DIR = OUTPUT / "scenes" / "features"
PLOTS = OUTPUT / "plots"
PY = sys.executable

ALGOS = ("dqn", "double_dqn", "dueling_dqn", "ppo")

CHECKPOINTS = {
    "cnn": OUTPUT / "best_accuracy_net.pth",
    "rnn": OUTPUT / "rnn_best.pth",
    "rl": lambda algo: OUTPUT / f"{algo}_best.pth",
}


# --------------------------------------------------------------------------- #
# paths / prerequisite checks
# --------------------------------------------------------------------------- #

def dataset_root() -> Path:
    """Resolve the highD root from env -> config -> portable default."""
    env = os.environ.get("LC_DATASET__ROOT")
    if env:
        return Path(env).expanduser()
    from configs.settings import load_settings
    return Path(load_settings().dataset.root).expanduser()


def require(path: Path, what: str, hint: str) -> None:
    if not path.exists():
        raise SystemExit(f"\n[missing] {what}: {path}\n  -> {hint}\n")


def check_data() -> None:
    root = dataset_root()
    require(root / "data" / "01_recordingMeta.csv", "highD dataset",
            "export LC_DATASET__ROOT=/path/to/highd-dataset-v1.0  (or pass --data-root)")


def check_scenes() -> None:
    """Train/test only need the built scene library, not the raw highD csvs."""
    require(DB, "scene library", "run: python run.py build-scenes")
    require(FEATURES_DIR, "scene features", "run: python run.py build-scenes")


def resolve_checkpoint(model: str, algo: str | None = None,
                       override: str | None = None) -> Path:
    """Checkpoint path: CLI override or default output location (no existence check)."""
    if override:
        return Path(override).expanduser()
    return CHECKPOINTS[model](algo) if callable(CHECKPOINTS[model]) else CHECKPOINTS[model]


def check_checkpoint(model: str, algo: str | None = None,
                     override: str | None = None) -> Path:
    """For test tasks: resolve the checkpoint and fail early if it does not exist."""
    path = resolve_checkpoint(model, algo, override)
    hint = f"run: python run.py train-{model}" + (f" --algo {algo}" if algo else "")
    require(path, f"{model.upper()} checkpoint", hint)
    return path


# --------------------------------------------------------------------------- #
# command builders (each returns a list of argv lists)
# --------------------------------------------------------------------------- #

def _opt(flag: str, value) -> list[str]:
    return [] if value is None else [flag, str(value)]


def _module(module: str, *args) -> list[str]:
    return [PY, "-m", module, *map(str, args)]


def task_build_scenes(a) -> list[list[str]]:
    check_data()
    cmd = _module("features.build_scenes", "--db", DB, "--features-dir", FEATURES_DIR)
    if a.recordings:
        cmd += ["--recordings", *map(str, a.recordings)]
    cmd += _opt("--limit", a.limit)
    labels = _module("metadata.apply_labels", "--db", DB, "--features-dir", FEATURES_DIR)
    return [cmd, labels]


def task_train_cnn(a) -> list[list[str]]:
    check_scenes()
    cmd = _module("models.dop_cnn_model.train", "--db", DB, "--features-dir", FEATURES_DIR,
                  "--checkpoint", resolve_checkpoint("cnn", override=a.checkpoint), "--device", a.device)
    cmd += _opt("--epochs", a.epochs) + _opt("--batch-size", a.batch_size) + _opt("--max-scenes", a.max_scenes)
    return [cmd + a.extra]


def task_test_cnn(a) -> list[list[str]]:
    check_scenes()
    checkpoint = check_checkpoint("cnn", override=a.checkpoint)
    cmd = _module("models.dop_cnn_model.test", "--db", DB, "--features-dir", FEATURES_DIR,
                  "--checkpoint", checkpoint, "--device", a.device)
    cmd += _opt("--batch-size", a.batch_size) + _opt("--max-scenes", a.max_scenes)
    return [cmd + a.extra]


def task_train_rnn(a) -> list[list[str]]:
    check_scenes()
    cmd = _module("models.rnn_model.train", "--db", DB, "--features-dir", FEATURES_DIR,
                  "--checkpoint", resolve_checkpoint("rnn", override=a.checkpoint), "--device", a.device)
    cmd += _opt("--epochs", a.epochs) + _opt("--batch-size", a.batch_size) + _opt("--max-scenes", a.max_scenes)
    return [cmd + a.extra]


def task_test_rnn(a) -> list[list[str]]:
    check_scenes()
    checkpoint = check_checkpoint("rnn", override=a.checkpoint)
    cmd = _module("models.rnn_model.test", "--db", DB, "--features-dir", FEATURES_DIR,
                  "--checkpoint", checkpoint, "--device", a.device)
    cmd += _opt("--batch-size", a.batch_size) + _opt("--max-scenes", a.max_scenes)
    return [cmd + a.extra]


def task_train_rl(a) -> list[list[str]]:
    check_scenes()
    cmd = _module("models.rl_models.train", "--algo", a.algo, "--device", a.device,
                  "--db", DB, "--features-dir", FEATURES_DIR)
    cmd += _opt("--max-episodes", a.max_scenes)
    return [cmd + a.extra]


def task_test_rl(a) -> list[list[str]]:
    check_scenes()
    checkpoint = check_checkpoint("rl", a.algo, override=a.checkpoint)
    cmd = _module("models.rl_models.test", "--algo", a.algo, "--device", a.device,
                  "--db", DB, "--features-dir", FEATURES_DIR, "--checkpoint", checkpoint)
    cmd += _opt("--max-episodes", a.max_scenes)
    return [cmd + a.extra]


def task_pipeline(a) -> list[list[str]]:
    """Full pipeline: scenes -> train + test CNN, RNN and RL in dependency order."""
    if getattr(a, "skip_build", False):
        check_scenes()
        cmds: list[list[str]] = []
    else:
        check_data()
        cmds = task_build_scenes(a)
    db_args = ["--db", DB, "--features-dir", FEATURES_DIR, "--device", a.device]
    train_args = _opt("--epochs", a.epochs) + _opt("--batch-size", a.batch_size) + _opt("--max-scenes", a.max_scenes)
    eval_args = _opt("--batch-size", a.batch_size) + _opt("--max-scenes", a.max_scenes)
    cmds.append(_module("models.dop_cnn_model.train", *db_args, "--checkpoint", CHECKPOINTS["cnn"], *train_args))
    cmds.append(_module("models.dop_cnn_model.test", *db_args, "--checkpoint", CHECKPOINTS["cnn"], *eval_args))
    cmds.append(_module("models.rnn_model.train", *db_args, "--checkpoint", CHECKPOINTS["rnn"], *train_args))
    cmds.append(_module("models.rnn_model.test", *db_args, "--checkpoint", CHECKPOINTS["rnn"], *eval_args))
    cmds.append(_module("models.rl_models.train", "--algo", a.algo, *db_args,
                        *_opt("--max-episodes", a.max_scenes)))
    cmds.append(_module("models.rl_models.test", "--algo", a.algo, *db_args,
                        "--checkpoint", CHECKPOINTS["rl"](a.algo), *_opt("--max-episodes", a.max_scenes)))
    return cmds


BUILDERS = {
    "build-scenes": task_build_scenes,
    "train-cnn": task_train_cnn,
    "test-cnn": task_test_cnn,
    "train-rnn": task_train_rnn,
    "test-rnn": task_test_rnn,
    "train-rl": task_train_rl,
    "test-rl": task_test_rl,
    "pipeline": task_pipeline,
}

TASK_HELP = {
    "doctor": "environment / data / artifact self-check",
    "build-scenes": "raw highD -> SceneDB (shared features for all models)",
    "train-cnn": "train the DOP CNN",
    "test-cnn": "evaluate the DOP CNN on held-out recordings",
    "train-rnn": "train the LSTM",
    "test-rnn": "evaluate the LSTM on held-out recordings",
    "train-rl": "train an RL agent (--algo dqn|double_dqn|dueling_dqn|ppo)",
    "test-rl": "evaluate an RL agent on held-out recordings",
    "pipeline": "build scenes, then train + test CNN + RNN + RL",
    "list": "list all tasks",
}


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #

def _mark(path: Path) -> str:
    return "OK " if path.exists() else "-- "


def run_doctor() -> int:
    print("=" * 64)
    print("lane-change decision repo — environment self-check")
    print("=" * 64)
    ok = True

    print(f"\n[python]  {sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info < (3, 10):
        print("  WARNING: Python 3.10+ recommended")
        ok = False

    try:
        import torch
        print(f"\n[torch]   {torch.__version__}")
        cuda = torch.cuda.is_available()
        print(f"  cuda available: {cuda}")
        if cuda:
            print(f"  gpus: {torch.cuda.device_count()} | device0: {torch.cuda.get_device_name(0)}")
        else:
            print("  WARNING: no CUDA — training falls back to CPU (slow).")
    except Exception as exc:  # noqa: BLE001
        print(f"\n[torch]   import FAILED: {exc}")
        ok = False

    root = dataset_root()
    print(f"\n[config]  dataset.root={root}")
    print(f"          scene db={DB}")

    n_meta = len(list((root / "data").glob("*_recordingMeta.csv"))) if (root / "data").exists() else 0
    data_ok = n_meta > 0
    print(f"\n[data]    recordings found: {n_meta}  (expected 60)")
    if not data_ok:
        if DB.exists():
            print("  raw highD not found — fine for train/test; only `build-scenes` needs it.")
        else:
            print("  MISSING data/*_recordingMeta.csv — set LC_DATASET__ROOT or --data-root")
            ok = False

    print("\n[artifacts]")
    for label, path in (
        ("scene library (db)", DB),
        ("scene features (parquet)", FEATURES_DIR),
        ("CNN checkpoint", CHECKPOINTS["cnn"]),
        ("RNN checkpoint", CHECKPOINTS["rnn"]),
        ("RL dqn checkpoint", CHECKPOINTS["rl"]("dqn")),
        ("plots", PLOTS),
    ):
        print(f"  {_mark(path)} {label:22s} {path}")

    if not DB.exists():
        print("\n[next] python run.py build-scenes")
    elif not CHECKPOINTS["cnn"].exists() or not CHECKPOINTS["rnn"].exists():
        print("\n[next] python run.py train-cnn / train-rnn / train-rl --algo dqn")
    else:
        print("\n[next] python run.py test-cnn / test-rnn / test-rl --algo dqn")

    print("\n" + ("[OK] environment ready" if ok else "[NOT READY] fix the items above"))
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-command task runner (cwd is forced to the repo root).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {name:14s} {desc}" for name, desc in TASK_HELP.items()),
    )
    parser.add_argument("task", choices=list(TASK_HELP))
    parser.add_argument("--data-root", help="highD dataset root (sets LC_DATASET__ROOT)")
    parser.add_argument("--device", default="auto", help="auto | cuda | cuda:0 | cpu")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--algo", default="dqn", choices=list(ALGOS))
    parser.add_argument("--recordings", type=int, nargs="+", help="recording ids (default: all 1..60)")
    parser.add_argument("--limit", type=int, help="cap lane-change scenes per recording (smoke)")
    parser.add_argument("--max-scenes", type=int, help="cap scenes/episodes per split (smoke)")
    parser.add_argument("--checkpoint", help="override checkpoint path for train/test (default: output/...)")
    parser.add_argument("--skip-build", action="store_true", help="pipeline: reuse existing scene library")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running")
    return parser


def main() -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args()
    args.extra = extra

    if args.data_root:
        os.environ["LC_DATASET__ROOT"] = str(Path(args.data_root).expanduser())

    if args.task == "list":
        for name, desc in TASK_HELP.items():
            print(f"{name:14s} {desc}")
        return 0
    if args.task == "doctor":
        return run_doctor()

    cmds = BUILDERS[args.task](args)
    if args.dry_run:
        for cmd in cmds:
            print(" ".join(cmd))
        return 0

    os.chdir(REPO_ROOT)
    for cmd in cmds:
        print(f"\n$ {' '.join(cmd)}", flush=True)
        env = os.environ.copy()
        env.setdefault("PYTHONPATH", str(REPO_ROOT))
        code = subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode
        if code != 0:
            print(f"\n[stopped] command exited with {code}")
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())