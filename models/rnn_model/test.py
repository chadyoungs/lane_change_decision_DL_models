"""Evaluate a trained RNN checkpoint on the held-out recordings.

Uses the same recording-grouped split as ``train.py`` (same seed/test-ratio).
Writes a confusion-matrix figure next to the checkpoint.

Usage
-----
    python -m models.rnn_model.test --checkpoint output/rnn_best.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from features.splits import prepare_split
from models.rnn_model.dataset import DEFAULT_SEQ_LEN, FEATURE_A_DIM, SequenceDataset
from models.rnn_model.model import PredicterRNN
from training.engine import get_logger, load_state_dict, resolve_device
from training.evaluation import evaluate_classifier
from training.plotting import plot_confusion_matrix

logger = get_logger("rnn.test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained RNN checkpoint on the test recordings")
    parser.add_argument("--db", default="output/scenes/scenes.db")
    parser.add_argument("--features-dir", default="output/scenes/features")
    parser.add_argument("--checkpoint", default="output/rnn_best.pth")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-scenes", type=int, default=None, help="cap scenes per split (smoke tests)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    _, test_scenes = prepare_split(
        args.db, args.features_dir, test_ratio=args.test_ratio, seed=args.seed,
        keys=("feature_a",), max_scenes=args.max_scenes,
    )
    test_set = SequenceDataset(test_scenes, seq_len=DEFAULT_SEQ_LEN)
    if not len(test_set):
        raise SystemExit("No usable Feature-A sequences in the test split.")
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    logger.info("test sequences: %d (%d recordings)", len(test_set), len(test_set.recordings()))

    model = PredicterRNN(FEATURE_A_DIM, args.hidden_dim, 3, args.num_layers, args.dropout).to(device)
    model.load_state_dict(load_state_dict(args.checkpoint, device))

    def forward(batch: tuple[torch.Tensor, torch.Tensor]):
        features, labels = batch
        return model(features.to(device)), labels.to(device)

    metrics = evaluate_classifier(model, loader, device, forward)
    print(metrics.report("RNN test"))

    plot_path = Path(args.checkpoint).with_name("plots") / "rnn_confusion.png"
    plot_confusion_matrix(metrics.confusion, plot_path, title="RNN test confusion")
    logger.info("confusion matrix figure: %s", plot_path)


if __name__ == "__main__":
    main()