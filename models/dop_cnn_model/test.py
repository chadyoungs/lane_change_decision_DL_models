"""Evaluate a trained DOP CNN checkpoint on the held-out recordings.

Uses the same recording-grouped split as ``train.py`` (same seed/test-ratio).
Writes a confusion-matrix figure next to the checkpoint.

Usage
-----
    python -m models.dop_cnn_model.test --checkpoint output/best_accuracy_net.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from features.splits import prepare_split
from models.dop_cnn_model.dataset import DOP_KEYS, DopDataset
from models.dop_cnn_model.model import CN_FC
from training.engine import get_logger, load_state_dict, resolve_device
from training.evaluation import evaluate_classifier
from training.plotting import plot_confusion_matrix

logger = get_logger("cnn.test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained DOP CNN checkpoint on the test recordings")
    parser.add_argument("--db", default="output/scenes/scenes.db")
    parser.add_argument("--features-dir", default="output/scenes/features")
    parser.add_argument("--checkpoint", default="output/best_accuracy_net.pth")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-scenes", type=int, default=None, help="cap scenes per split (smoke tests)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    _, test_scenes = prepare_split(
        args.db, args.features_dir, test_ratio=args.test_ratio, seed=args.seed,
        keys=DOP_KEYS, max_scenes=args.max_scenes,
    )
    test_set = DopDataset(test_scenes)
    if not len(test_set):
        raise SystemExit("No usable DOP scenes in the test split.")
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    logger.info("test samples: %d (%d recordings)", len(test_set), len(test_set.recordings()))

    model = CN_FC().to(device)
    model.load_state_dict(load_state_dict(args.checkpoint, device))

    def forward(batch):
        ego, sur, vector, labels = batch
        logits = model(ego.float().to(device), sur.float().to(device), vector.float().to(device))
        return logits, labels.to(device)

    metrics = evaluate_classifier(model, loader, device, forward)
    print(metrics.report("CNN test"))

    plot_path = Path(args.checkpoint).with_name("plots") / "cnn_confusion.png"
    plot_confusion_matrix(metrics.confusion, plot_path, title="CNN test confusion")
    logger.info("confusion matrix figure: %s", plot_path)


if __name__ == "__main__":
    main()