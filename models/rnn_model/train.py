"""Train the PredicterRNN (LSTM) on Feature-A sequences from the scene library.

The train/test split is grouped by recording id, so no recording contributes
to both sides.  Best checkpoint (highest test accuracy) is saved as a plain
``state_dict``.  Training curves are written next to the checkpoint.

Usage
-----
    python -m models.rnn_model.train --epochs 30 --checkpoint output/rnn_best.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from features.splits import prepare_split
from models.rnn_model.dataset import DEFAULT_SEQ_LEN, FEATURE_A_DIM, SequenceDataset
from models.rnn_model.model import PredicterRNN
from training.engine import get_logger, resolve_device, save_state_dict, seed_everything
from training.evaluation import evaluate_classifier
from training.plotting import plot_history

logger = get_logger("rnn.train")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the RNN lane-change model on the scene library")
    parser.add_argument("--db", default="output/scenes/scenes.db")
    parser.add_argument("--features-dir", default="output/scenes/features")
    parser.add_argument("--checkpoint", default="output/rnn_best.pth")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-scenes", type=int, default=None, help="cap scenes per split (smoke tests)")
    parser.add_argument("--device", default="auto")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)

    train_scenes, test_scenes = prepare_split(
        args.db, args.features_dir, test_ratio=args.test_ratio, seed=args.seed,
        keys=("feature_a",), max_scenes=args.max_scenes,
    )
    train_set = SequenceDataset(train_scenes, seq_len=DEFAULT_SEQ_LEN)
    test_set = SequenceDataset(test_scenes, seq_len=DEFAULT_SEQ_LEN)
    if not len(train_set) or not len(test_set):
        raise SystemExit("No usable Feature-A sequences in the scene library for the requested split.")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    logger.info("train %d sequences (%d recordings) | test %d sequences (%d recordings)",
                len(train_set), len(train_set.recordings()), len(test_set), len(test_set.recordings()))

    model = PredicterRNN(FEATURE_A_DIM, args.hidden_dim, 3, args.num_layers, args.dropout).to(device)
    loss_fn = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    def forward(batch: tuple[torch.Tensor, torch.Tensor]):
        features, labels = batch
        return model(features.to(device)), labels.to(device)

    history: dict[str, list[float]] = {"train_loss": [], "train_acc": [], "test_acc": []}
    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            features, labels = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_metrics = evaluate_classifier(model, train_loader, device, forward)
        test_metrics = evaluate_classifier(model, test_loader, device, forward)
        avg_loss = total_loss / max(len(train_loader), 1)
        history["train_loss"].append(avg_loss)
        history["train_acc"].append(train_metrics.accuracy)
        history["test_acc"].append(test_metrics.accuracy)

        logger.info("epoch %3d | loss %.4f | train_acc %.4f | test_acc %.4f | test_miss %.4f | test_fa %.4f",
                    epoch, avg_loss, train_metrics.accuracy, test_metrics.accuracy,
                    test_metrics.miss_rate, test_metrics.false_alarm_rate)

        if test_metrics.accuracy > best_acc:
            best_acc = test_metrics.accuracy
            save_state_dict(model.state_dict(), args.checkpoint)
            logger.info("saved best checkpoint (acc=%.4f) -> %s", best_acc, args.checkpoint)

    plot_path = Path(args.checkpoint).with_name("plots") / "rnn_training.png"
    plot_history(history, plot_path, title="RNN training history")
    logger.info("best test accuracy: %.4f | curves: %s", best_acc, plot_path)


if __name__ == "__main__":
    main()