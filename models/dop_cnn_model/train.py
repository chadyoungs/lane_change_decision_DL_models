"""Train the DOP CNN (CN_FC) on DOP features from the scene library.

Train/test split is grouped by recording id.  Best checkpoint (highest test
accuracy) is saved as a plain ``state_dict``; training curves are written next
to it.

Usage
-----
    python -m models.dop_cnn_model.train --epochs 100 --checkpoint output/best_accuracy_net.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from features.splits import prepare_split
from models.dop_cnn_model.dataset import DOP_KEYS, DopDataset
from models.dop_cnn_model.model import CN_FC
from training.engine import get_logger, resolve_device, save_state_dict, seed_everything
from training.evaluation import evaluate_classifier
from training.plotting import plot_history

logger = get_logger("cnn.train")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the DOP CNN lane-change model")
    parser.add_argument("--db", default="output/scenes/scenes.db")
    parser.add_argument("--features-dir", default="output/scenes/features")
    parser.add_argument("--checkpoint", default="output/best_accuracy_net.pth")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-scenes", type=int, default=None, help="cap scenes per split (smoke tests)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)

    train_scenes, test_scenes = prepare_split(
        args.db, args.features_dir, test_ratio=args.test_ratio, seed=args.seed,
        keys=DOP_KEYS, max_scenes=args.max_scenes,
    )
    train_set, test_set = DopDataset(train_scenes), DopDataset(test_scenes)
    if not len(train_set) or not len(test_set):
        raise SystemExit("No usable DOP scenes in the scene library for the requested split.")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)
    logger.info("train %d scenes (%d recordings) | test %d scenes (%d recordings)",
                len(train_set), len(train_set.recordings()), len(test_set), len(test_set.recordings()))

    model = CN_FC().to(device)
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        logger.info("using DataParallel on %d GPUs", torch.cuda.device_count())
        model = nn.DataParallel(model)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    def forward(batch):
        ego, sur, vector, labels = batch
        logits = model(ego.float().to(device), sur.float().to(device), vector.float().to(device))
        return logits, labels.to(device)

    history: dict[str, list[float]] = {"train_loss": [], "test_acc": []}
    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_num = 0.0, 0
        for batch in train_loader:
            ego, sur, vector, labels = batch
            optimizer.zero_grad()
            logits = model(ego.float().to(device), sur.float().to(device), vector.float().to(device))
            loss = loss_fn(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_num += len(labels)

        test_metrics = evaluate_classifier(model, test_loader, device, forward)
        avg_loss = total_loss / max(total_num, 1)
        history["train_loss"].append(avg_loss)
        history["test_acc"].append(test_metrics.accuracy)
        logger.info("epoch %3d | loss %.4f | test_acc %.4f | test_miss %.4f | test_fa %.4f",
                    epoch, avg_loss, test_metrics.accuracy,
                    test_metrics.miss_rate, test_metrics.false_alarm_rate)

        if test_metrics.accuracy > best_acc:
            best_acc = test_metrics.accuracy
            state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            save_state_dict(state, args.checkpoint)
            logger.info("saved best checkpoint (acc=%.4f) -> %s", best_acc, args.checkpoint)

    plot_path = Path(args.checkpoint).with_name("plots") / "cnn_training.png"
    plot_history(history, plot_path, title="CNN training history")
    logger.info("best test accuracy: %.4f | curves: %s", best_acc, plot_path)


if __name__ == "__main__":
    main()