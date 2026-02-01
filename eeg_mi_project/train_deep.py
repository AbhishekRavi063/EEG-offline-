"""Train deep learning models (EEGNet, CNN1D, CNN-LSTM) on epoch data."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from eeg_mi_project.models.eegnet import EEGNet
from eeg_mi_project.models.cnn1d import CNN1D
from eeg_mi_project.models.cnn_lstm import CNN_LSTM
from eeg_mi_project.evaluation.metrics import compute_metrics
from eeg_mi_project.utils.plot_utils import plot_learning_curves


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return total_loss / len(loader), correct / total


def eval_epoch(model, loader, device):
    model.eval()
    all_pred, all_true, all_prob = [], [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            logits = model(X)
            prob = torch.softmax(logits, 1)
            pred = logits.argmax(1)
            all_pred.append(pred.cpu().numpy())
            all_true.append(y.numpy())
            all_prob.append(prob.cpu().numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    y_prob = np.concatenate(all_prob)
    acc = (y_pred == y_true).mean()
    return acc, y_true, y_pred, y_prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--X_path", type=str, help="Path to X.npy (n_epochs, n_ch, n_times)")
    parser.add_argument("--y_path", type=str, help="Path to y.npy")
    parser.add_argument("--model", type=str, default="eegnet", choices=["eegnet", "cnn1d", "cnn_lstm"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--results_dir", type=str, default="./results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = np.load(args.X_path)
    y = np.load(args.y_path)
    y = y.astype(np.int64)
    n_classes = len(np.unique(y))
    n_channels, n_times = X.shape[1], X.shape[2]

    # Normalize
    X = (X - X.mean(axis=(1, 2), keepdims=True)) / (X.std(axis=(1, 2), keepdims=True) + 1e-8)
    X = torch.from_numpy(X).float()
    y = torch.from_numpy(y)

    # Split
    n = len(X)
    idx = np.random.permutation(n)
    split = int(0.8 * n)
    X_tr, X_te = X[idx[:split]], X[idx[split:]]
    y_tr, y_te = y[idx[:split]], y[idx[split:]]

    train_ds = TensorDataset(X_tr, y_tr)
    test_ds = TensorDataset(X_te, y_te)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    if args.model == "eegnet":
        model = EEGNet(n_channels, n_times, n_classes).to(device)
    elif args.model == "cnn1d":
        model = CNN1D(n_channels, n_times, n_classes).to(device)
    else:
        model = CNN_LSTM(n_channels, n_times, n_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"loss": [], "accuracy": [], "val_accuracy": []}
    for ep in range(args.epochs):
        loss, acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_acc, _, _, _ = eval_epoch(model, test_loader, device)
        history["loss"].append(loss)
        history["accuracy"].append(acc)
        history["val_accuracy"].append(val_acc)
        if (ep + 1) % 10 == 0:
            print(f"Epoch {ep+1} loss={loss:.4f} acc={acc:.3f} val_acc={val_acc:.3f}")

    _, y_true, y_pred, y_prob = eval_epoch(model, test_loader, device)
    m = compute_metrics(y_true, y_pred, y_prob=y_prob, n_classes=n_classes)
    print("Test:", m)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curves(history, save_path=results_dir / "plots" / "evaluation" / "learning_curves_deep.png")
    torch.save(model.state_dict(), results_dir / f"{args.model}_weights.pt")


if __name__ == "__main__":
    main()
