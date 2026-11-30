"""Train and compare fully connected and cross-patch QKV classifiers."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


class PixelwiseFC(nn.Module):
    """Fully connected baseline with a 64-unit ReLU hidden layer."""

    def __init__(self, size: int):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(size * size, 64), nn.ReLU(), nn.Linear(64, 5))

    def forward(self, x):
        return self.network(x)


class CrossPatchQKV(nn.Module):
    """Patch-feature encoder, scaled dot-product attention and classifier.

    This is the multiscale software network, which includes preprocessing,
    a trainable positional embedding, softmax and a residual connection.
    """

    def __init__(self, size: int):
        super().__init__()
        if size % 4 != 0:
            raise ValueError("The image side length must be divisible by four.")
        self.size = size
        self.patch_size = size // 4
        self.patch_encoder = nn.Linear(8, 16)
        self.pos_embedding = nn.Parameter(torch.randn(1, 16, 16) * 0.02)
        self.W_Q = nn.Parameter(torch.randn(16, 16) * 0.1)
        self.W_K = nn.Parameter(torch.randn(16, 16) * 0.1)
        self.W_V = nn.Parameter(torch.randn(16, 16) * 0.1)
        self.classifier = nn.Sequential(
            nn.Linear(16 * 16, 32), nn.LayerNorm(32), nn.ReLU(), nn.Linear(32, 5)
        )

    def forward(self, x):
        batch_size = x.size(0)
        x_img = x.view(batch_size, self.size, self.size)

        # Align the intensity-weighted centroid using bilinear sampling.
        r_grid = torch.arange(self.size, dtype=torch.float32, device=x.device).view(1, self.size, 1)
        c_grid = torch.arange(self.size, dtype=torch.float32, device=x.device).view(1, 1, self.size)
        total_mass = x_img.sum(dim=(1, 2), keepdim=True) + 1e-6
        centroid_r = (x_img * r_grid).sum(dim=(1, 2), keepdim=True) / total_mass
        centroid_c = (x_img * c_grid).sum(dim=(1, 2), keepdim=True) / total_mass
        shift_r = (centroid_r.squeeze(-1).squeeze(-1) - (self.size / 2)) / (self.size / 2)
        shift_c = (centroid_c.squeeze(-1).squeeze(-1) - (self.size / 2)) / (self.size / 2)
        theta = torch.zeros(batch_size, 2, 3, device=x.device)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = shift_c
        theta[:, 1, 2] = shift_r
        grid = F.affine_grid(theta, x_img.unsqueeze(1).size(), align_corners=False)
        x_centered = F.grid_sample(x_img.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros",
                                   align_corners=False).squeeze(1)

        # Sixteen spatial patches, represented by pooled row and column sums.
        patch_size = self.patch_size
        tokens = []
        for r in range(4):
            for c in range(4):
                patch = x_centered[:, r * patch_size:(r + 1) * patch_size,
                                   c * patch_size:(c + 1) * patch_size]
                row_sums = patch.sum(dim=2)
                col_sums = patch.sum(dim=1)
                row_sums = (row_sums - row_sums.mean(dim=-1, keepdim=True)) / (row_sums.std(dim=-1, keepdim=True) + 1e-4)
                col_sums = (col_sums - col_sums.mean(dim=-1, keepdim=True)) / (col_sums.std(dim=-1, keepdim=True) + 1e-4)
                row_pooled = F.adaptive_avg_pool1d(row_sums, 4)
                col_pooled = F.adaptive_avg_pool1d(col_sums, 4)
                feature_1d = torch.cat([row_pooled, col_pooled], dim=-1)
                tokens.append(self.patch_encoder(feature_1d).unsqueeze(1))

        x_tokens = torch.cat(tokens, dim=1) + self.pos_embedding.repeat(batch_size, 1, 1)
        q = torch.bmm(x_tokens, self.W_Q.unsqueeze(0).repeat(batch_size, 1, 1))
        k = torch.bmm(x_tokens, self.W_K.unsqueeze(0).repeat(batch_size, 1, 1))
        v = torch.bmm(x_tokens, self.W_V.unsqueeze(0).repeat(batch_size, 1, 1))
        scores = torch.bmm(q, k.transpose(1, 2)) / 4.0
        attention = torch.softmax(scores, dim=-1)
        context = torch.bmm(attention, v)
        x_tokens = x_tokens + context
        return self.classifier(x_tokens.view(batch_size, -1))


def evaluate(fc, qkv, loader):
    fc.eval()
    qkv.eval()
    correct_fc = correct_qkv = total = 0
    with torch.no_grad():
        for samples, labels in loader:
            correct_fc += (fc(samples).argmax(dim=1) == labels).sum().item()
            correct_qkv += (qkv(samples).argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct_fc / total, 100.0 * correct_qkv / total


def load_dataset(data_dir, metadata, size):
    item = metadata["datasets"][str(size)]
    with np.load(data_dir / item["file"], allow_pickle=False) as dataset:
        features = dataset["features"]
        labels = dataset["labels"]
    if features.shape != (len(labels), size * size):
        raise ValueError(f"Invalid feature dimensions at input size {size}.")
    if features.dtype != np.float32 or labels.dtype != np.int64:
        raise ValueError(f"Unexpected array types at input size {size}.")
    if hashlib.sha256(features.tobytes()).hexdigest() != item["features_sha256"]:
        raise ValueError(f"Feature checksum mismatch at input size {size}.")
    if hashlib.sha256(labels.tobytes()).hexdigest() != item["labels_sha256"]:
        raise ValueError(f"Label checksum mismatch at input size {size}.")
    if not np.array_equal(np.bincount(labels, minlength=5), np.full(5, metadata["samples_per_class"])):
        raise ValueError(f"The five classes are not balanced at input size {size}.")
    return torch.tensor(features, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


def write_curves(path, records):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scale", "epoch", "model", "accuracy_percent"])
        writer.writeheader()
        writer.writerows(records)


def plot_accuracy(records, scales, epochs, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = {(r["scale"], r["epoch"], r["model"]): r["accuracy_percent"] for r in records}
    x, y = np.meshgrid(epochs, np.arange(len(scales)))
    fig = plt.figure(figsize=(10.8, 4.4))
    for i, (model, title, cmap) in enumerate([
        ("fc", "Fully connected baseline", "Blues"),
        ("qkv", "Cross-patch QKV model", "YlOrRd"),
    ], start=1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        z = np.array([[values[s, e, model] for e in epochs] for s in scales])
        if len(scales) > 1 and len(epochs) > 1:
            ax.plot_surface(x, y, z, cmap=cmap, vmin=0, vmax=100,
                            linewidth=0.25, edgecolor=(0.5, 0.5, 0.5, 0.2), alpha=0.95)
        else:
            ax.scatter(x.ravel(), y.ravel(), z.ravel(), c=z.ravel(), cmap=cmap, vmin=0, vmax=100)
        ax.set_title(title, pad=12)
        ax.set_xlabel("Training epoch")
        tick_indices = np.linspace(0, len(epochs) - 1, min(5, len(epochs))).round().astype(int)
        ax.set_xticks([epochs[j] for j in tick_indices])
        ax.set_ylabel("Array size")
        ax.set_yticks(range(len(scales)), [f"{s}×{s}" for s in scales])
        ax.set_zlim(0, 100)
        ax.view_init(elev=23, azim=-128)
    fig.text(0.018, 0.50, "Accuracy (%)", rotation=90, ha="center", va="center")
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.08, top=0.88, wspace=0.15)
    fig.savefig(output / "accuracy.png", dpi=300)
    fig.savefig(output / "accuracy.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None, help="Defaults to the dataset-generation seed.")
    args = parser.parse_args()
    if args.epochs < 0 or args.threads < 1:
        parser.error("Epochs must be nonnegative and threads must be positive.")

    data_dir = Path(args.data_dir)
    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    scales = metadata["scales"]
    if not scales or len(set(scales)) != len(scales) or any(s not in (8, 16, 32, 64, 128) for s in scales):
        raise ValueError("Invalid input sizes in dataset metadata.")

    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(metadata["seed"] if args.seed is None else args.seed)

    criterion = nn.CrossEntropyLoss()
    records = []
    for size in scales:
        features, labels = load_dataset(data_dir, metadata, size)
        n_train = int(len(labels) * 0.8)
        indices = torch.randperm(len(labels))
        train_idx, val_idx = indices[:n_train], indices[n_train:]
        train_loader = DataLoader(TensorDataset(features[train_idx], labels[train_idx]), batch_size=16, shuffle=True)
        val_loader = DataLoader(TensorDataset(features[val_idx], labels[val_idx]), batch_size=16, shuffle=False)

        fc = PixelwiseFC(size)
        qkv = CrossPatchQKV(size)
        optimizer_fc = torch.optim.Adam(fc.parameters(), lr=0.003)
        optimizer_qkv = torch.optim.Adam(qkv.parameters(), lr=0.003)

        for epoch in range(args.epochs + 1):
            if epoch > 0:
                fc.train()
                qkv.train()
                for samples, targets in train_loader:
                    # Both networks use the same samples, labels and mini-batch order.
                    optimizer_fc.zero_grad()
                    loss_fc = criterion(fc(samples), targets)
                    loss_fc.backward()
                    optimizer_fc.step()

                    optimizer_qkv.zero_grad()
                    loss_qkv = criterion(qkv(samples), targets)
                    loss_qkv.backward()
                    optimizer_qkv.step()

            fc_acc, qkv_acc = evaluate(fc, qkv, val_loader)
            records.extend([
                {"scale": size, "epoch": epoch, "model": "fc", "accuracy_percent": fc_acc},
                {"scale": size, "epoch": epoch, "model": "qkv", "accuracy_percent": qkv_acc},
            ])
            print(f"{size:3d} × {size:<3d} | epoch {epoch:02d}/{args.epochs:02d} | "
                  f"FC {fc_acc:6.1f}% | QKV {qkv_acc:6.1f}%", flush=True)
        write_curves(output / "accuracy.csv", records)

    plot_accuracy(records, scales, list(range(args.epochs + 1)), output)


if __name__ == "__main__":
    main()
