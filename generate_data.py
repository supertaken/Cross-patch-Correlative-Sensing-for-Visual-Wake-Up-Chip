"""Generate synthetic five-class silhouette datasets at multiple image scales."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


CLASS_NAMES = ("Standing", "Sitting", "Waving hand", "Bending down", "Falling")
SCALES = (8, 16, 32, 64, 128)


def _geometry(action: int, size: int):
    """Sample action geometry and raster stroke thicknesses."""
    if size <= 16:
        center_r = center_c = 0.5 * size
        scale = 0.55 * size
    else:
        center_r = np.random.uniform(0.2, 0.8) * size
        center_c = np.random.uniform(0.2, 0.8) * size
        scale = np.random.uniform(0.38, 0.62) * size

    head = np.random.uniform(0.12, 0.18) * scale
    torso = np.random.uniform(0.14, 0.22) * scale
    limb = np.random.uniform(0.06, 0.09) * scale

    def point(r, c):
        return center_r + r * scale, center_c + c * scale

    joints = {}
    if action in (0, 2):
        joints.update(
            head=point(-0.4, 0), neck=point(-0.25, 0), pelvis=point(0.1, 0),
            l_shoulder=point(-0.22, -0.18), r_shoulder=point(-0.22, 0.18),
            l_elbow=point(-0.02, -0.22), l_foot=point(0.5, -0.12),
            r_foot=point(0.5, 0.12),
        )
        if action == 0:
            joints["r_elbow"] = point(-0.02, 0.22)
        else:
            joints["r_hand"] = point(-0.55, 0.35)
        segments = [
            ("neck", "pelvis", torso), ("l_shoulder", "l_elbow", limb),
            ("l_shoulder", "r_shoulder", torso * 0.9),
            ("pelvis", "l_foot", limb * 1.2), ("pelvis", "r_foot", limb * 1.2),
            ("r_shoulder", "r_elbow" if action == 0 else "r_hand", limb),
        ]
    elif action == 1:
        joints.update(
            head=point(-0.2, -0.15), neck=point(-0.08, -0.12),
            pelvis=point(0.2, -0.1), l_shoulder=point(-0.06, -0.22),
            r_shoulder=point(-0.06, -0.02), knee=point(0.2, 0.25),
            foot=point(0.5, 0.25), l_elbow=point(0.08, -0.20),
            r_elbow=point(0.08, 0.05),
        )
        segments = [
            ("neck", "pelvis", torso), ("pelvis", "knee", limb * 1.4),
            ("knee", "foot", limb * 1.1), ("l_shoulder", "l_elbow", limb),
            ("r_shoulder", "r_elbow", limb),
        ]
    elif action == 3:
        joints.update(
            pelvis=point(0.1, 0.1), l_foot=point(0.5, -0.05),
            r_foot=point(0.5, 0.15), neck=point(-0.05, -0.2),
            head=point(-0.12, -0.3), l_shoulder=point(-0.08, -0.25),
            r_shoulder=point(-0.02, -0.15), l_hand=point(0.2, -0.28),
            r_hand=point(0.2, -0.12),
        )
        segments = [
            ("neck", "pelvis", torso * 1.1), ("pelvis", "l_foot", limb * 1.2),
            ("pelvis", "r_foot", limb * 1.2), ("l_shoulder", "l_hand", limb),
            ("r_shoulder", "r_hand", limb),
        ]
    elif action == 4:
        joints.update(
            head=point(0.35, -0.4), neck=point(0.35, -0.25),
            pelvis=point(0.36, 0.2), l_shoulder=point(0.29, -0.22),
            r_shoulder=point(0.41, -0.22), feet=point(0.36, 0.55),
        )
        segments = [
            ("neck", "pelvis", torso * 1.2), ("pelvis", "feet", limb * 1.3),
            ("l_shoulder", "r_shoulder", torso),
        ]
    else:
        raise ValueError(f"Unknown action label: {action}")

    return joints["head"], head, [(joints[a], joints[b], width) for a, b, width in segments]


def _distance_to_segment(rows, columns, start, end):
    ar, ac = start
    br, bc = end
    dr, dc = br - ar, bc - ac
    length_squared = dr**2 + dc**2
    if length_squared == 0:
        return np.sqrt((rows - ar) ** 2 + (columns - ac) ** 2)
    t = np.clip(((rows - ar) * dr + (columns - ac) * dc) / length_squared, 0.0, 1.0)
    return np.sqrt((rows - (ar + t * dr)) ** 2 + (columns - (ac + t * dc)) ** 2)


def generate_silhouette(action: int, size: int) -> np.ndarray:
    """Render one sample, then apply scale-dependent perturbations.

    Random draws use NumPy's global RNG for deterministic generation.
    Spatial rasterization is vectorized without changing the geometry or noise model.
    """
    if size not in SCALES:
        raise ValueError(f"Unsupported input size: {size}")
    head_center, head_radius, segments = _geometry(action, size)
    rows, columns = np.ogrid[:size, :size]
    mask = np.sqrt((rows - head_center[0]) ** 2 + (columns - head_center[1]) ** 2) <= head_radius
    for start, end, width in segments:
        mask |= _distance_to_segment(rows, columns, start, end) <= width
    canvas = mask.astype(np.float32)

    # The perturbation regime depends on the image size.
    if size <= 16:
        clutter_count, clutter_value, sigma, max_shift = 0, 0.0, 0.001, 0
    else:
        clutter_count = max(4, int(size * 0.2 * 1.3))
        clutter_value, sigma = 0.85, 0.05
        max_shift = max(1, int(size * 0.16))

    if max_shift > 0:
        shift_r = np.random.randint(-max_shift, max_shift + 1)
        shift_c = np.random.randint(-max_shift, max_shift + 1)
        shifted = np.zeros_like(canvas)
        r0, r1 = max(0, -shift_r), min(size, size - shift_r)
        c0, c1 = max(0, -shift_c), min(size, size - shift_c)
        shifted[r0 + shift_r:r1 + shift_r, c0 + shift_c:c1 + shift_c] = canvas[r0:r1, c0:c1]
    else:
        shifted = canvas.copy()

    result = shifted.copy()
    if clutter_count > 0:
        candidates = np.argwhere(shifted < 0.1)
        if len(candidates) > 0:
            spots = candidates[np.random.choice(len(candidates), min(clutter_count, len(candidates)), replace=False)]
            result[spots[:, 0], spots[:, 1]] = clutter_value

    noise = np.random.normal(0, sigma, canvas.shape)
    return np.clip(result + noise + 0.03, 0.0, 1.0).flatten()


def generate_dataset(size: int, samples_per_class: int = 100):
    """Return ordered, balanced samples and integer class labels."""
    samples = [generate_silhouette(action, size) for action in range(len(CLASS_NAMES))
               for _ in range(samples_per_class)]
    labels = np.repeat(np.arange(len(CLASS_NAMES), dtype=np.int64), samples_per_class)
    return np.asarray(samples, dtype=np.float32), labels


def plot_examples(examples, scales, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(scales), len(CLASS_NAMES), figsize=(10, 2 * len(scales)), squeeze=False)
    for i, size in enumerate(scales):
        for j, name in enumerate(CLASS_NAMES):
            ax = axes[i, j]
            ax.imshow(examples[i][j].reshape(size, size), cmap="YlGnBu", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(name, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{size} × {size}")
            for k in range(1, 4):
                ax.axhline(k * size / 4 - 0.5, color="crimson", linestyle="--", linewidth=0.5)
                ax.axvline(k * size / 4 - 0.5, color="crimson", linestyle="--", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data", help="Directory for newly generated dataset files.")
    parser.add_argument("--scales", nargs="+", type=int, choices=SCALES, default=list(SCALES))
    parser.add_argument("--samples-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.samples_per_class < 2 or len(set(args.scales)) != len(args.scales):
        parser.error("Use at least two samples per class and distinct input sizes.")

    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)

    # Draw the example grid first to make the sampling sequence deterministic.
    examples = [[generate_silhouette(label, size) for label in range(len(CLASS_NAMES))]
                for size in args.scales]
    plot_examples(examples, args.scales, output / "examples.png")

    metadata = {"seed": args.seed, "scales": args.scales, "samples_per_class": args.samples_per_class,
                "class_names": list(CLASS_NAMES), "datasets": {}}
    for size in args.scales:
        features, labels = generate_dataset(size, args.samples_per_class)
        filename = f"scale_{size}.npz"
        np.savez_compressed(output / filename, features=features, labels=labels)
        metadata["datasets"][str(size)] = {
            "file": filename, "samples": int(len(labels)),
            "features_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
            "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
        }
        print(f"Generated {size} × {size}: {len(labels)} samples", flush=True)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
