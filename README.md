# Cross-patch correlative sensing

This repository provides a software implementation for evaluating fully connected and cross-patch QKV classification models on synthetic optical input patterns at multiple spatial resolutions.

## Installation

Python 3.10 is recommended.

```bash
python -m pip install -r requirements.txt
```

## Usage

Generate the datasets:

```bash
python generate_data.py
```

Train and evaluate both models:

```bash
python train.py
```

The data-generation script creates `data/`, containing NumPy datasets, configuration metadata and example inputs. The training script reads these datasets and writes classification accuracy and figures to `results/`.

For a smaller test run:

```bash
python generate_data.py --scales 8 --samples-per-class 10 --output-dir demo_data
python train.py --data-dir demo_data --epochs 2 --threads 1 --output-dir demo_results
```

## Method

The default experiment generates 100 synthetic samples per class at each of five resolutions (8 × 8, 16 × 16, 32 × 32, 64 × 64 and 128 × 128). The five classes are standing, sitting, hand waving, bending down and falling. Input geometry and perturbations are sampled procedurally. The smaller inputs use centered silhouettes and low Gaussian noise, whereas larger inputs incorporate random position, body scale, spatial displacement, sparse clutter and Gaussian noise.


- **Fully connected model:** flattened pixels, a 64-unit hidden layer, ReLU and a five-class output.
- **Cross-patch QKV model:** centroid alignment, 16 spatial patches, row/column feature projection, positional embeddings, scaled dot-product attention, value aggregation and a classifier. This model evaluates the software-level spatial computing architecture inspired by cross-patch correlative sensing.

## Files

| File | Description |
| --- | --- |
| `generate_data.py` | Synthetic data generation |
| `train.py` | Model definitions, training, validation and accuracy plotting |
| `requirements.txt` | Python dependencies |
