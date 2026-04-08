# Grokking in Time-Series Physiological Signals

This repository contains the code, experiments, and manuscript drafts for our research into the "grokking" phenomenon (delayed generalization) within continuous, 1D time-series data. 

While grokking has been extensively studied in toy algorithmic datasets and small image domains, its behavior in noisy, real-world physiological signals remains under-explored. 

## Project Overview

We use a ResNet-50 1D architecture as our baseline, adapting the methodology from a highly-cited paper on physiological signal classification:
* **Baseline Paper:** [ECG data dependency for atrial fibrillation detection based on residual networks](https://www.nature.com/articles/s41598-021-97308-1)

The authors of the baseline paper noted high internal accuracy (98-99%) but catastrophic overfitting on external datasets (53-92%). Our goal is to replicate this architecture and force the model into the grokking regime—training well past the point of zero training loss with high weight decay—to observe if the model eventually discovers generalizing circuitry.

## Core Hypotheses

Our primary focus is evaluating how input noise impacts the grokking phase change. We test the following three hypotheses by injecting custom Gaussian noise into the signal during training:

* **Hypothesis A (Noise prevents grokking):** Noise obfuscates the underlying signal; the model remains stuck in pure memorization and fails to generalize.
* **Hypothesis B (Noise delays grokking):** The model successfully learns the underlying structural patterns, but the noise significantly delays the grokking phase change compared to clean data.
* **Hypothesis C (Noise improves generalization):** Noise acts as a robust regularizer, forcing the network to ignore exact numerical patterns, ultimately leading to a smaller generalization gap and more stable grokking.

## Repository Structure

Our workspace is designed for a "Kaggle-first" compute workflow and streamlined paper drafting.

```text
groking-ecg-signals/
├── src/                          # Core source code modules
│   ├── __init__.py
│   ├── model.py                  # PyTorch ResNet50_1D & GaussianNoise layer
│   └── utils.py                  # PyTorch Datasets and DataLoader pipelines
├── notebooks/                    # Jupyter notebooks for execution
│   ├── kaggle_validation.ipynb   # Lightweight script for pipeline verification
│   └── main_training.ipynb       # Multi-thousand epoch runs for grokking
├── paper/                        # Manuscript and publication assets
│   ├── paper_figures/            # High-resolution output plots for the paper
│   ├── draft.pdf                 # Compiled manuscript preview
│   ├── mai.tex                   # LaTeX source code for the paper
│   └── references.bib            # Citation database
├── results/                      # Output logs and artifacts
│   ├── plots/                    # Grokking curves (Train vs Test over time)
│   ├── metrics/                  # CSV files tracking loss, accuracy, weight norms
│   └── weights/                  # Saved .pt model checkpoints
├── .gitignore                    # Prevents upload of massive weights and LaTeX junk
├── README.md                     # Project documentation
└── requirements.txt              # Python environment dependencies