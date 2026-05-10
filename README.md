# LPIPS Enhancement for AdvSecureNet

## Overview

This enhancement extends AdvSecureNet by integrating **LPIPS (Learned Perceptual Image Patch Similarity)** for perceptual similarity evaluation of adversarial examples.

The enhancement adds:
- LPIPS-based similarity evaluation
- FGSM epsilon sweep testing
- Configurable LPIPS backbones (`alex`, `vgg`, `squeeze`)
- Modular reusable similarity component

---

# Base Project Setup

## Install the Project

```bash
pip install -e .
```

## Install LPIPS Dependency

```bash
pip install lpips
```

---

# Running the Original FGSM Attack

Run the following command:

```bash
advsecurenet attack fgsm -c ./fgsm.yml
```

Visual output images can be found inside the:

```text
attack/
```

folder in the project root directory.

---

# If `fgsm.yml` Does Not Exist

Generate the configuration file using:

```bash
advsecurenet utils configs get -c fgsm_attack_config.yml -o ./fgsm.yml --save
```

Then run:

```bash
advsecurenet attack fgsm -c ./fgsm.yml
```

---

# LPIPS Enhancement

## Install LPIPS

```bash
pip install lpips
```

---

# Running the LPIPS Evaluation

Navigate to the project root directory (the folder containing `test_lpips.py`):

```bash
cd advsecurenet-main
```

Run:

```bash
python test_lpips.py
```

---

# Expected Console Output

Example output:

```text
Epsilon 0.01 -> LPIPS score: ...
Epsilon 0.05 -> LPIPS score: ...
Epsilon 0.10 -> LPIPS score: ...
Epsilon 0.30 -> LPIPS score: ...
```

Actual sample output from testing:

```text
Epsilon 0.01 -> LPIPS score: 0.0008
Epsilon 0.05 -> LPIPS score: 0.0226
Epsilon 0.10 -> LPIPS score: 0.0776
Epsilon 0.30 -> LPIPS score: 0.2730
```

---

# Optional Execution Parameters

You can customize execution using:

```bash
python test_lpips.py --batch-size 64 --device cuda --lpips-net vgg
```

---

# Parameters Supported

| Parameter | Description |
|---|---|
| `--epsilons` | FGSM epsilon values |
| `--batch-size` | Number of images processed |
| `--seed` | Random seed |
| `--device` | `cpu` or `cuda` |
| `--lpips-net` | LPIPS backbone (`alex`, `vgg`, `squeeze`) |

---

# Files Added in the Enhancement

Three new/modified files were added.

## 1. `lpips_similarity.py`

Location:

```text
advsecurenet-main/advsecurenet/metrics/similarity/lpips_similarity.py
```

Main enhancement file containing:
- LPIPS metric implementation
- Mean LPIPS computation
- Per-image LPIPS computation
- Summary reporting utilities

Contains 100+ lines of code.

---

## 2. `__init__.py`

Location:

```text
advsecurenet-main/advsecurenet/metrics/similarity/__init__.py
```

Exports the `LPIPSSimilarity` module for package-level imports.

---

## 3. `test_lpips.py`

Location:

```text
advsecurenet-main/test_lpips.py
```

Main execution script used for:
- FGSM epsilon sweeps
- Adversarial example generation
- LPIPS evaluation
- Console result reporting

---

# Main Enhancement File

The primary enhancement implementation is:

```text
lpips_similarity.py
```

This file provides the reusable LPIPS similarity evaluation component integrated into the framework.

---

# Example Usage Flow

## Step 1 — Install

```bash
pip install -e .
pip install lpips
```

## Step 2 — Generate Config (if needed)

```bash
advsecurenet utils configs get -c fgsm_attack_config.yml -o ./fgsm.yml --save
```

## Step 3 — Run FGSM Attack

```bash
advsecurenet attack fgsm -c ./fgsm.yml
```

## Step 4 — Run LPIPS Evaluation

```bash
python test_lpips.py
```

---

# Purpose of the Enhancement

This enhancement improves adversarial evaluation by adding:
- perceptual similarity analysis,
- feature-space image comparison,
- epsilon-based perceptual benchmarking,
- and research-oriented robustness evaluation.

Unlike PSNR and SSIM, LPIPS better aligns with human visual perception by using deep neural feature representations.

---

# Sample Interpretation of Results

| Epsilon | LPIPS Score | Interpretation |
|---|---|---|
| 0.01 | 0.0008 | Nearly identical images |
| 0.05 | 0.0226 | Barely perceptible perturbation |
| 0.10 | 0.0776 | Slightly visible perturbation |
| 0.30 | 0.2730 | Clearly visible distortion |

The results show that perceptual distortion increases consistently with FGSM perturbation strength.
