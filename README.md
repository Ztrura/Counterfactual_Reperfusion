# Counterfactual Deep Learning for Individualized Reperfusion Benefit Estimation from Routine Stroke Imaging

This is the official code implementation of the model proposed in the manuscript: "**Counterfactual Deep Learning for Individualized Reperfusion Benefit Estimation from Routine Stroke Imaging**".

## 📖 Overview

We introduce a counterfactual deep learning framework based on a Multi-Task Multimodal Segmentation Network to estimate individualized reperfusion benefit directly from routine acute stroke imaging. By jointly modeling imaging features and patient-specific clinical metadata, the framework:

- **Counterfactual Outcome Prediction:** Predicts individualized final infarct outcomes under both **Successful Reperfusion (SR)** and **Unsuccessful Reperfusion (UR)** scenarios.
- **Individualized Benefit Estimation:** Quantifies the patient-specific treatment benefit by contrasting counterfactual predictions across reperfusion states.

## 🧩 Requirements

The framework was tested on Linux with the following core environment:

- Python 3.10.18
- PyTorch 2.6.0 + CUDA 12.4
- torchvision 0.21.0 + CUDA 12.4
- NumPy 1.26.4

See [requirements.txt](requirements.txt) for the full reference environment. You can use your existing environment and manage dependencies independently.

## 🚀 Installation

In your chosen Python environment, replace the original nnU-Net v2 package with this editable installation:

```bash
python -m pip uninstall -y nnunetv2
python -m pip install --no-deps -e .

python -c "from nnunetv2.architectures.unet_multimodalv2 import PlainConvUNet_MultiModalv2_dec_7; print('architecture import OK')"
```

The distribution replaces `nnunetv2`, retaining the standard `nnUNetv2_*` commands.

Configure nnU-Net paths:

```bash
export nnUNet_raw=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export nnUNet_results=/path/to/nnUNet_results
```

## 📁 Data Preparation

Experiments in our paper were conducted on private clinical stroke cohorts. Please ensure your data is properly preprocessed and organized before training. See [Data Preparation](docs/data_preparation.md) for the complete data contract and a directory example.

## ⚙️ Configuration and Training

The following example uses dataset ID `3` and the `3d_fullres` configuration. Use the actual `Dataset003_*` name under your `nnUNet_preprocessed` directory when locating the plans file.

Generate plans from your own dataset:

```bash
nnUNetv2_extract_fingerprint -d 3 --verify_dataset_integrity
nnUNetv2_plan_experiment -d 3 -c 3d_fullres
```

Apply the plan override (See [`nnUNetPlans_reference.json`](../configs/nnUNetPlans_reference.json) for the reference plan):

```bash
python scripts/configure_plans.py \
    --plans "$nnUNet_preprocessed/Dataset003/nnUNetPlans.json" \
    --in-place

nnUNetv2_preprocess -d 3 -c 3d_fullres -np 4
```

Start training:

```bash
CUDA_VISIBLE_DEVICES=0 nnUNetv2_train 3 3d_fullres all -seed <SEED> -select_modal
```

If data-loading workers crash during training, try reducing `nnUNet_n_proc_DA` (e.g., to `2`):

```Shell
nnUNet_n_proc_DA=2 CUDA_VISIBLE_DEVICES=0 nnUNetv2_train 3 3d_fullres all -seed <SEED> -select_modal
```

## 📊 Inference

Separate held-out test sets are reserved for independent evaluation.

```bash
CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict \
    -i "$nnUNet_raw/Dataset003/imagesTs" \
    -o "$nnUNet_results/Dataset003/ct_predictions" \
    -d 3 -c 3d_fullres -f all -select_modal --save_probabilities
  
CUDA_VISIBLE_DEVICES=1 nnUNetv2_predict \
    -i "$nnUNet_raw/Dataset003/mr_imagesTs" \
    -o "$nnUNet_results/Dataset003/dwi_predictions" \
    -d 3 -c 3d_fullres -f all -select_modal --save_probabilities
```

## 📝 Citation and Acknowledgements

If you find this code or our paper useful for your research, please star 🌟 this repository and cite our work (when BibTeX is available).

This project builds on [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) and [dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures). The fork retains the nnU-Net Python package name and command-line entry points.
