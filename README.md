# 2D vs 3D nnU-Net on MSD Hippocampus

**Author:** Yousif Al-Qaysi, Baghdad, Iraq · <Teamng2023@Gmail.com>  
Research interest: small-lesion detection in 3D medical image segmentation.

A controlled comparison of nnU-Net's `2d` and `3d_fullres` configurations on the Medical Segmentation Decathlon Hippocampus task (anterior and posterior hippocampus in 3D MRI), with 5-fold cross-validation so that every case is evaluated once and the difference can be compared with fold-to-fold variation.

This follows my 2D polyp-segmentation project ([kvasir-unet-ablation](https://github.com/YOOYQQ/kvasir-unet-ablation)) as a first step into 3D segmentation.

## Results

Dice, mean ± sample SD over the 5 cross-validation folds (52 validation cases per fold, 260 cases in total).

| Configuration | Anterior | Posterior | Mean |
|---|---|---|---|
| `2d` | 0.8835 ± 0.0032 | 0.8653 ± 0.0032 | 0.8744 ± 0.0031 |
| `3d_fullres` | **0.8965 ± 0.0033** | **0.8801 ± 0.0030** | **0.8883 ± 0.0031** |

- `3d_fullres` was better in all 5 folds. The per-fold difference in mean Dice ranged from 0.012 to 0.018 (mean 0.014), about four times the fold-to-fold SD of either configuration.
- Per case, `3d_fullres` scored higher on 206 of 260 cases (median difference 0.012; Wilcoxon signed-rank test, p = 4.6e-26).
- The gain is similar for both structures (+0.013 anterior, +0.015 posterior). The posterior hippocampus is harder for both configurations.
- Severe failures halved: 10 cases had mean Dice below 0.80 with `2d`, 5 with `3d_fullres`.
- `2d` was better on 54 cases, by at most 0.03 Dice.

Full numbers: [`results/fold_results.csv`](results/fold_results.csv) (one row per configuration and fold) and [`results/per_case_2d_vs_3d.csv`](results/per_case_2d_vs_3d.csv) (one row per case, sorted by the difference).

## Experiment design

| | |
|---|---|
| Dataset | MSD Task04 Hippocampus: 260 labelled 3D MRI volumes; labels 0 background, 1 anterior, 2 posterior |
| Framework | nnU-Net v2, default plans (`nnUNetPlans`) |
| Configurations | `2d` and `3d_fullres`; nnU-Net created no `3d_lowres` plan because the images are small |
| Training | `nnUNetTrainer_250epochs` (250 epochs of 250 iterations), each fold trained from scratch |
| Evaluation | 5-fold cross-validation with nnU-Net's automatic `splits_final.json`; both configurations use the same folds |
| Metric | Dice per structure on each validation case in 3D, from nnU-Net's `summary.json`; the `2d` model predicts slice by slice and is evaluated on the reassembled volume |
| Hardware | One RTX 2070 Super (8 GB). A `3d_fullres` epoch took about 22 s |

The plans differ mainly in the convolution. Both have 4 stages with 32 → 256 features, InstanceNorm and LeakyReLU, 1 mm isotropic spacing and z-score normalization:

| | `2d` | `3d_fullres` |
|---|---|---|
| Patch size | 56 × 40 | 40 × 56 × 40 |
| Median image size | 50 × 35 | 36 × 50 × 35 |
| Batch size | 366 | 9 |
| `batch_dice` | True | False |

The 3D patch covers almost the whole median volume, so the `3d_fullres` model sees the full hippocampus at once, while the `2d` model sees one slice.

The 250-epoch schedule appears sufficient: in the fold 0 `3d_fullres` run the validation pseudo-Dice levelled off at around epoch 120, and validation loss stayed flat to the end.

## Limitations

- **Not a strict single-factor comparison.** nnU-Net sets batch size and `batch_dice` per configuration, so they differ along with the 2D/3D convolution. The comparison is between the two configurations as nnU-Net plans them.
- **One training run per fold.** Folds vary the training and validation data; no fold was repeated with another seed.
- **Cross-validation scores, no separate test set.** The MSD test images have no public labels.
- **Shorter training than the nnU-Net default** (250 instead of 1000 epochs). Absolute Dice may be slightly lower than published nnU-Net results; both configurations were trained identically.
- The per-case Wilcoxon test treats the 260 cases as independent paired observations and ignores that they come from five different models per configuration.

## Next steps

- Look at the cases where `2d` beat `3d_fullres` and the cases below 0.80 Dice, to see whether failures share a cause (structure size, image quality, boundary between the two labels).
- Lesion-level or surface-distance metrics (e.g. HD95) in addition to Dice.
- A dataset with small lesions in 3D. Done as a separate project: [liver-small-tumours-nnunet](https://github.com/YOOYQQ/liver-small-tumours-nnunet) compares `3d_lowres` and `3d_fullres` on MSD Liver tumours with lesion-level evaluation by tumour size (5 folds, 853 tumours). At equal VRAM, full resolution detects 71% vs 43% of tumours under 10 mm, at the cost of more false positives and 8.7× slower inference.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── compare_2d_3d.py              # reads the 10 summary.json files, prints the tables, writes results/
└── results/
    ├── fold_results.csv          # Dice per configuration and fold
    └── per_case_2d_vs_3d.csv     # mean Dice per case, 2d vs 3d_fullres
```

The data, preprocessed files and trained models stay in the nnU-Net folders and are not part of this repository.

## Usage

1. Install PyTorch (CUDA build from pytorch.org), then:

   ```bash
   pip install -r requirements.txt
   ```

2. Set the nnU-Net folders (PowerShell example; `setx` makes them permanent for new terminals):

   ```powershell
   setx nnUNet_raw "D:\nnUNet\nnUNet_raw"
   setx nnUNet_preprocessed "D:\nnUNet\nnUNet_preprocessed"
   setx nnUNet_results "D:\nnUNet\nnUNet_results"
   ```

3. Download `Task04_Hippocampus.tar` from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/), extract it, remove any macOS `._*` files, and convert it:

   ```bash
   nnUNetv2_convert_MSD_dataset -i D:\nnUNet\downloads\Task04_Hippocampus
   nnUNetv2_plan_and_preprocess -d 4 --verify_dataset_integrity
   ```

4. Train both configurations on all 5 folds:

   ```powershell
   foreach ($f in 0..4) {
       nnUNetv2_train 4 3d_fullres $f -tr nnUNetTrainer_250epochs
       nnUNetv2_train 4 2d $f -tr nnUNetTrainer_250epochs
   }
   ```

5. Compare (the results path is a constant at the top of the script):

   ```bash
   python compare_2d_3d.py
   ```

## Citation

nnU-Net:

> F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, K. H. Maier-Hein. *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nature Methods 18, 203–211 (2021).

Dataset:

> M. Antonelli et al. *The Medical Segmentation Decathlon.* Nature Communications 13, 4128 (2022).
