# Retinal OCT Classification on Kermany OCT2017

Course project: classifying retinal OCT scans into 4 classes (CNV, DME, DRUSEN, NORMAL). I compared a HOG + linear SVM baseline with 12 neural networks in PyTorch, and also tried a small architecture of my own on top of ConvNeXt-Tiny.

![Workflow](outputs/figures/fig00_project_workflow.png)

## Why the numbers here are lower than in most papers

Before training anything I went through the official OCT2017 archive and found two problems:

- The official train and test folders share patients. 566 of the 633 test patients also appear in train, 595 test images are byte-identical copies of train images, and 225 duplicated images have different labels in different folders.
- 512×512 images only show up in DME and NORMAL, and never in the test set. A gradient boosting model that only sees image size and brightness gets 0.667 F1 on DME, which drops to about 0.01 once those images are removed. So a CNN can partly learn "512×512 means DME" instead of looking at the retina.

So I rebuilt the splits so that no patient, exact duplicate or near-duplicate (pHash) appears in more than one split: 43,010 train / 7,610 val / the official 1,000 test images. Model selection uses class-balanced macro-F1 on validation images that are not 512×512 (`val_non512` below). The test set was evaluated once, at the end.

## Results

Same setup for all neural models: 224×224 input, AdamW, cosine LR, mixed precision, class-weighted cross-entropy (`configs/base.json`). "3 seeds" rows are mean ± std.

| Model | Type | Params | val_non512 F1 | Test F1 | Test AUC | Latency (RTX 4070) |
|---|---|---:|---:|---:|---:|---:|
| HOG + Linear SVM | Classical | 7K | 0.6079 | 0.7304 | 0.9573 | 2.5 ms (CPU) |
| Scratch-DWCNN (tuned, 3 seeds) | From scratch | 1.02M | 0.9029 ± 0.0023 | 0.9930 ± 0.0010 | 1.000 | 2.9 ms |
| Scratch-ResCNN | From scratch | 2.80M | 0.8912 | 0.9880 | 0.9988 | 3.3 ms |
| MobileNetV3-Large | Transfer | 4.21M | 0.8769 | 0.9860 | 0.9995 | 6.2 ms |
| EfficientNet-B0 (15 / 25 ep) | Transfer | 4.01M | 0.8801 / 0.8900 | 0.9729 / 0.9860 | 0.9984 / 0.9989 | 8.0 / 8.7 ms |
| DenseNet-121 | Transfer | 6.96M | 0.8641 | 0.9870 | 0.9991 | 15.2 ms |
| Inception-v3 | Transfer | 21.79M | 0.8815 | 0.9740 | 0.9979 | 11.3 ms |
| Xception41 | Transfer | 24.93M | 0.8825 | 0.9840 | 0.9987 | 7.2 ms |
| ResNet-50 | Transfer | 23.52M | 0.8909 | 0.9870 | 0.9997 | 5.4 ms |
| ConvNeXt-Tiny (default / tuned, 3 seeds) | Transfer | 27.82M | 0.9034 / 0.9032 ± 0.0130 | 0.9950 / 0.9857 ± 0.0076 | 1.000 / 0.999 | 7.3 / 6.9 ms |
| Swin-Tiny (tuned, 3 seeds) | Transformer | 27.52M | 0.8939 ± 0.0020 | 0.9870 ± 0.0026 | 1.000 | 11.8 ms |
| RetinaLayer-Net v2 (mine, 3 seeds) | Custom | 28.91M | 0.9082 ± 0.0080 | 0.9853 ± 0.0086 | 0.999 | 8.9 ms |
| Ensemble: v2 + Swin + Scratch-DWCNN (seed 42) | Ensemble | 57.5M | 0.9153 | 0.9980 | 0.9999 | 23.9 ms |

Over 3 seeds the ensemble gets 0.9220 ± 0.0067 on validation and 0.9957 ± 0.0025 on test. All 47 runs (with kappa, MCC, per-seed results and ablations) are in [`results.csv`](results.csv).

## Notes

- The test set is basically saturated: almost every model lands between 0.97 and 0.998, while validation is still spread out (0.86–0.92). That's why I compare models on validation.
- The 1M-parameter from-scratch CNN ended up in the same group as the 28M-parameter pretrained models. I didn't expect that.
- My own model (RetinaLayer-Net) adds multi-scale feature fusion and horizontal/vertical strip attention for retinal layers. It had the best single-model validation score, but on the test set it was not significantly better than plain ConvNeXt-Tiny (McNemar p = 0.549). It also misses more urgent CNV/DME cases on validation than tuned ConvNeXt-Tiny (6.75% vs 3.12%), so I wouldn't call it an improvement. I also tried a domain-adversarial branch to remove the 512×512 signal. It didn't help, so I left it out of the final model.
- To check how much the leak matters, I trained ResNet-50 once on the leaky split and once on the clean one. On the 234 test patients that are not in train, both got 233/234. On 512 test images that have an exact copy in the leaky train set, the leaky model got 511/512 and the clean one got 502/512 (McNemar p = 0.0039).
- EfficientNet-B3 kept blowing up during fine-tuning (val loss > 2000) because of BatchNorm statistics, even after trying `--drop-last`, `--freeze-bn` and fp32. I left it out and added Xception41 instead. The logs are in `outputs/metrics/efficientnet_b3_bn_retrain_log.json`.
- Temperature scaling cut calibration error (ECE) a lot: 0.1075 → 0.0224 for the ensemble and 0.1515 → 0.0459 for v2. In the Grad-CAM maps, v2 puts a bit more attention than expected on the white padding left by image rotation (4.67% of the heatmap on 2.77% of the area). ConvNeXt doesn't do this.

![RetinaLayer-Net](outputs/figures/fig00b_retinalayer_cdann_arch.png)

## Setup

The raw images (5.8 GB) are not in the repo. `src/prepare_data.py` downloads the official archive from Mendeley (DOI 10.17632/rscbjbr9sj.2, CC BY 4.0), checks its SHA256 and builds a cache:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0
pip install -r requirements.txt
python src/prepare_data.py --dest Dataset --build-cache
```

Expected SHA256 of `OCT2017.tar.gz`: `F82F9C7FCF4C2F6BB393FD185D8DDF620BD8C0272F7DC559F0C3C3055D7B8C68`

## Trained model and prediction

The checkpoint (~110 MB) is too large for git, so it's attached to the [v1.0.0 release](../../releases/tag/v1.0.0). Put it at `outputs/checkpoints/best_final_model.pt`.

SHA256: `4B1264520D874CED6F7F3F8A04FB4C8DD080DCE611C142177936E9E8D8DF9ABD`

Prediction runs on CPU and doesn't need the dataset:

```bash
python predict.py path/to/image.jpeg --checkpoint outputs/checkpoints/best_final_model.pt --device cpu
python predict.py path/to/image.jpeg --checkpoint outputs/checkpoints/best_final_model.pt --device cpu --json
```

## Reproducing

The splits in `splits/` and the shared settings in `configs/base.json` are fixed. The main steps:

```bash
# data audit and splits
python src/data_audit.py --data-root Dataset/OCT2017 --phash-threshold 4
python src/make_splits.py
python src/audit_shortcuts.py

# baseline, training, hyperparameter search
python src/baseline_hog_svm.py
python src/train.py --model convnext_tiny --config configs/base.json --cache-dir Dataset/cache --resume
python src/optuna_search.py --model retinalayer_cdann --backbone convnext_tiny --n-trials 20 --cache-dir Dataset/cache
python src/train_original.py --version v2_msfpf_rlsa --backbone convnext_tiny --seed 42 --lr 0.0001928 --weight-decay 0.0006405 --dropout 0.10 --label-smoothing 0.12 --tuned yes --cache-dir Dataset/cache

# ensemble, test evaluation, explainability, robustness
python src/hybrid_ensemble.py --members orig_convnext_tiny_v2_msfpf_rlsa_seed42 tuned_swin_tiny_seed42 tuned_scratch_dwcnn_seed42
python src/evaluate_test.py --best-original-run orig_convnext_tiny_v2_msfpf_rlsa_seed42 --best-transfer-run tuned_convnext_tiny_seed42
python src/xai_analysis.py --original-ckpt outputs/checkpoints/orig_convnext_tiny_v2_msfpf_rlsa_seed42/best_model.pt --best-transfer-ckpt outputs/checkpoints/tuned_convnext_tiny_seed42/best_model.pt
python src/xai_border_and_10errors.py
python src/challenging_tasks.py --original-ckpt outputs/checkpoints/orig_convnext_tiny_v2_msfpf_rlsa_seed42/best_model.pt --best-transfer-ckpt outputs/checkpoints/tuned_convnext_tiny_seed42/best_model.pt --original-val-npz outputs/metrics/orig_convnext_tiny_v2_msfpf_rlsa_seed42/val_outputs.npz --best-transfer-val-npz outputs/metrics/tuned_convnext_tiny_seed42/val_outputs.npz
```

The notebook `notebooks/Retina_OCT_EndToEnd_Pipeline.ipynb` walks through the whole thing and shows the results without retraining.

## Disclaimer

This was done for a course, for learning and research. The models were not tested on data from other clinics or scanners. Don't use them for diagnosis.
