# AttentiQ

## Does Attention Survive Quantization? AttentiQ and Attention Reliability in INT8 Deepfake Detectors

**Institution:** Effat College of Engineering  
**Supervisor:** Dr. Naila Marir  
**Authors:** Kamar Bdair, Layan Ziyadah, Faisal Shamsi, Sedra Al-Jundi

---

## Project Overview

AttentiQ asks whether attention modules in a deepfake detector keep their behavior after INT8 post-training static quantization (PTQ). It compares a plain ResNet-18, an SE-ResNet-18 control and a CBAM-ResNet-18 in FP32 and INT8, with three training seeds each, on FaceForensics++ and, externally, on Celeb-DF v2.

This is a research prototype. It is not a forensic decision system, and it does not prove that an individual video is real or manipulated.

**Short answer (what the numbers support):**

- CBAM was **not** the best detector. On FaceForensics++ the SE control (C1) had the highest mean accuracy, and on Celeb-DF v2 the CBAM model (M1) was the weakest.
- On Celeb-DF v2 every model scored **below the always-fake baseline** (65.6%, 340 of 518 videos) in accuracy. Balanced accuracy and AUC show only weak discrimination.
- INT8 PTQ changed FaceForensics++ accuracy by at most 0.30 points and cut single-thread CPU latency by 55 to 63% in one timing session. On Celeb-DF it lowered accuracy for M0 and C1 by 1.4 to 2.9 points.
- INT8 keeps image-specific attention (compared with a different-image control). Grad-CAM regions matter to the models, but the CBAM spatial map of M1 is only a weak indicator of what M1 relies on.
- Attention similarity does not show that an explanation is correct.

## Model Naming

| ID | Configuration | Role |
|---|---|---|
| M0 | ResNet-18, FP32 | Baseline |
| C1 | SE-ResNet-18, FP32 | Channel-attention control |
| M1 | CBAM-ResNet-18, FP32 | Channel and spatial attention |
| M0-INT8, C1-INT8, M1-INT8 | INT8 PTQ versions of M0, C1 and M1 | Quantization comparison |

The earlier name "M2" for the quantized CBAM model is retired; use "M1-INT8". C1 is not a channel-only ablation of CBAM.

INT8 models use PyTorch FX graph-mode static PTQ (x86 backend) with 1,024 balanced training crops (512 real, 512 fake, seed 2026) as calibration. No quantization-aware training is part of the reported results.

## Data

**FaceForensics++ (Deepfakes, c23).** 1,000 videos (500 original, 500 Deepfakes), 10 frames each. YuNet face detection (confidence 0.70, largest face, 15% margin, 224x224); faces found in 9,982 of 10,000 frames. Source-group-aware split (250 groups, seed 42): 7,982 training, 1,000 validation and 1,000 test crops (500 real and 500 fake in the test set, 100 videos).

**Celeb-DF v2 (external only).** 518 test videos (340 fake, 178 real), 5,177 frames (9 to 10 per video); video score is the mean frame fake probability with threshold 0.5. Three frames in three real videos had no detected face.

Dataset files, videos, face crops and trained checkpoints are **not** included in this repository. Obtain the data from the official sources and follow their terms of use. FaceForensics++ is restricted to non-commercial research.

## Training and Evaluation Protocol

AdamW, learning rate 1e-4, cross-entropy loss, batch size 32, five epochs, ImageNet-pretrained ResNet-18, best validation checkpoint. Seeds 123, 456 and 789 on the fixed split. Results are mean ± sample SD (n−1) over the three seeds. Intervals are 95% video-level cluster-bootstrap intervals (1,000 resamples, seed 2026). PyTorch 2.14.1.

INT8 outputs depend on the CPU: models quantized on an Intel Xeon (earlier session) and rebuilt on an AMD EPYC (final session) differ in 3 to 10 of 1,000 decisions per model. On one machine the rebuild is deterministic. **All INT8 numbers below are from the AMD EPYC rebuild.**

## Results

### FaceForensics++ test (1,000 crops, mean ± SD, 3 seeds)

| Model | Accuracy FP32 | Precision | Recall | F1 | AUC | Accuracy INT8 |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 94.43 ± 1.81 | 94.98 ± 4.17 | 94.00 ± 1.78 | 94.43 ± 1.67 | 0.9877 ± 0.0085 | 94.13 ± 1.68 |
| C1 | 96.30 ± 1.31 | 96.57 ± 0.47 | 96.00 ± 2.23 | 96.28 ± 1.35 | 0.9944 ± 0.0024 | 96.07 ± 0.90 |
| M1 | 95.17 ± 0.15 | 95.77 ± 1.22 | 94.53 ± 1.01 | 95.14 ± 0.10 | 0.9880 ± 0.0030 | 94.87 ± 0.47 |

Precision, recall, F1 and AUC are FP32 only. The earlier Intel Xeon INT8 build gave 94.23, 96.10 and 94.87% accuracy.

### CPU latency (batch 1, one thread, single session, AMD EPYC 7B12)

| Model | FP32 (ms) | INT8 (ms) | Reduction | Speed-up |
|---|---:|---:|---:|---:|
| M0 | 81.42 ± 1.28 | 30.17 ± 0.11 | 62.94 ± 0.45% | 2.70x |
| C1 | 82.37 ± 0.37 | 32.73 ± 0.25 | 60.26 ± 0.14% | 2.52x |
| M1 | 84.87 ± 1.46 | 37.91 ± 0.06 | 55.32 ± 0.70% | 2.24x |

All 18 models were timed in one shared Colab session; background activity was logged but not controlled (CPU steal time mean 0.08%, maximum 0.71%). These are not edge-device measurements and are not comparable with the earlier Xeon timings.

### Celeb-DF v2 (518 videos, video level, mean ± SD, 3 seeds)

| Model | Accuracy % [95% CI] | Balanced accuracy % | AUC |
|---|---|---:|---:|
| M0 FP32 | 58.94 ± 4.89 [55.34, 62.36] | 63.06 ± 1.99 | 0.697 ± 0.017 |
| M0 INT8 | 56.05 ± 6.30 [52.64, 59.46] | 61.79 ± 2.04 | 0.686 ± 0.017 |
| C1 FP32 | 57.98 ± 3.67 [54.76, 61.26] | 63.08 ± 3.85 | 0.692 ± 0.040 |
| C1 INT8 | 56.56 ± 6.10 [53.09, 59.97] | 61.83 ± 4.82 | 0.672 ± 0.044 |
| M1 FP32 | 53.15 ± 7.79 [49.87, 56.56] | 56.02 ± 3.48 | 0.596 ± 0.043 |
| M1 INT8 | 52.57 ± 8.64 [49.35, 55.98] | 55.57 ± 4.48 | 0.597 ± 0.043 |
| Always fake | 65.64 | 50.0 | 0.500 |
| Always real | 34.36 | 50.0 | 0.500 |

M1 − M0 (FP32): accuracy −5.79 points [−8.49, −3.15], balanced accuracy −7.04 [−9.53, −4.31], AUC −0.101 [−0.129, −0.071]. C1 − M0 is not different. INT8 − FP32: M0 accuracy −2.90 [−4.25, −1.54], C1 −1.42 [−2.77, −0.13], M1 no detectable change (−0.58 [−1.67, +0.51]).

### Attention similarity (1,000 FF++ test crops, 3-seed means; Pearson / top-20% IoU)

| Map | FP32 vs INT8, same image | Different image (control) | FP32 seed vs seed |
|---|---|---|---|
| M1 spatial | 0.988 / 0.831 | 0.659 / 0.346 | 0.219 / 0.192 |
| M1 channel | 0.998 / 0.913 | 0.921 / 0.746 | 0.010 / 0.098 |
| C1 SE | 0.998 / 0.947 | 0.923 / 0.830 | −0.032 / 0.109 |
| Grad-CAM M0 | 0.980 / 0.918 | 0.790 / 0.575 | 0.882 / 0.685 |
| Grad-CAM C1 | 0.978 / 0.923 | 0.796 / 0.574 | 0.903 / 0.735 |
| Grad-CAM M1 | 0.983 / 0.934 | 0.846 / 0.637 | 0.831 / 0.594 |

Cosine similarity is saturated (0.98 to 0.998 even for different images, against 0.9998 to 1.0000 for FP32 vs INT8) and is not used as evidence. Seed-to-seed values for channel and SE gates are not meaningful because channels are not aligned across independently trained networks. The expected ordering "different image < different seed < FP32 vs INT8" does not hold in general.

### Region-removal test (top 20% of pixels replaced by a Gaussian blur; confidence drop of the predicted class)

| Map (model) | Attended | Random | Least attended | Attended − random [95% CI] |
|---|---:|---:|---:|---|
| Grad-CAM (M0) | 0.481 | 0.122 | 0.012 | 0.359 [0.292, 0.429] |
| Grad-CAM (C1) | 0.454 | 0.153 | −0.009 | 0.301 [0.231, 0.375] |
| Grad-CAM (M1) | 0.488 | 0.134 | 0.008 | 0.354 [0.285, 0.424] |
| CBAM spatial, last block (M1) | 0.230 | 0.134 | 0.010 | 0.096 [0.071, 0.122] |
| CBAM spatial, mean of 8 (M1) | 0.422 | 0.134 | 0.015 | 0.288 [0.226, 0.348] |

FP32, 3-seed mean, 100 videos. INT8 models give nearly the same pattern (attended − random: 0.356, 0.291, 0.337, 0.105, 0.287). Random smooth regions alone lower confidence by 0.12 to 0.15, so the blur itself matters. The families are reported separately: Grad-CAM and CBAM spatial attention are different explanation methods. This test measures whether a region matters to the model, not whether an explanation is correct.

## Limitations

- Attention similarity and region-removal scores do not prove explanation correctness. FP32 and INT8 share weights up to rounding, so high similarity is expected.
- CBAM was not the best model and its own spatial map is a weak indicator of what M1 uses.
- Detection outside FaceForensics++ Deepfakes is poor; on Celeb-DF all models are below the always-fake accuracy of 65.6%.
- Latency comes from a shared cloud CPU with uncontrolled background activity; no edge hardware was measured.
- INT8 results depend on the CPU used for quantization.
- Three seeds; the FaceForensics++ test set has 100 videos. Intervals describe these checkpoints.
- No quantization-aware training is reported. Cross-manipulation and c40 evaluations from an earlier phase were not repeated with the rebuilt INT8 models and are not reported.
- The original single-run Celeb-DF figures and the "Verified_Checkpoints" came from checkpoints with an unrecorded training seed; every tensor differs from the retrained seed-123 models. They are superseded and appear only in the supplementary material.

## Earlier Results in This Repository

The files under `results/` and the three notebooks in `notebooks/` come from earlier milestones (single-run Celeb-DF table, one-model latency from a different CPU, an exploratory quantization-aware-training run, cosine and MAE attention tables). **They are superseded by the numbers above and by the paper.** The final experiment outputs (Jobs A to E) are stored outside this repository in the project's Google Drive folder `AttentiQ_Milestone2/Final_Jobs_2026-12-17/` (JobA_CelebDF, JobB_Latency, JobC_DifferentImage, JobD_Deletion, JobE_VerifiedCheckpoints) together with the job code and `AttentiQ_Final_Results_Report.md`.

## Repository Structure

```text
AttentiQ/
├── data/            (no dataset files)
├── docs/
├── notebooks/       (earlier milestone notebooks)
├── results/         (earlier milestone results, superseded)
├── src/
│   ├── models/
│   ├── preprocessing/
│   ├── training/
│   └── evaluation/
├── README.md
└── requirements.txt
```

## Reproducibility

Reproducing the experiments requires the datasets, the training recipe above and the software environment (PyTorch 2.14.1, timm). Because INT8 outputs depend on the CPU, exact INT8 numbers may differ on other hardware.

## Acknowledgment and AI Use

Claude (Anthropic) assisted with running notebooks, recomputing statistics, analysis and drafting; ChatGPT and Claude assisted with the original notebook code. The authors reviewed the results and are responsible for the content.

**Supervisor:** Dr. Naila Marir  
**Institution:** Effat College of Engineering

## FP32 vs INT8 attention examples (paper Fig. 3)

The figure shows five FaceForensics++ test crops for M1 (seed 123): the most confident correct real and fake crops, the crop with the largest FP32-INT8 probability shift, and one wrong prediction of each class (cases chosen by fixed rules, listed in `figure_cases/fig_fp32_vs_int8_cases.csv`). Rows are the crop, the CBAM spatial map of the last block and Grad-CAM, each for FP32 and INT8. It illustrates one model and one seed and is not additional evidence. The maps were drawn from the saved Job C maps; no model was run for it.
