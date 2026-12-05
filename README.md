# AttentiQ
## Does Attention Survive Quantization? Trustworthy Deepfake Detection at the Edge

**Institution:** Effat University  
**Department:** Computer Science  
**Course:** CS4085 — Deep Learning  
**Supervisor:** Dr. Naila Marir  
**Team:** AttentiQ

## Project overview

AttentiQ investigates whether attention-based deepfake detectors preserve detection performance and attention behavior after INT8 post-training static quantization (PTQ). The project evaluates the trade-off between detection quality and computational efficiency, including cross-dataset generalization.

This is a research prototype. It is not a clinical or forensic decision system and should not be treated as proof that an individual video is authentic or manipulated.

## Research questions

1. How do channel and combined channel-spatial attention compare with a ResNet-18 baseline for deepfake detection?
2. How does INT8 PTQ affect detection performance, model size, and CPU inference latency?
3. How similar are attention outputs before and after quantization, and how does attention difference relate to prediction changes?
4. How well do the evaluated models generalize from FaceForensics++ to Celeb-DF v2?

## Model configurations

| ID | Configuration | Role |
|---|---|---|
| M0 | ResNet-18, FP32 | Baseline |
| C1 | SE-ResNet-18, FP32 | Channel-attention control |
| M1 | ResNet-18 with CBAM, FP32 | Channel and spatial attention |
| INT8 variants | Static PTQ versions of M0, C1, and M1 | Quantization comparison |

The primary quantization method was FX graph-mode post-training static quantization using the x86 backend. Calibration used 1,024 training images. M2 refers to the quantized CBAM configuration in the project's milestone terminology; results are reported by architecture and precision to avoid ambiguity.

## Datasets and data handling

### FaceForensics++

FaceForensics++ was used for model development and the held-out test evaluation. The prepared face-crop dataset contains 9,982 valid images: 7,982 training, 1,000 validation, and 1,000 test images. The validation and test sets each contain 500 real and 500 fake images.

Preprocessing included sampling 10 frames per video, YuNet face detection with a 0.70 confidence threshold, selecting the largest detected face, square cropping with a 15% margin, resizing to 224 × 224, RGB conversion, and ImageNet normalization. Splits were source-group-aware with random seed 42.

### Celeb-DF v2

Celeb-DF v2 was used for external cross-dataset evaluation. The official test list contained 518 videos (178 real and 340 fake). Video predictions were obtained by averaging frame-level fake probabilities and applying a 0.5 threshold.

**Dataset files, videos, face crops, and private checkpoints are not included in this repository.** Users must obtain datasets from their official sources and comply with the applicable terms of use. FaceForensics++ is restricted to permitted research/educational use; consult its official terms before use.

## FaceForensics++ held-out test results

Metrics are percentages. Confusion matrices use `[[TN, FP], [FN, TP]]`.

| Model | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| M0 FP32 | 92.49 | 96.00 | 94.21 | 94.10 |
| M0 INT8 | 93.49 | 94.80 | 94.14 | 94.10 |
| C1 FP32 | 95.29 | 93.00 | 94.13 | 94.20 |
| C1 INT8 | 96.43 | 91.80 | 94.06 | 94.20 |
| M1 FP32 | 95.92 | 94.00 | 94.95 | 95.00 |
| M1 INT8 | 96.10 | 93.60 | 94.83 | 94.90 |

The M1 FP32 model achieved the highest accuracy and F1 on this test set. INT8 quantization produced small changes in these metrics; the effect differed by architecture and metric.

## Celeb-DF v2 external evaluation

Video-level metrics are percentages except AUC.

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| M0 FP32 | 70.46 | 74.29 | 84.12 | 78.90 | 0.7176 |
| M0 INT8 | 68.73 | 74.45 | 79.71 | 76.99 | 0.7076 |
| C1 FP32 | 62.93 | 81.90 | 55.88 | 66.43 | 0.7354 |
| C1 INT8 | 62.93 | 82.17 | 55.59 | 66.32 | 0.7259 |
| M1 FP32 | 56.56 | 77.51 | 47.65 | 59.02 | 0.6424 |
| M1 INT8 | 55.60 | 76.96 | 46.18 | 57.72 | 0.6438 |

External performance is lower and varies by architecture. M0 has the strongest external accuracy, recall, and F1 among these configurations, while C1 has the highest AUC. These results demonstrate a cross-dataset generalization gap and should not be interpreted as universal model performance.

## Attention fidelity

Attention fidelity was evaluated by comparing FP32 and INT8 attention outputs using cosine similarity, Pearson correlation, and mean absolute error (MAE). Prediction agreement was also measured on the 1,000-image FaceForensics++ test set.

| Model | Attention modules | Cosine similarity range | Pearson correlation range | MAE range |
|---|---:|---:|---:|---:|
| C1 | 8 | 0.999283–0.999996 | 0.988245–0.999827 | 0.001186–0.016123 |
| M1 | 16 | 0.998919–0.999990 | 0.981268–0.999461 | 0.001783–0.019076 |

Prediction agreement was 98.40% for C1 (984/1,000) and 98.90% for M1 (989/1,000). Attention error was higher on average for samples whose predictions changed. This is an association, not evidence that attention changes caused prediction changes.

## Computational efficiency

The reported measurements were collected on CPU using one thread; they are not edge-device benchmarks.

| Model | FP32 size | INT8 size | Batch-1 FP32 latency | Batch-1 INT8 latency | Speedup |
|---|---:|---:|---:|---:|---:|
| M0 | 42.71 MB | 10.79 MB | 91.131 ms | 30.030 ms | 3.03× |
| C1 | 43.07 MB | 10.94 MB | 115.962 ms | 47.959 ms | 2.42× |
| M1 | 43.06 MB | 10.96 MB | 108.801 ms | 59.968 ms | 1.81× |

INT8 reduced checkpoint size by approximately 74.5–74.8% in these measurements. Latency depends on hardware, software versions, thread settings, and batch size; reproduce measurements on the target deployment device before making edge-performance claims.

## Method summary

- Backbone: ResNet-18 with ImageNet-pretrained initialization.
- Attention: SE channel attention and CBAM channel-spatial attention.
- Training: AdamW, learning rate 1e-4, five epochs for the reported model runs.
- Labels: real = 0, fake = 1.
- Input: 3 × 224 × 224 RGB images with ImageNet normalization.
- Quantization: FX graph-mode static PTQ, x86 backend, calibrated on 1,024 training images.
- Detection metrics: accuracy, precision, recall, F1, and AUC where reported.
- Attention metrics: cosine similarity, Pearson correlation, MAE, and prediction agreement.
- Efficiency metrics: checkpoint size and CPU latency.

## Repository structure

```text
AttentiQ/
├── data/                 # Download/preparation utilities; no dataset payloads
├── docs/                 # Project documentation
├── notebooks/            # Research notebooks (when included)
├── results/
│   ├── figures/          # Safe aggregate plots/diagrams only
│   └── metrics/          # Safe aggregate result tables only
├── src/
│   ├── preprocessing/
│   ├── models/
│   ├── training/
│   └── evaluation/
├── README.md
└── .gitignore
```

## Reproducibility and limitations

This repository should contain source code, configuration, documentation, and aggregate results only. Dataset files and private model checkpoints are excluded. The current public repository snapshot may not contain every training, model, quantization, and evaluation implementation used in the experiments; do not assume full end-to-end reproducibility until those source files and their dependencies are added.

The experiments use a limited dataset setup and a specific evaluation protocol. External generalization is imperfect. CPU latency is not a substitute for benchmarking on an actual edge device. Attention similarity metrics measure numerical similarity of attention outputs; they do not, by themselves, establish that the model's explanations are faithful or causally responsible for predictions.

## Team

- Kamar Bdair
- Layan Ziyadah
- Faisal Shamsi
- Sedra Al-Jundi

**Supervisor:** Dr. Naila Marir  
**Institution:** Effat University
