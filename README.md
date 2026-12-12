# AttentiQ
## Does Attention Survive Quantization? Trustworthy Deepfake Detection at the Edge

**Institution:** Effat University  
**Department:** Computer Science  
**Course:** CS4085 — Deep Learning  
**Supervisor:** Dr. Naila Marir  
**Team:** AttentiQ

---

## Project Overview

AttentiQ investigates whether attention-based deepfake detection models preserve detection performance and attention behavior after INT8 post-training static quantization (PTQ).

The project evaluates the trade-off between detection quality and computational efficiency, with particular attention to attention-map fidelity, prediction agreement, CPU inference latency, and cross-dataset generalization.

This is a research prototype. It is not a clinical or forensic decision system and should not be treated as proof that an individual video is authentic or manipulated.

## Research Questions

1. How do channel and combined channel-spatial attention compare with a ResNet-18 baseline for deepfake detection?
2. How does INT8 PTQ affect detection performance, model size, and CPU inference latency?
3. How similar are attention outputs before and after quantization, and how does attention difference relate to prediction changes?
4. How well do the evaluated models generalize from FaceForensics++ to Celeb-DF v2?

## Model Configurations

| ID | Configuration | Role |
|---|---|---|
| M0 | ResNet-18, FP32 | Baseline |
| C1 | SE-ResNet-18, FP32 | Channel-attention control |
| M1 | ResNet-18 with CBAM, FP32 | Channel and spatial attention |
| INT8 variants | Static PTQ versions of M0, C1, and M1 | Quantization comparison |

The primary quantization method was FX graph-mode post-training static quantization using the x86 backend. Calibration used 1,024 training images.

M2 refers to the quantized CBAM configuration in the project's milestone terminology. Results are reported by architecture and precision to avoid ambiguity.

## Datasets and Data Handling

### FaceForensics++

FaceForensics++ was used for model development and held-out test evaluation.

The prepared face-crop dataset contains 9,982 valid images:

| Split | Images |
|---|---:|
| Training | 7,982 |
| Validation | 1,000 |
| Test | 1,000 |
| **Total** | **9,982** |

The validation and test sets each contain 500 real and 500 fake images.

Preprocessing included:

- Sampling 10 frames per video.
- YuNet face detection with a 0.70 confidence threshold.
- Selecting the largest detected face.
- Square cropping with a 15% margin.
- Resizing to 224 × 224.
- RGB conversion.
- ImageNet normalization.

Splits were source-group-aware with random seed 42.

### Celeb-DF v2

Celeb-DF v2 was used for external cross-dataset evaluation.

The official test list contained 518 videos:

- 178 real videos.
- 340 fake videos.

Video predictions were obtained by averaging frame-level fake probabilities and applying a 0.5 threshold.

**Dataset files, videos, face crops, and private checkpoints are not included in this repository.** Users must obtain datasets from their official sources and comply with the applicable terms of use. FaceForensics++ is restricted to permitted research and educational use; consult its official terms before use.

## FaceForensics++ Three-Seed Evaluation

The FP32 models were evaluated using three random seeds: 123, 456, and 789.

Results are reported as mean ± sample standard deviation across the three seeds. Metrics are percentages.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| M0 FP32 | 94.43 ± 1.81 | 94.98 ± 4.17 | 94.00 ± 1.78 | 94.43 ± 1.67 |
| C1 FP32 | 96.30 ± 1.31 | 96.57 ± 0.47 | 96.00 ± 2.23 | 96.28 ± 1.35 |
| M1 FP32 | 95.17 ± 0.15 | 95.77 ± 1.22 | 94.53 ± 1.01 | 95.14 ± 0.10 |

C1 achieved the highest mean accuracy and F1-score across the three seeds. M1 showed the lowest variability in accuracy and F1, indicating more consistent results across the evaluated runs.

### M1 INT8 PTQ Evaluation

M1 was also evaluated after INT8 post-training static quantization across the same three seeds.

| Seed | Accuracy | Precision | Recall | F1 | Checkpoint Size |
|---|---:|---:|---:|---:|---:|
| 123 | 94.40 | 93.87 | 95.00 | 94.43 | 11.02 MB |
| 456 | 95.30 | 96.70 | 93.80 | 95.23 | 11.02 MB |
| 789 | 94.60 | 95.70 | 93.40 | 94.53 | 11.02 MB |
| **Mean ± SD** | **94.77 ± 0.46** | **95.42 ± 1.42** | **94.07 ± 0.80** | **94.73 ± 0.40** | **11.02 MB** |

The mean accuracy difference between M1 FP32 and M1 INT8 was -0.40 percentage points. The accuracy change across the three seeds was -0.60, 0.00, and -0.60 percentage points, respectively.

These results indicate that M1 retained similar detection performance after quantization under the evaluated test conditions.

## M1 Quantization-Aware Training (QAT)

An exploratory QAT experiment was conducted using M1 (ResNet-18 with CBAM), initialized from the trained FP32 checkpoint for seed 123.

The experiment used FX graph-mode quantization-aware training with the x86 backend. Training was performed on CPU for five epochs. The final epoch checkpoint was converted to an INT8 model for evaluation.

### Converted INT8 QAT Results

| Metric | M1 QAT INT8 |
|---|---:|
| Seed | 123 |
| Accuracy | 94.40% |
| Precision | 97.84% |
| Recall | 90.80% |
| F1-score | 94.19% |
| Model checkpoint size | 10.97 MB |
| CPU latency | 50.378 ± 0.343 ms |

Confusion matrix:

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| Actual Real | 490 | 10 |
| Actual Fake | 46 | 454 |

### QAT Training History

| Epoch | Training Loss | Validation Loss | Validation Accuracy |
|---|---:|---:|---:|
| 1 | 0.02519 | 0.15313 | 95.00% |
| 2 | 0.02363 | 0.12308 | 96.00% |
| 3 | 0.01434 | 0.17768 | 95.20% |
| 4 | 0.01382 | 0.19033 | 94.20% |
| 5 | 0.01585 | 0.10998 | 96.60% |

### Interpretation and Limitations

This experiment is exploratory and uses only one random seed (123). Due to computational and time constraints associated with CPU-based QAT training, the experiment could not be extended to the remaining seeds (456 and 789). Therefore, the results do not establish that QAT is generally better or worse than PTQ.

For context, the three-seed M1 INT8 PTQ experiment achieved 94.77 ± 0.46% accuracy and 94.73 ± 0.40% F1. The single-seed QAT result should not be treated as a statistically equivalent comparison.

The QAT validation procedure did not disable observers before validation. Consequently, observer statistics may have incorporated validation images. This is a methodological limitation and should be considered when interpreting the result.

QAT CPU latency was measured using 10 warm-up iterations and three rounds of 50 measurements. This differs from the PTQ benchmark protocol of 20 warm-up iterations and five rounds of 100 measurements. Latency values are therefore descriptive and are not a strictly controlled head-to-head comparison.

The converted QAT checkpoint is stored separately from the PTQ checkpoints. The checkpoint itself is not included in this repository.

## Celeb-DF v2 External Evaluation

The following results are from the earlier external cross-dataset evaluation. Video-level metrics are percentages except AUC.

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| M0 FP32 | 70.46 | 74.29 | 84.12 | 78.90 | 0.7176 |
| M0 INT8 | 68.73 | 74.45 | 79.71 | 76.99 | 0.7076 |
| C1 FP32 | 62.93 | 81.90 | 55.88 | 66.43 | 0.7354 |
| C1 INT8 | 62.93 | 82.17 | 55.59 | 66.32 | 0.7259 |
| M1 FP32 | 56.56 | 77.51 | 47.65 | 59.02 | 0.6424 |
| M1 INT8 | 55.60 | 76.96 | 46.18 | 57.72 | 0.6438 |

External performance is lower and varies by architecture. M0 achieved the strongest external accuracy, recall, and F1 among these configurations, while C1 achieved the highest AUC.

These results demonstrate a cross-dataset generalization gap. Performance on FaceForensics++ should not be interpreted as universal deepfake detection performance.

## Attention Fidelity

Attention fidelity was evaluated by comparing FP32 and INT8 attention outputs using:

- Mean Absolute Error (MAE).
- Cosine similarity.
- Pearson correlation.

Prediction agreement was also measured on the 1,000-image FaceForensics++ test set.

The three-seed attention experiment evaluated M1 across eight CBAM blocks, each containing channel and spatial attention modules, for a total of 16 attention modules.

### Attention Similarity Results

The following values represent averages across three seeds and the evaluated attention modules.

| Metric | Channel Attention | Spatial Attention |
|---|---:|---:|
| Mean MAE | 0.004654 | 0.003790 |
| Mean Cosine Similarity | 0.999864 | 0.999886 |
| Mean Pearson Correlation | 0.998296 | 0.990064 |

The results show high numerical similarity between FP32 and INT8 attention outputs. Spatial attention showed slightly higher cosine similarity and lower MAE, while channel attention showed higher Pearson correlation.

The largest MAE was consistently observed in the final block's channel attention.

### Prediction Agreement

| Seed | Prediction Agreement |
|---|---:|
| 123 | 99.20% |
| 456 | 99.20% |
| 789 | 98.80% |
| **Mean** | **99.07%** |

Prediction agreement was calculated by comparing FP32 and INT8 predictions over the same test images.

These measurements indicate that most predictions remained unchanged after quantization. Attention similarity metrics measure numerical similarity; they do not independently establish explanation faithfulness or prove that attention changes cause prediction changes.

## Computational Efficiency

The validated three-seed latency experiment evaluated M1 using CPU inference.

Measurements were collected under the following conditions:

- CPU backend: x86.
- CPU threads: 1.
- Batch size: 1.
- Five measurement rounds.
- 100 measurements per round.
- 20 warm-up iterations per model per round.
- Alternating measurement order between FP32 and INT8.

### M1 CPU Latency Results

| Seed | FP32 Median Latency | INT8 Median Latency | Speedup | Latency Reduction |
|---|---:|---:|---:|---:|
| 123 | 63.5254 ms | 45.0428 ms | 1.41× | 29.09% |
| 456 | 72.6844 ms | 41.8849 ms | 1.74× | 42.37% |
| 789 | 63.2348 ms | 42.7160 ms | 1.48× | 32.45% |
| **Mean** | **66.4815 ms** | **43.2146 ms** | **1.54×** | **34.64%** |

Across the three seeds, INT8 reduced mean CPU latency by approximately 34.64%, with an average speedup of approximately 1.54×.

These are CPU measurements, not edge-device benchmarks. Actual performance depends on hardware, software versions, thread configuration, and batch size. Measurements should be repeated on the intended deployment device before making edge-performance claims.

## Experimental Figures

The following figures summarize the main experimental findings across model performance, INT8 quantization, attention fidelity, and CPU inference efficiency.

### Figure 1. FP32 Model Performance Comparison

Comparison of M0, C1, and M1 across accuracy, precision, recall, and F1-score. Values represent the mean across three random seeds.

![FP32 Model Comparison](results/milestone3/figures/01_FP32_Model_Comparison.png)

### Figure 2. M1 FP32 vs INT8 Performance

Comparison of M1 performance before and after INT8 post-training quantization (PTQ), using the mean results across three seeds.

![M1 FP32 vs INT8](results/milestone3/figures/02_M1_FP32_vs_INT8.png)

### Figure 3. Attention Fidelity After Quantization

Comparison of attention behavior between FP32 and INT8 M1, including prediction agreement, channel-attention similarity, and spatial-attention similarity.

![Attention Fidelity](results/milestone3/figures/03_Attention_Fidelity.png)

### Figure 4. M1 CPU Inference Latency

Comparison of FP32 and INT8 median CPU inference latency at batch size 1. INT8 achieved a mean latency reduction of 34.64% across three seeds.

![CPU Latency](results/milestone3/figures/04_CPU_Latency.png)

## Method Summary

| Component | Description |
|---|---|
| Backbone | ResNet-18 with ImageNet-pretrained initialization |
| Attention | SE channel attention and CBAM channel-spatial attention across the evaluated model variants |
| Training optimizer | AdamW |
| Learning rate | 1e-4 |
| Training duration | Five epochs for the reported model runs |
| Labels | Real = 0, Fake = 1 |
| Input | 3 × 224 × 224 RGB images |
| Normalization | ImageNet normalization |
| Quantization | FX graph-mode static post-training quantization (PTQ) |
| Quantization backend | x86 |
| Calibration | Training-set calibration subset for static PTQ |
| Detection metrics | Accuracy, precision, recall, F1-score, and AUC where reported |
| Attention metrics | Cosine similarity, Pearson correlation, mean absolute error (MAE), and prediction agreement |
| Efficiency metrics | Checkpoint size and CPU inference latency |

## Repository Structure

```text
AttentiQ/
├── data/
├── docs/
├── notebooks/
│   ├── AttentiQ_Milestone_2.ipynb
│   ├── AttentiQ_Milestone3_Experiments.ipynb
│   └── AttentiQ_Three_Seed_Experiments.ipynb
├── results/
│   └── milestone3/
│       ├── figures/
│       └── metrics/
├── src/
│   ├── models/
│   │   └── resnet18.py
│   ├── preprocessing/
│   │   └── dataset.py
│   ├── training/
│   │   └── train.py
│   └── evaluation/
│       └── metrics.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Reproducibility and Limitations

This repository contains the project source code, experimental notebooks, documentation, and aggregate results used in the AttentiQ experiments.

The FaceForensics++ dataset and private trained model checkpoints are excluded because of storage and dataset-distribution constraints.

The notebooks document the experimental procedures and reported results. Reproducing the experiments requires access to the dataset, the corresponding model checkpoints or training procedures, and the specified software environment.

### Experimental limitations

- Evaluation was conducted using a specific FaceForensics++ dataset configuration.
- External generalization to Celeb-DF v2 remains limited.
- Three random seeds provide a more reliable estimate than a single run but do not establish universal performance.
- CPU latency measurements do not replace benchmarking on actual edge hardware.
- Attention similarity measures numerical similarity, not explanation faithfulness or causal responsibility.
- INT8 results depend on the model, calibration procedure, backend, and software environment.

Results should be interpreted within the scope of the reported experimental setup.

## Team

- Kamar Bdair
- Layan Ziyadah
- Faisal Shamsi
- Sedra Al-Jundi

**Supervisor:** Dr. Naila Marir  
**Institution:** Effat University
