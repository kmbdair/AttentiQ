# AttentiQ

### Does Attention Survive Quantization?
**Trustworthy Deepfake Detection at the Edge**

**University:** Effat University
**College:** College of Engineering
**Department:** Computer Science
**Course:** CS4085 — Deep Learning
**Supervisor:** Dr. Naila Marir
**Team:** AttentiQ

## Project Overview

AttentiQ investigates whether attention mechanisms remain effective when deep learning models are compressed using INT8 quantization.

The project focuses on trustworthy and computationally efficient deepfake detection for resource-constrained devices.

Rather than measuring only detection accuracy and inference speed, AttentiQ also investigates attention fidelity: whether quantization changes the visual regions a detector focuses on.

## Research Questions

1. Does CBAM improve deepfake detection compared with the ResNet-18 baseline and the channel-only SE attention control?
2. How does INT8 quantization affect detection performance, model size, and inference latency?
3. To what extent does INT8 quantization change channel and spatial attention distributions, and how are these changes associated with prediction differences?
4. Does the use of attention mechanisms affect cross-dataset generalization in deepfake detection?

## Experimental Models

| ID | Architecture | Purpose |
|---|---|---|
| M0 | ResNet-18 (FP32) | Baseline |
| C1 | SE-ResNet-18 (FP32) | Channel-attention control |
| M1 | ResNet-18 + CBAM (FP32) | Combined channel and spatial attention |
| M2 | M1 with post-training static INT8 quantization | Quantization and efficiency evaluation |
| M3 | ResNet-18 + QF-CBAM with QAT INT8 | Stretch goal |

M0, C1, M1, and M2 constitute the core experimental comparison. M3 is an optional extension.

## Datasets

**Primary dataset: FaceForensics++ (FF++)**

The current dataset contains:

- 500 original videos.
- 500 manipulated videos generated using the Deepfakes method.
- c23 compression level.
- 1,000 videos in total.

**External evaluation dataset: Celeb-DF v2**

Planned for cross-dataset generalization evaluation.

**Fallback dataset:** DFDC Preview, if access to Celeb-DF v2 is unavailable.

Dataset files are not distributed through this repository.

## Dataset Preparation

Dataset preparation and initial preprocessing have been completed for the current FF++ subset.

The preparation pipeline includes:

- Video metadata extraction and analysis.
- Exact duplicate checking using SHA-256 hashing.
- Near-duplicate screening using perceptual hashing.
- Visual review of candidate near-duplicate pairs.
- Source-group-aware train, validation, and test splitting.
- Face detection and extraction using OpenCV YuNet.
- Face cropping and resizing to 224 × 224 pixels.
- Integrity verification of the extracted face crops.

### Dataset Splitting

The dataset was divided using an 80:10:10 ratio and a fixed random seed of 42.

| Split | Source Groups | Videos |
|---|---:|---:|
| Training | 200 | 800 |
| Validation | 25 | 100 |
| Testing | 25 | 100 |
| **Total** | **250** | **1,000** |

Splitting was performed at the source-group level to prevent related original and manipulated videos from appearing in different subsets.

### Face Extraction Results

- Frames attempted: 10,000.
- Successfully detected faces: 9,982.
- Face detection rate: 99.82%.
- Failed detections: 18.
- Missing crop files: 0.
- Invalid images or dimensions: 0.

All extracted face crops were resized to 224 × 224 pixels. Failed detections were recorded in the extraction metadata rather than replaced with artificial samples.

## Evaluation Metrics

### Detection Performance

- AUC
- F1-score
- Accuracy
- Precision
- Recall

### Computational Efficiency

- Model size
- Parameter count
- Multiply-accumulate operations (MACs)
- Peak memory usage
- CPU and edge-device inference latency

### Attention Fidelity

- Attention-map cosine similarity
- Top-20% attention-region intersection over union (IoU)
- Prediction-flip rate
- Grad-CAM visualizations

## Experimental Pipeline

1. Prepare and preprocess the FaceForensics++ dataset.
2. Train the ResNet-18 baseline and attention-based models.
3. Apply post-training static INT8 quantization to M1.
4. Compare detection performance and computational efficiency.
5. Analyze attention distributions before and after quantization.
6. Evaluate cross-dataset generalization using an external dataset.
7. Benchmark inference on edge hardware when available.
8. Investigate quantization-friendly attention as an optional extension.

## Tools and Technologies

- Python
- PyTorch
- torchvision
- OpenCV
- NumPy and Pandas
- Google Colab
- VS Code
- Git and GitHub
- ONNX Runtime / PyTorch quantization tools

## Repository Structure

```text
AttentiQ-code/
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── docs/
├── notebooks/
├── results/
│   ├── figures/
│   └── metrics/
├── src/
│   ├── preprocessing/
│   ├── models/
│   ├── training/
│   └── evaluation/
├── README.md
└── .gitignore
```

Dataset files, generated face crops, and model checkpoints are excluded from GitHub.

## Team Members

- Kamar Bdair
- Layan Ziyadah
- Faisal Shamsi
- Sedra Aljundi

**Supervisor:** Dr. Naila Marir

## Project Status

**Completed:**
- Research proposal and literature review.
- Initial FaceForensics++ dataset acquisition.
- Video metadata analysis.
- Exact and near-duplicate screening.
- Source-group-aware dataset splitting.
- Face detection and extraction.
- Face-crop integrity audit.

**Remaining:**
- Model implementation and training.
- Baseline and attention-model evaluation.
- INT8 quantization.
- Attention-fidelity analysis.
- Cross-dataset evaluation.
- Edge-device benchmarking.

No model-performance or quantization results are claimed at this stage.

## Research Objective

To investigate whether computational efficiency can be improved through INT8 quantization while preserving the detection performance and attention behavior of attention-enhanced deepfake detection models.

## Acknowledgment

Developed by Team AttentiQ at Effat University under the supervision of Dr. Naila Marir.