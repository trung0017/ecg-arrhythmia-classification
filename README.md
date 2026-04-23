# ECG Arrhythmia Classification with ResNet + SE

A deep learning project for multi-label classification of cardiac arrhythmias from 12-lead ECG signals, using ResNet architectures enhanced with **Squeeze-and-Excitation (SE)** attention mechanism.

---

## 📌 Overview

This project applies 1D ResNet + SE models to classify **9 types of cardiac conditions** from ECG time-series data, trained on the **CPSC (China Physiological Signal Challenge)** dataset.

| Label | Condition |
|-------|-----------|
| `SNR` | Sinus Normal Rhythm |
| `AF` | Atrial Fibrillation |
| `IAVB` | First-degree Atrioventricular Block |
| `LBBB` | Left Bundle Branch Block |
| `RBBB` | Right Bundle Branch Block |
| `PAC` | Premature Atrial Contraction |
| `PVC` | Premature Ventricular Contraction |
| `STD` | ST-segment Depression |
| `STE` | ST-segment Elevation |

---

## 🏗️ Model Architecture

The model processes **12-lead ECG signals** of 30 seconds sampled at 500 Hz (15,000 timesteps per lead).

```
Input: [batch, 12 leads, 15000 timesteps]
  → Conv1d (kernel=15, stride=2) + BN + ReLU + MaxPool
  → ResNet Layer 1  (64 channels)
  → ResNet Layer 2 (128 channels, stride=2)
  → ResNet Layer 3 (256 channels, stride=2)
  → ResNet Layer 4 (512 channels, stride=2)
  → AdaptiveAvgPool1d
  → Fully Connected → 9 outputs (sigmoid)
```

### Squeeze-and-Excitation (SE) Block

Each residual block is enhanced with a channel-attention mechanism:

```
x → GlobalAvgPool → FC (channel/16) → ReLU → FC (channel) → Sigmoid → x * weight
```

### Supported Model Variants

| Model | Block Type | Layer Config | Parameters |
|-------|-----------|--------------|------------|
| `resnet18_se` | BasicBlock | [2, 2, 2, 2] | ~11M |
| `resnet34_se` | BasicBlock | [3, 4, 6, 3] | ~21M |
| `resnet50_se` | Bottleneck | [3, 4, 6, 3] | ~25M |
| `resnet101_se` | Bottleneck | [3, 4, 23, 3] | ~44M |
| `resnet152_se` | Bottleneck | [3, 8, 36, 3] | ~60M |

---

## 📂 Project Structure

```
deep-learning-image-recognition/
└── ResNet152_SE.ipynb    # Main notebook: architecture, training, evaluation
```

---

## 📊 Dataset

- **Source**: [CPSC 2018 Challenge](http://2018.icbeb.org/Challenge.html)
- **Format**: `.mat` files (WFDB format), read via `wfdb` library
- **Leads**: 12-lead ECG (`I, II, III, aVR, aVL, aVF, V1–V6`)
- **Signal length**: 30 seconds at 500 Hz → 15,000 timesteps
- **Split**: 10-fold cross-validation (seed=42)
  - Train: 8 folds (~5,503 samples)
  - Validation: 1 fold (~687 samples)
  - Test: 1 fold

### Label file format (`labels.csv`)

```
patient_id, fold, SNR, AF, IAVB, LBBB, RBBB, PAC, PVC, STD, STE
A0001,      1,    1,   0,  0,    0,    0,    0,   0,   0,   0
...
```

---

## ⚙️ Training Configuration

| Hyperparameter | ResNet34-SE | ResNet152-SE |
|----------------|------------|--------------|
| Batch size | 32 | 8 |
| Learning rate | 0.0001 | 0.0001 |
| Optimizer | Adam | Adam |
| LR Scheduler | StepLR (×0.1 / 10 epochs) | StepLR |
| Loss function | BCEWithLogitsLoss | BCEWithLogitsLoss |
| Max epochs | 50 | 50 |
| GPU | Tesla T4 | Tesla T4 |

---

## 📈 Results

### ResNet34-SE

| Epoch | Avg F1 | Avg AUC |
|-------|--------|---------|
| 0 | 0.5213 | — |
| 3 | 0.7728 | — |
| 7 | 0.8042 | 0.9686 |

### ResNet152-SE (resumed from checkpoint)

| Epoch | Avg F1 | Avg AUC |
|-------|--------|---------|
| 0 | 0.8129 | — |
| 2 | 0.8364 | — |
| 6 | 0.8448 | — |
| 10 | **0.8548** | — |

> ResNet152-SE achieves higher F1 score from the start as it was resumed from a pre-trained checkpoint.

---

## 🔧 Data Augmentation

Applied randomly during training phase:

```python
scaling(X, sigma=0.1)    # Multiply signal by Gaussian noise around 1.0
shift(sig, interval=20)  # Add random baseline shift ±20 μV
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch torchvision wfdb numpy pandas scikit-learn tqdm
```

### Running on Google Colab

1. Mount Google Drive and place data at `drive/MyDrive/MyModel/data/CPSC/`
2. Open `ResNet152_SE.ipynb` in Google Colab
3. Enable **GPU runtime** (Runtime → Change runtime type → T4 GPU)
4. Run all cells sequentially

### Training a model

```python
# ResNet34-SE example
net = resnet34_se(in_channel=12, out_channel=9).to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=0.0001)
criterion = nn.BCEWithLogitsLoss()

for epoch in range(50):
    train(train_loader, net, args, criterion, epoch, scheduler, optimizer, device)
    evaluate(val_loader, net, args, criterion, device)
```

### Evaluation metrics

The model is evaluated using:
- **F1 Score** (per class + average) — primary metric for model selection
- **AUC-ROC** (per class + average) — reported on non-best epochs
- Optimal threshold search via `find_optimal_threshold()` using F1 maximization

---

## 📚 References

- **SE-Net**: Hu, J., Shen, L., & Sun, G. (2018). [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507). CVPR.
- **ResNet**: He, K., et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR.
- **CPSC Dataset**: [CPSC 2018 ECG Challenge](http://2018.icbeb.org/Challenge.html)
- **WFDB Library**: [PhysioNet WFDB](https://github.com/MIT-LCP/wfdb-python)

---

## 👤 Author

**Dang Thanh Trung**

---

## 📄 License

This project is for academic and research purposes.
