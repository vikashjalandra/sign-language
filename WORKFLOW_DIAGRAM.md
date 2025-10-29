# Sign Language Detection System - Workflow Diagram

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    SIGN LANGUAGE DETECTION SYSTEM                │
│                         Research Platform                         │
└─────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────┐
│                        1. DATA COLLECTION                          │
│  ┌────────────┐    ┌────────────┐    ┌─────────────┐            │
│  │  Webcam    │ -> │  MediaPipe │ -> │  Landmarks  │            │
│  │  Capture   │    │  Detection │    │  Extraction │            │
│  └────────────┘    └────────────┘    └─────────────┘            │
│         │                                     │                    │
│         ▼                                     ▼                    │
│  ┌────────────┐                      ┌─────────────┐            │
│  │   Images   │                      │    JSON     │            │
│  │   (.jpg)   │                      │  Landmarks  │            │
│  └────────────┘                      └─────────────┘            │
└───────────────────────────────────────────────────────────────────┘
                              ▼
┌───────────────────────────────────────────────────────────────────┐
│                       2. PREPROCESSING                             │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────┐        │
│  │   Load      │ -> │  Normalize   │ -> │  Augment     │        │
│  │ Landmarks   │    │  (Scale/Pos) │    │ (Rot/Noise)  │        │
│  └─────────────┘    └──────────────┘    └──────────────┘        │
│                                                   │                │
│                                                   ▼                │
│                                          ┌──────────────┐         │
│                                          │Train/Val/Test│         │
│                                          │    Splits    │         │
│                                          └──────────────┘         │
└───────────────────────────────────────────────────────────────────┘
                              ▼
┌───────────────────────────────────────────────────────────────────┐
│                      3. MODEL ARCHITECTURES                        │
│                                                                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │
│  │     MLP      │  │     CNN      │  │     LSTM     │           │
│  │   Baseline   │  │   Spatial    │  │   Temporal   │           │
│  │   (~400K)    │  │   (~1.2M)    │  │   (~800K)    │           │
│  └──────────────┘  └──────────────┘  └──────────────┘           │
│         │                 │                  │                     │
│         └─────────────────┴──────────────────┘                     │
│                           │                                        │
│                           ▼                                        │
│                  ┌──────────────┐                                 │
│                  │  CNN-LSTM    │                                 │
│                  │   Hybrid     │                                 │
│                  │   (~2.5M)    │                                 │
│                  └──────────────┘                                 │
└───────────────────────────────────────────────────────────────────┘
                              ▼
┌───────────────────────────────────────────────────────────────────┐
│                        4. TRAINING                                 │
│  ┌──────────────────────────────────────────────────────┐        │
│  │  Optimizer: Adam (lr=0.001)                          │        │
│  │  Loss: Categorical Cross-Entropy                     │        │
│  │  Batch Size: 32                                      │        │
│  │  Epochs: 100 (with early stopping)                   │        │
│  └──────────────────────────────────────────────────────┘        │
│                           │                                        │
│  ┌──────────────────────────────────────────────────────┐        │
│  │  Callbacks:                                          │        │
│  │  • ModelCheckpoint (save best)                       │        │
│  │  • EarlyStopping (patience=15)                       │        │
│  │  • ReduceLROnPlateau                                 │        │
│  │  • TensorBoard                                       │        │
│  └──────────────────────────────────────────────────────┘        │
└───────────────────────────────────────────────────────────────────┘
                              ▼
┌───────────────────────────────────────────────────────────────────┐
│                       5. EVALUATION                                │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────┐             │
│  │  Accuracy   │  │  Precision   │  │   Recall    │             │
│  │  F1-Score   │  │  Confusion   │  │  ROC Curve  │             │
│  └─────────────┘  └──────────────┘  └─────────────┘             │
│                                                                    │
│  ┌────────────────────────────────────────────────────┐          │
│  │  Per-class Analysis                                │          │
│  │  Training Curves                                   │          │
│  │  Model Comparison                                  │          │
│  └────────────────────────────────────────────────────┘          │
└───────────────────────────────────────────────────────────────────┘
                              ▼
┌───────────────────────────────────────────────────────────────────┐
│                    6. REAL-TIME INFERENCE                          │
│  ┌────────────┐    ┌────────────┐    ┌─────────────┐            │
│  │  Webcam    │ -> │  Extract   │ -> │   Predict   │            │
│  │   Feed     │    │ Landmarks  │    │    Sign     │            │
│  └────────────┘    └────────────┘    └─────────────┘            │
│         │                                     │                    │
│         │                                     ▼                    │
│         │                            ┌─────────────┐             │
│         │                            │  Temporal   │             │
│         │                            │  Smoothing  │             │
│         │                            └─────────────┘             │
│         │                                     │                    │
│         └─────────────────────────────────────┘                    │
│                           │                                        │
│                           ▼                                        │
│                  ┌──────────────┐                                 │
│                  │   Display    │                                 │
│                  │  Prediction  │                                 │
│                  └──────────────┘                                 │
└───────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────┐
│                      7. RESEARCH OUTPUT                            │
│  ┌──────────────────────────────────────────────────────┐        │
│  │  • Trained Models (.h5)                              │        │
│  │  • Training Metrics (JSON/CSV)                       │        │
│  │  • Visualizations (PNG)                              │        │
│  │  • Confusion Matrices                                │        │
│  │  • ROC Curves                                        │        │
│  │  • Model Comparison Charts                           │        │
│  │  • Research Paper Template                           │        │
│  └──────────────────────────────────────────────────────┘        │
└───────────────────────────────────────────────────────────────────┘
```

## Data Flow

```
Raw Images -> Landmarks -> Normalized -> Augmented -> Features
                  ↓
              Metadata
                  ↓
         Train/Val/Test Splits
                  ↓
            Model Training
                  ↓
        Trained Model (.h5)
                  ↓
         ┌────────┴────────┐
         ↓                 ↓
    Evaluation      Real-time Use
         ↓                 ↓
    Research Paper    Application
```

## Model Comparison Flow

```
                    Input Data
                        │
        ┌───────────────┼───────────────┐
        ↓               ↓               ↓
       MLP             CNN            LSTM         CNN-LSTM
        │               │               │               │
    ┌───┴───┐       ┌───┴───┐       ┌───┴───┐       ┌───┴───┐
    │ Train │       │ Train │       │ Train │       │ Train │
    └───┬───┘       └───┬───┘       └───┬───┘       └───┬───┘
        │               │               │               │
    ┌───┴───┐       ┌───┴───┐       ┌───┴───┐       ┌───┴───┐
    │  Eval │       │  Eval │       │  Eval │       │  Eval │
    └───┬───┘       └───┬───┘       └───┬───┘       └───┬───┘
        │               │               │               │
        └───────────────┴───────────────┴───────────────┘
                            │
                    ┌───────┴────────┐
                    │   Comparison   │
                    │    Analysis    │
                    └────────────────┘
                            │
                    ┌───────┴────────┐
                    │  Best Model    │
                    │   Selection    │
                    └────────────────┘
```

## File Organization

```
sign-language/
│
├── config/              → Configuration files
├── data/                → Dataset storage
│   ├── raw/            → Collected data
│   └── processed/      → Preprocessed features
│
├── src/                 → Source code
│   ├── data/           → Data handling
│   ├── models/         → Model architectures
│   ├── training/       → Training pipeline
│   ├── evaluation/     → Evaluation tools
│   └── inference/      → Real-time detection
│
├── models/              → Saved models
│   ├── mlp/
│   ├── cnn/
│   ├── lstm/
│   └── cnn_lstm/
│
├── results/             → Experiment results
│   ├── metrics/        → Performance metrics
│   ├── plots/          → Visualizations
│   └── logs/           → Training logs
│
├── notebooks/           → Jupyter notebooks
└── docs/                → Documentation
```

## Research Workflow

```
1. Problem Definition
         ↓
2. Literature Review
         ↓
3. Data Collection ───→ [collect_data.py]
         ↓
4. Data Preprocessing ───→ [preprocess.py]
         ↓
5. Model Development ───→ [architectures.py]
         ↓
6. Training ───→ [train.py]
         ↓
7. Evaluation ───→ [evaluate.py]
         ↓
8. Analysis & Comparison
         ↓
9. Real-time Testing ───→ [realtime_detection.py]
         ↓
10. Paper Writing ───→ [research_paper_template.md]
         ↓
11. Publication
```

## Usage Flow

```
Start
  │
  ├─→ [Interactive Menu] ─→ quickstart.py
  │         │
  │         ├─→ Collect Data
  │         ├─→ Preprocess
  │         ├─→ Train Model
  │         ├─→ Evaluate
  │         ├─→ Real-time Demo
  │         └─→ View Results
  │
  └─→ [Command Line] ─→ Individual scripts
            │
            ├─→ python src/data/collect_data.py
            ├─→ python src/data/preprocess.py
            ├─→ python src/training/train.py
            ├─→ python src/evaluation/evaluate.py
            └─→ python src/inference/realtime_detection.py
```
