# Getting Started Guide

## Quick Start

### 1. Environment Setup

```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Collect Data

```powershell
# Collect data for a single sign
python src/data/collect_data.py --sign "hello" --samples 500

# Collect data for multiple signs
python src/data/collect_data.py --sign "thank_you" --samples 500
python src/data/collect_data.py --sign "yes" --samples 500
python src/data/collect_data.py --sign "no" --samples 500
```

### 3. Preprocess Data

```powershell
# Preprocess collected data
python src/data/preprocess.py --input data/raw --output data/processed
```

### 4. Train Models

```powershell
# Train a specific model
python src/training/train.py --model mlp --data data/processed

# Train all models for comparison
python src/training/train.py --model all --data data/processed
```

### 5. Evaluate Model

```powershell
# Evaluate a trained model
python src/evaluation/evaluate.py --model models/mlp/best_model.h5 --data data/processed
```

### 6. Real-time Detection

```powershell
# Run real-time detection
python src/inference/realtime_detection.py --model models/mlp/best_model.h5
```

## Detailed Workflow

### Data Collection Best Practices

1. **Lighting**: Use consistent, bright lighting
2. **Background**: Plain, solid-colored background preferred
3. **Distance**: Stay 1-2 meters from camera
4. **Variation**: Include different angles and speeds
5. **Consistency**: Maintain same environment across sessions

### Model Selection Guide

- **MLP**: Fast, simple, good baseline (recommended for starting)
- **CNN**: Better spatial features, moderate complexity
- **LSTM**: Temporal modeling, slower inference
- **CNN-LSTM**: Best accuracy, highest complexity

### Troubleshooting

#### Camera Issues
- Ensure camera permissions are granted
- Try different camera IDs (0, 1, 2)
- Check if another application is using the camera

#### Low Accuracy
- Collect more data samples
- Increase data augmentation
- Try different model architectures
- Check for inconsistent lighting

#### Slow Training
- Reduce batch size
- Use GPU if available
- Reduce model complexity
- Decrease number of epochs

## Tips for Research Paper

1. **Document everything**: Save all experiments and results
2. **Version control**: Use git to track changes
3. **Reproducibility**: Set random seeds, save configurations
4. **Visualization**: Generate plots for all metrics
5. **Comparison**: Train multiple models for comparison
6. **Ablation studies**: Test individual components
7. **Error analysis**: Examine failure cases

## Next Steps

1. Expand vocabulary with more signs
2. Collect data from multiple users
3. Experiment with advanced architectures
4. Optimize for deployment
5. Write and publish your research paper
