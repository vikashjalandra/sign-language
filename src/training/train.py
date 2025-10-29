"""
Training Module for Sign Language Detection Models

This module provides training functionality for various model architectures.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
import yaml
import json
import argparse
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.architectures import create_model
from src.data.preprocess import SignLanguagePreprocessor


class ModelTrainer:
    """
    Train sign language detection models.
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize trainer.
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set random seeds for reproducibility
        np.random.seed(self.config['seed'])
        tf.random.set_seed(self.config['seed'])
        
        self.preprocessor = SignLanguagePreprocessor(config_path)
        self.history = None
        self.model = None
    
    def load_data(self, processed_path="data/processed"):
        """
        Load processed dataset.
        
        Args:
            processed_path: Path to processed data
            
        Returns:
            Dataset splits
        """
        print("\n📂 Loading dataset...")
        
        X_train, X_val, X_test, y_train, y_val, y_test, label_encoder, dataset_info = \
            self.preprocessor.load_processed_data(processed_path)
        
        # Convert labels to categorical
        num_classes = len(label_encoder.classes_)
        y_train_cat = keras.utils.to_categorical(y_train, num_classes)
        y_val_cat = keras.utils.to_categorical(y_val, num_classes)
        y_test_cat = keras.utils.to_categorical(y_test, num_classes)
        
        self.dataset_info = dataset_info
        self.label_encoder = label_encoder
        self.num_classes = num_classes
        
        return (X_train, y_train_cat), (X_val, y_val_cat), (X_test, y_test_cat)
    
    def train_model(self, model_type, train_data, val_data, model_name=None):
        """
        Train a model.
        
        Args:
            model_type: Type of model to train
            train_data: Training data (X, y)
            val_data: Validation data (X, y)
            model_name: Name for saving the model
            
        Returns:
            model: Trained model
            history: Training history
        """
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"{model_type}_{timestamp}"
        
        print(f"\n🚀 Training {model_type.upper()} model...")
        print(f"   Model name: {model_name}")
        print(f"   Training samples: {len(X_train)}")
        print(f"   Validation samples: {len(X_val)}")
        print(f"   Number of classes: {self.num_classes}")
        print(f"   Input shape: {X_train.shape[1:]}")
        
        # Create model
        input_shape = (X_train.shape[1],)
        model, model_builder = create_model(model_type, input_shape, self.num_classes)
        
        print(f"\n📊 Model architecture:")
        model.summary()
        
        # Get callbacks
        callbacks = model_builder.get_callbacks(model_name)
        
        # Train model
        print(f"\n🏋️  Training started...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=self.config['training']['batch_size'],
            epochs=self.config['training']['epochs'],
            callbacks=callbacks,
            verbose=1
        )
        
        self.model = model
        self.history = history
        
        # Save training history
        self.save_training_history(model_name, history)
        
        # Plot training curves
        self.plot_training_curves(model_name, history)
        
        print(f"\n✅ Training complete!")
        print(f"   Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
        
        return model, history
    
    def save_training_history(self, model_name, history):
        """
        Save training history to JSON.
        
        Args:
            model_name: Name of the model
            history: Training history object
        """
        history_path = Path(self.config['paths']['models']) / model_name / 'history.json'
        
        history_dict = {key: [float(val) for val in values] 
                       for key, values in history.history.items()}
        
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        print(f"   Saved training history to: {history_path}")
    
    def plot_training_curves(self, model_name, history):
        """
        Plot and save training curves.
        
        Args:
            model_name: Name of the model
            history: Training history object
        """
        plots_dir = Path(self.config['paths']['plots']) / model_name
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Training History - {model_name}', fontsize=16, fontweight='bold')
        
        # Plot accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Training', linewidth=2)
        axes[0, 0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
        axes[0, 0].set_title('Model Accuracy', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot loss
        axes[0, 1].plot(history.history['loss'], label='Training', linewidth=2)
        axes[0, 1].plot(history.history['val_loss'], label='Validation', linewidth=2)
        axes[0, 1].set_title('Model Loss', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot precision
        if 'precision' in history.history:
            axes[1, 0].plot(history.history['precision'], label='Training', linewidth=2)
            axes[1, 0].plot(history.history['val_precision'], label='Validation', linewidth=2)
            axes[1, 0].set_title('Model Precision', fontsize=12, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot recall
        if 'recall' in history.history:
            axes[1, 1].plot(history.history['recall'], label='Training', linewidth=2)
            axes[1, 1].plot(history.history['val_recall'], label='Validation', linewidth=2)
            axes[1, 1].set_title('Model Recall', fontsize=12, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = plots_dir / 'training_curves.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   Saved training curves to: {plot_path}")
    
    def compare_models(self, models_dict, train_data, val_data):
        """
        Train and compare multiple models.
        
        Args:
            models_dict: Dictionary of {model_name: model_type}
            train_data: Training data
            val_data: Validation data
            
        Returns:
            results: Dictionary of training results
        """
        results = {}
        
        print(f"\n{'='*60}")
        print(f"Comparing {len(models_dict)} models")
        print(f"{'='*60}\n")
        
        for model_name, model_type in models_dict.items():
            print(f"\n{'='*60}")
            print(f"Training: {model_name} ({model_type})")
            print(f"{'='*60}")
            
            model, history = self.train_model(
                model_type,
                train_data,
                val_data,
                model_name=model_name
            )
            
            results[model_name] = {
                'model': model,
                'history': history,
                'best_val_acc': max(history.history['val_accuracy']),
                'best_val_loss': min(history.history['val_loss'])
            }
        
        # Plot comparison
        self.plot_model_comparison(results)
        
        return results
    
    def plot_model_comparison(self, results):
        """
        Plot comparison of multiple models.
        
        Args:
            results: Dictionary of model results
        """
        plots_dir = Path(self.config['paths']['plots']) / 'comparison'
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare data
        model_names = list(results.keys())
        val_accuracies = [results[name]['best_val_acc'] for name in model_names]
        val_losses = [results[name]['best_val_loss'] for name in model_names]
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')
        
        # Bar plot - Accuracy
        axes[0].bar(model_names, val_accuracies, color='skyblue', alpha=0.7)
        axes[0].set_title('Best Validation Accuracy', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_ylim([0, 1])
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, v in enumerate(val_accuracies):
            axes[0].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
        
        # Bar plot - Loss
        axes[1].bar(model_names, val_losses, color='coral', alpha=0.7)
        axes[1].set_title('Best Validation Loss', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Loss')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, v in enumerate(val_losses):
            axes[1].text(i, v + 0.05, f'{v:.4f}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = plots_dir / 'model_comparison.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n📊 Model comparison plot saved to: {plot_path}")


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Train sign language detection models"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=['mlp', 'cnn', 'lstm', 'cnn_lstm', 'all'],
        help="Model type to train"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/processed",
        help="Path to processed data (default: data/processed)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Configuration file (default: config/config.yaml)"
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Custom name for the model"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config)"
    )
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = ModelTrainer(config_path=args.config)
    
    # Override epochs if specified
    if args.epochs:
        trainer.config['training']['epochs'] = args.epochs
    
    # Load data
    train_data, val_data, test_data = trainer.load_data(args.data)
    
    # Train model(s)
    if args.model == 'all':
        models = {
            'mlp': 'mlp',
            'cnn': 'cnn',
            'lstm': 'lstm',
            'cnn_lstm': 'cnn_lstm'
        }
        results = trainer.compare_models(models, train_data, val_data)
    else:
        model, history = trainer.train_model(
            args.model,
            train_data,
            val_data,
            model_name=args.name
        )


if __name__ == "__main__":
    main()
