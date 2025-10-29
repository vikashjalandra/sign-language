"""
Evaluation Module for Sign Language Detection Models

This module provides comprehensive evaluation metrics and visualization.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
import yaml
import json
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize
import pickle

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.data.preprocess import SignLanguagePreprocessor


class ModelEvaluator:
    """
    Evaluate sign language detection models.
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize evaluator.
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.preprocessor = SignLanguagePreprocessor(config_path)
    
    def load_model(self, model_path):
        """
        Load a trained model.
        
        Args:
            model_path: Path to saved model
            
        Returns:
            model: Loaded Keras model
        """
        print(f"\n📂 Loading model from: {model_path}")
        model = keras.models.load_model(model_path)
        print("✅ Model loaded successfully\n")
        return model
    
    def load_test_data(self, processed_path="data/processed"):
        """
        Load test dataset.
        
        Args:
            processed_path: Path to processed data
            
        Returns:
            Test data and labels
        """
        X_train, X_val, X_test, y_train, y_val, y_test, label_encoder, dataset_info = \
            self.preprocessor.load_processed_data(processed_path)
        
        self.label_encoder = label_encoder
        self.dataset_info = dataset_info
        self.num_classes = len(label_encoder.classes_)
        
        # Convert to categorical
        y_test_cat = keras.utils.to_categorical(y_test, self.num_classes)
        
        return X_test, y_test, y_test_cat
    
    def evaluate_model(self, model, X_test, y_test, y_test_cat, model_name="model"):
        """
        Comprehensive model evaluation.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels (integers)
            y_test_cat: Test labels (categorical)
            model_name: Name for saving results
            
        Returns:
            results: Dictionary of evaluation metrics
        """
        print(f"\n{'='*60}")
        print(f"Evaluating Model: {model_name}")
        print(f"{'='*60}\n")
        
        # Create results directory
        results_dir = Path(self.config['paths']['metrics']) / model_name
        results_dir.mkdir(parents=True, exist_ok=True)
        
        plots_dir = Path(self.config['paths']['plots']) / model_name
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Get predictions
        print("🔮 Generating predictions...")
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        print("📊 Calculating metrics...")
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Model evaluation
        test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)[:2]
        
        results = {
            'model_name': model_name,
            'test_loss': float(test_loss),
            'test_accuracy': float(test_acc),
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'num_samples': len(X_test),
            'num_classes': self.num_classes,
            'class_names': self.label_encoder.classes_.tolist()
        }
        
        # Print results
        print(f"\n📈 Evaluation Results:")
        print(f"   Test Loss: {test_loss:.4f}")
        print(f"   Test Accuracy: {test_acc:.4f}")
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall: {recall:.4f}")
        print(f"   F1-Score: {f1:.4f}")
        
        # Classification report
        print(f"\n📋 Classification Report:")
        class_report = classification_report(
            y_test,
            y_pred,
            target_names=self.label_encoder.classes_,
            zero_division=0
        )
        print(class_report)
        
        # Save classification report
        report_dict = classification_report(
            y_test,
            y_pred,
            target_names=self.label_encoder.classes_,
            output_dict=True,
            zero_division=0
        )
        results['classification_report'] = report_dict
        
        # Confusion matrix
        print("\n🔲 Generating confusion matrix...")
        self.plot_confusion_matrix(
            y_test,
            y_pred,
            self.label_encoder.classes_,
            plots_dir / 'confusion_matrix.png'
        )
        
        # ROC curves
        if self.num_classes > 2:
            print("📈 Generating ROC curves...")
            self.plot_multiclass_roc_curves(
                y_test,
                y_pred_proba,
                self.label_encoder.classes_,
                plots_dir / 'roc_curves.png'
            )
        
        # Per-class accuracy
        print("\n📊 Per-class accuracy:")
        class_accuracies = {}
        for i, class_name in enumerate(self.label_encoder.classes_):
            mask = y_test == i
            if mask.sum() > 0:
                class_acc = accuracy_score(y_test[mask], y_pred[mask])
                class_accuracies[class_name] = float(class_acc)
                print(f"   {class_name}: {class_acc:.4f}")
        
        results['class_accuracies'] = class_accuracies
        
        # Save results
        results_path = results_dir / 'evaluation_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n💾 Results saved to: {results_path}")
        print(f"📊 Plots saved to: {plots_dir}")
        print(f"\n{'='*60}\n")
        
        return results
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names, save_path):
        """
        Plot and save confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names of classes
            save_path: Path to save plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Confusion Matrix', fontsize=16, fontweight='bold')
        
        # Plot absolute confusion matrix
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axes[0],
            cbar_kws={'label': 'Count'}
        )
        axes[0].set_title('Absolute Counts', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('True Label')
        axes[0].set_xlabel('Predicted Label')
        
        # Plot normalized confusion matrix
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axes[1],
            cbar_kws={'label': 'Proportion'}
        )
        axes[1].set_title('Normalized', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('True Label')
        axes[1].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   Confusion matrix saved to: {save_path}")
    
    def plot_multiclass_roc_curves(self, y_true, y_pred_proba, class_names, save_path):
        """
        Plot ROC curves for multiclass classification.
        
        Args:
            y_true: True labels
            y_pred_proba: Prediction probabilities
            class_names: Names of classes
            save_path: Path to save plot
        """
        # Binarize labels
        y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
        
        # Compute ROC curve and AUC for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(len(class_names)):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Plot
        plt.figure(figsize=(10, 8))
        colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, len(class_names)))
        
        for i, color in zip(range(len(class_names)), colors):
            plt.plot(
                fpr[i],
                tpr[i],
                color=color,
                lw=2,
                label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})'
            )
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Multiclass Classification', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=9)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ROC curves saved to: {save_path}")


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Evaluate sign language detection models"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model file (.h5)"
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
        help="Custom name for results"
    )
    
    args = parser.parse_args()
    
    # Extract model name from path if not provided
    if args.name is None:
        model_path = Path(args.model)
        args.name = model_path.parent.name
    
    # Create evaluator
    evaluator = ModelEvaluator(config_path=args.config)
    
    # Load model and data
    model = evaluator.load_model(args.model)
    X_test, y_test, y_test_cat = evaluator.load_test_data(args.data)
    
    # Evaluate
    results = evaluator.evaluate_model(
        model,
        X_test,
        y_test,
        y_test_cat,
        model_name=args.name
    )


if __name__ == "__main__":
    main()
