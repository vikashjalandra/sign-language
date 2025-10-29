"""
Quick Start Script for Sign Language Detection System

This script provides a simple interactive menu to guide you through
the entire workflow from data collection to model evaluation.
"""

import os
import sys
from pathlib import Path


def print_header(text):
    """Print formatted header."""
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


def print_menu():
    """Print main menu."""
    print_header("Sign Language Detection System")
    print("1. Collect Data")
    print("2. Preprocess Data")
    print("3. Train Model")
    print("4. Evaluate Model")
    print("5. Real-time Detection")
    print("6. Train All Models (Comparison)")
    print("7. View Results")
    print("0. Exit")
    print()


def collect_data():
    """Guide user through data collection."""
    print_header("Data Collection")
    sign = input("Enter sign name (e.g., 'hello'): ").strip()
    samples = input("Number of samples [500]: ").strip() or "500"
    
    cmd = f"python src/data/collect_data.py --sign {sign} --samples {samples}"
    print(f"\nRunning: {cmd}\n")
    os.system(cmd)


def preprocess_data():
    """Guide user through data preprocessing."""
    print_header("Data Preprocessing")
    input_dir = input("Raw data directory [data/raw]: ").strip() or "data/raw"
    output_dir = input("Output directory [data/processed]: ").strip() or "data/processed"
    
    cmd = f"python src/data/preprocess.py --input {input_dir} --output {output_dir}"
    print(f"\nRunning: {cmd}\n")
    os.system(cmd)


def train_model():
    """Guide user through model training."""
    print_header("Model Training")
    print("Available models:")
    print("  1. MLP (Multi-Layer Perceptron) - Fast, baseline")
    print("  2. CNN (Convolutional Neural Network) - Spatial features")
    print("  3. LSTM (Long Short-Term Memory) - Temporal patterns")
    print("  4. CNN-LSTM (Hybrid) - Best accuracy")
    print()
    
    choice = input("Select model [1-4]: ").strip()
    models = {'1': 'mlp', '2': 'cnn', '3': 'lstm', '4': 'cnn_lstm'}
    model_type = models.get(choice, 'mlp')
    
    epochs = input("Number of epochs [100]: ").strip() or "100"
    
    cmd = f"python src/training/train.py --model {model_type} --epochs {epochs}"
    print(f"\nRunning: {cmd}\n")
    os.system(cmd)


def evaluate_model():
    """Guide user through model evaluation."""
    print_header("Model Evaluation")
    
    # List available models
    models_dir = Path("models")
    if models_dir.exists():
        models = list(models_dir.glob("*/best_model.h5"))
        if models:
            print("Available models:")
            for i, model in enumerate(models, 1):
                print(f"  {i}. {model}")
            print()
            
            choice = input(f"Select model [1-{len(models)}]: ").strip()
            try:
                model_path = str(models[int(choice) - 1])
            except:
                print("Invalid choice. Using first model.")
                model_path = str(models[0])
        else:
            print("No trained models found. Please train a model first.")
            return
    else:
        model_path = input("Enter model path: ").strip()
    
    cmd = f"python src/evaluation/evaluate.py --model {model_path}"
    print(f"\nRunning: {cmd}\n")
    os.system(cmd)


def realtime_detection():
    """Guide user through real-time detection."""
    print_header("Real-time Detection")
    
    # List available models
    models_dir = Path("models")
    if models_dir.exists():
        models = list(models_dir.glob("*/best_model.h5"))
        if models:
            print("Available models:")
            for i, model in enumerate(models, 1):
                print(f"  {i}. {model}")
            print()
            
            choice = input(f"Select model [1-{len(models)}]: ").strip()
            try:
                model_path = str(models[int(choice) - 1])
            except:
                print("Invalid choice. Using first model.")
                model_path = str(models[0])
        else:
            print("No trained models found. Please train a model first.")
            return
    else:
        model_path = input("Enter model path: ").strip()
    
    cmd = f"python src/inference/realtime_detection.py --model {model_path}"
    print(f"\nRunning: {cmd}\n")
    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 's' to toggle smoothing")
    print("  - Press 'l' to toggle landmarks display\n")
    os.system(cmd)


def train_all_models():
    """Train all models for comparison."""
    print_header("Train All Models")
    
    epochs = input("Number of epochs [100]: ").strip() or "100"
    
    cmd = f"python src/training/train.py --model all --epochs {epochs}"
    print(f"\nRunning: {cmd}\n")
    os.system(cmd)


def view_results():
    """Display results directory."""
    print_header("View Results")
    
    results_dir = Path("results")
    if results_dir.exists():
        print("Results directory structure:\n")
        for item in results_dir.rglob("*"):
            if item.is_file():
                print(f"  {item.relative_to(results_dir)}")
        print()
        
        choice = input("Open results folder? [y/n]: ").strip().lower()
        if choice == 'y':
            if os.name == 'nt':  # Windows
                os.system(f"explorer {results_dir}")
            else:  # macOS/Linux
                os.system(f"open {results_dir}")
    else:
        print("No results found. Train and evaluate models first.")


def main():
    """Main function."""
    while True:
        print_menu()
        choice = input("Select an option: ").strip()
        
        if choice == '1':
            collect_data()
        elif choice == '2':
            preprocess_data()
        elif choice == '3':
            train_model()
        elif choice == '4':
            evaluate_model()
        elif choice == '5':
            realtime_detection()
        elif choice == '6':
            train_all_models()
        elif choice == '7':
            view_results()
        elif choice == '0':
            print("\n👋 Goodbye!\n")
            break
        else:
            print("\n❌ Invalid option. Please try again.\n")
        
        input("\nPress Enter to continue...")


if __name__ == "__main__":
    # Check if running from project root
    if not Path("config/config.yaml").exists():
        print("\n❌ Error: Please run this script from the project root directory.\n")
        sys.exit(1)
    
    main()
