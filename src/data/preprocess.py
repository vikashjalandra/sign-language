"""
Data Preprocessing Module for Sign Language Detection

This module provides functionality to preprocess collected data,
extract features, and prepare datasets for training.
"""

import numpy as np
import pandas as pd
import json
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
from tqdm import tqdm
import argparse
import yaml


class SignLanguagePreprocessor:
    """
    Preprocess sign language data and prepare for model training.
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize the preprocessor.
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.label_encoder = LabelEncoder()
        
    def load_landmarks_from_json(self, json_path):
        """
        Load landmarks from a JSON file.
        
        Args:
            json_path: Path to landmarks JSON file
            
        Returns:
            landmarks: Numpy array of landmarks
        """
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        landmarks = []
        for hand in data['landmarks']:
            hand_landmarks = []
            for lm in hand:
                hand_landmarks.extend([lm['x'], lm['y'], lm['z']])
            landmarks.extend(hand_landmarks)
        
        return np.array(landmarks)
    
    def normalize_landmarks(self, landmarks):
        """
        Normalize landmarks to be scale and translation invariant.
        
        Args:
            landmarks: Raw landmarks array
            
        Returns:
            normalized_landmarks: Normalized landmarks
        """
        # Reshape to (num_points, 3)
        landmarks = landmarks.reshape(-1, 3)
        
        # Calculate centroid
        centroid = np.mean(landmarks, axis=0)
        
        # Center the landmarks
        centered = landmarks - centroid
        
        # Calculate scale (max distance from centroid)
        scale = np.max(np.linalg.norm(centered, axis=1))
        
        # Normalize
        if scale > 0:
            normalized = centered / scale
        else:
            normalized = centered
        
        return normalized.flatten()
    
    def augment_landmarks(self, landmarks, rotation_angle=None, noise_level=0.01):
        """
        Augment landmarks with rotation and noise.
        
        Args:
            landmarks: Input landmarks
            rotation_angle: Rotation angle in degrees (random if None)
            noise_level: Standard deviation of Gaussian noise
            
        Returns:
            augmented_landmarks: Augmented landmarks
        """
        landmarks = landmarks.reshape(-1, 3)
        
        # Add random rotation around Z-axis
        if rotation_angle is None:
            rotation_angle = np.random.uniform(-20, 20)
        
        angle_rad = np.radians(rotation_angle)
        rotation_matrix = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad), 0],
            [np.sin(angle_rad), np.cos(angle_rad), 0],
            [0, 0, 1]
        ])
        
        rotated = np.dot(landmarks, rotation_matrix.T)
        
        # Add Gaussian noise
        noise = np.random.normal(0, noise_level, rotated.shape)
        augmented = rotated + noise
        
        return augmented.flatten()
    
    def process_dataset(self, raw_data_path, output_path, augment=True, augment_factor=2):
        """
        Process the entire dataset.
        
        Args:
            raw_data_path: Path to raw data directory
            output_path: Path to save processed data
            augment: Whether to apply data augmentation
            augment_factor: Number of augmented samples per original sample
        """
        raw_data_path = Path(raw_data_path)
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n📦 Processing Sign Language Dataset")
        print("=" * 60)
        
        # Get all sign directories
        sign_dirs = [d for d in raw_data_path.iterdir() if d.is_dir()]
        
        if not sign_dirs:
            raise ValueError(f"No sign directories found in {raw_data_path}")
        
        all_features = []
        all_labels = []
        
        # Process each sign
        for sign_dir in tqdm(sign_dirs, desc="Processing signs"):
            sign_name = sign_dir.name
            landmarks_dir = sign_dir / "landmarks"
            
            if not landmarks_dir.exists():
                print(f"⚠️  Warning: No landmarks directory for {sign_name}")
                continue
            
            # Get all landmark files
            landmark_files = list(landmarks_dir.glob("*.json"))
            
            print(f"\n  📝 Processing {sign_name}: {len(landmark_files)} samples")
            
            for lm_file in tqdm(landmark_files, desc=f"  {sign_name}", leave=False):
                try:
                    # Load and normalize landmarks
                    landmarks = self.load_landmarks_from_json(lm_file)
                    normalized = self.normalize_landmarks(landmarks)
                    
                    all_features.append(normalized)
                    all_labels.append(sign_name)
                    
                    # Data augmentation
                    if augment:
                        for _ in range(augment_factor):
                            augmented = self.augment_landmarks(normalized.copy())
                            augmented_normalized = self.normalize_landmarks(augmented)
                            all_features.append(augmented_normalized)
                            all_labels.append(sign_name)
                            
                except Exception as e:
                    print(f"⚠️  Error processing {lm_file}: {e}")
                    continue
        
        # Convert to numpy arrays
        X = np.array(all_features)
        y = np.array(all_labels)
        
        print(f"\n✅ Dataset processed successfully!")
        print(f"   Total samples: {len(X)}")
        print(f"   Feature dimension: {X.shape[1]}")
        print(f"   Number of classes: {len(np.unique(y))}")
        print(f"   Classes: {', '.join(np.unique(y))}")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Create train/val/test splits
        train_ratio = self.config['data']['train_split']
        val_ratio = self.config['data']['val_split']
        test_ratio = self.config['data']['test_split']
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_encoded, test_size=test_ratio, random_state=self.config['seed'],
            stratify=y_encoded
        )
        
        # Second split: separate train and validation
        val_size = val_ratio / (train_ratio + val_ratio)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=self.config['seed'],
            stratify=y_temp
        )
        
        print(f"\n📊 Dataset splits:")
        print(f"   Training: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
        print(f"   Validation: {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
        print(f"   Test: {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
        
        # Save processed data
        np.save(output_path / "X_train.npy", X_train)
        np.save(output_path / "y_train.npy", y_train)
        np.save(output_path / "X_val.npy", X_val)
        np.save(output_path / "y_val.npy", y_val)
        np.save(output_path / "X_test.npy", X_test)
        np.save(output_path / "y_test.npy", y_test)
        
        # Save label encoder
        with open(output_path / "label_encoder.pkl", 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Save dataset info
        dataset_info = {
            'num_samples': len(X),
            'num_classes': len(self.label_encoder.classes_),
            'classes': self.label_encoder.classes_.tolist(),
            'feature_dimension': X.shape[1],
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'augmentation': augment,
            'augment_factor': augment_factor if augment else 0
        }
        
        with open(output_path / "dataset_info.json", 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        print(f"\n💾 Saved processed data to: {output_path}")
        print("=" * 60 + "\n")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def load_processed_data(self, processed_path):
        """
        Load processed dataset.
        
        Args:
            processed_path: Path to processed data directory
            
        Returns:
            Dataset splits and label encoder
        """
        processed_path = Path(processed_path)
        
        X_train = np.load(processed_path / "X_train.npy")
        y_train = np.load(processed_path / "y_train.npy")
        X_val = np.load(processed_path / "X_val.npy")
        y_val = np.load(processed_path / "y_val.npy")
        X_test = np.load(processed_path / "X_test.npy")
        y_test = np.load(processed_path / "y_test.npy")
        
        with open(processed_path / "label_encoder.pkl", 'rb') as f:
            label_encoder = pickle.load(f)
        
        with open(processed_path / "dataset_info.json", 'r') as f:
            dataset_info = json.load(f)
        
        print("\n📂 Loaded processed dataset:")
        print(f"   Classes: {', '.join(dataset_info['classes'])}")
        print(f"   Training samples: {dataset_info['train_samples']}")
        print(f"   Validation samples: {dataset_info['val_samples']}")
        print(f"   Test samples: {dataset_info['test_samples']}\n")
        
        return X_train, X_val, X_test, y_train, y_val, y_test, label_encoder, dataset_info


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Preprocess sign language data"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw",
        help="Input raw data directory (default: data/raw)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed",
        help="Output processed data directory (default: data/processed)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Configuration file (default: config/config.yaml)"
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable data augmentation"
    )
    parser.add_argument(
        "--augment-factor",
        type=int,
        default=2,
        help="Augmentation factor (default: 2)"
    )
    
    args = parser.parse_args()
    
    # Create preprocessor
    preprocessor = SignLanguagePreprocessor(config_path=args.config)
    
    # Process dataset
    preprocessor.process_dataset(
        raw_data_path=args.input,
        output_path=args.output,
        augment=not args.no_augment,
        augment_factor=args.augment_factor
    )


if __name__ == "__main__":
    main()
