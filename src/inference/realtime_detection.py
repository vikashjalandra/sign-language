"""
Real-time Sign Language Detection System

This module provides real-time sign language detection using a webcam.
"""

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
import yaml
import pickle
import argparse
from collections import deque
import time


class RealtimeSignDetector:
    """
    Real-time sign language detection system.
    """
    
    def __init__(self, model_path, processed_data_path="data/processed", 
                 config_path="config/config.yaml", camera_id=0):
        """
        Initialize the real-time detector.
        
        Args:
            model_path: Path to trained model
            processed_data_path: Path to processed data (for label encoder)
            config_path: Path to configuration file
            camera_id: Camera device ID
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load model
        print(f"📂 Loading model from: {model_path}")
        self.model = keras.models.load_model(model_path)
        print("✅ Model loaded successfully")
        
        # Load label encoder
        label_encoder_path = Path(processed_data_path) / "label_encoder.pkl"
        with open(label_encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        print(f"📋 Classes: {', '.join(self.label_encoder.classes_)}")
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Camera settings
        self.camera_id = camera_id
        self.cap = None
        
        # Prediction smoothing
        self.smoothing_window = self.config['inference']['smoothing_window']
        self.predictions_history = deque(maxlen=self.smoothing_window)
        
        # Display settings
        self.confidence_threshold = self.config['inference']['confidence_threshold']
        self.display_landmarks = self.config['inference']['display_landmarks']
        
        # FPS calculation
        self.fps_history = deque(maxlen=30)
        
    def extract_landmarks(self, image):
        """
        Extract hand landmarks from an image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            landmarks: Numpy array of landmarks or None
            annotated_image: Image with drawn landmarks
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.hands.process(image_rgb)
        
        # Draw landmarks
        annotated_image = image.copy()
        landmarks_array = None
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                if self.display_landmarks:
                    self.mp_drawing.draw_landmarks(
                        annotated_image,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
                
                # Extract landmark coordinates
                hand_data = []
                for landmark in hand_landmarks.landmark:
                    hand_data.extend([landmark.x, landmark.y, landmark.z])
                
                # Use first hand only for now
                if landmarks_array is None:
                    landmarks_array = np.array(hand_data)
                    break
        
        return landmarks_array, annotated_image
    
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
    
    def predict_sign(self, landmarks):
        """
        Predict sign from landmarks.
        
        Args:
            landmarks: Normalized landmarks
            
        Returns:
            predicted_class: Predicted class name
            confidence: Confidence score
        """
        # Reshape for model input
        landmarks = landmarks.reshape(1, -1)
        
        # Predict
        predictions = self.model.predict(landmarks, verbose=0)[0]
        
        # Get predicted class and confidence
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]
        predicted_class = self.label_encoder.classes_[predicted_idx]
        
        return predicted_class, confidence, predictions
    
    def smooth_predictions(self, predictions):
        """
        Smooth predictions using a sliding window.
        
        Args:
            predictions: Current prediction probabilities
            
        Returns:
            smoothed_class: Smoothed predicted class
            smoothed_confidence: Smoothed confidence
        """
        self.predictions_history.append(predictions)
        
        if len(self.predictions_history) == 0:
            return None, 0.0
        
        # Average predictions
        avg_predictions = np.mean(self.predictions_history, axis=0)
        
        # Get smoothed result
        smoothed_idx = np.argmax(avg_predictions)
        smoothed_confidence = avg_predictions[smoothed_idx]
        smoothed_class = self.label_encoder.classes_[smoothed_idx]
        
        return smoothed_class, smoothed_confidence
    
    def draw_info(self, frame, sign, confidence, fps):
        """
        Draw detection information on frame.
        
        Args:
            frame: Input frame
            sign: Detected sign
            confidence: Confidence score
            fps: Current FPS
            
        Returns:
            frame: Frame with drawn information
        """
        height, width = frame.shape[:2]
        
        # Create info panel at the top
        panel_height = 120
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, panel_height), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Draw title
        cv2.putText(frame, "Sign Language Detection", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        
        # Draw FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (width - 150, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw detection result
        if sign and confidence >= self.confidence_threshold:
            color = (0, 255, 0)  # Green for confident prediction
            text = f"Sign: {sign.upper()}"
            conf_text = f"Confidence: {confidence:.2%}"
        elif sign:
            color = (0, 165, 255)  # Orange for low confidence
            text = f"Sign: {sign.upper()} (Low Confidence)"
            conf_text = f"Confidence: {confidence:.2%}"
        else:
            color = (0, 0, 255)  # Red for no detection
            text = "No hand detected"
            conf_text = ""
        
        cv2.putText(frame, text, (20, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        
        if conf_text:
            cv2.putText(frame, conf_text, (20, 105),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Draw instructions at the bottom
        instructions = [
            "Press 'q' to quit",
            "Press 's' to toggle smoothing",
            "Press 'l' to toggle landmarks"
        ]
        
        y_offset = height - 80
        for instruction in instructions:
            cv2.putText(frame, instruction, (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 25
        
        return frame
    
    def run(self):
        """
        Run the real-time detection system.
        """
        print(f"\n{'='*60}")
        print("Starting Real-time Sign Language Detection")
        print(f"{'='*60}\n")
        print("Controls:")
        print("  - Press 'q' to quit")
        print("  - Press 's' to toggle smoothing")
        print("  - Press 'l' to toggle landmarks display")
        print(f"\n{'='*60}\n")
        
        # Start camera
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.camera_id}")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        use_smoothing = True
        
        try:
            while True:
                start_time = time.time()
                
                # Read frame
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to capture frame")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Extract landmarks
                landmarks, annotated_frame = self.extract_landmarks(frame)
                
                predicted_sign = None
                confidence = 0.0
                
                if landmarks is not None:
                    # Normalize landmarks
                    normalized_landmarks = self.normalize_landmarks(landmarks)
                    
                    # Predict sign
                    sign, conf, predictions = self.predict_sign(normalized_landmarks)
                    
                    if use_smoothing:
                        predicted_sign, confidence = self.smooth_predictions(predictions)
                    else:
                        predicted_sign = sign
                        confidence = conf
                
                # Calculate FPS
                fps = 1.0 / (time.time() - start_time)
                self.fps_history.append(fps)
                avg_fps = np.mean(self.fps_history)
                
                # Draw information
                display_frame = self.draw_info(
                    annotated_frame,
                    predicted_sign,
                    confidence,
                    avg_fps
                )
                
                # Show frame
                cv2.imshow('Sign Language Detection', display_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n👋 Quitting...")
                    break
                elif key == ord('s'):
                    use_smoothing = not use_smoothing
                    self.predictions_history.clear()
                    print(f"Smoothing: {'ON' if use_smoothing else 'OFF'}")
                elif key == ord('l'):
                    self.display_landmarks = not self.display_landmarks
                    print(f"Landmarks display: {'ON' if self.display_landmarks else 'OFF'}")
        
        finally:
            # Cleanup
            self.cap.release()
            cv2.destroyAllWindows()
            print("\n✅ Detection system stopped\n")


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Real-time sign language detection"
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
        "--camera",
        type=int,
        default=0,
        help="Camera device ID (default: 0)"
    )
    
    args = parser.parse_args()
    
    # Create and run detector
    detector = RealtimeSignDetector(
        model_path=args.model,
        processed_data_path=args.data,
        config_path=args.config,
        camera_id=args.camera
    )
    
    detector.run()


if __name__ == "__main__":
    main()
