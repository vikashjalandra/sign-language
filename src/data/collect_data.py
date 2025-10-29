"""
Data Collection Module for Sign Language Detection

This module provides functionality to collect sign language gesture data
using a webcam and MediaPipe for hand landmark detection.
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import json
import time
from datetime import datetime
import argparse
from pathlib import Path


class SignLanguageDataCollector:
    """
    Collect sign language gesture data with hand landmarks.
    """
    
    def __init__(self, output_dir="data/raw", camera_id=0):
        """
        Initialize the data collector.
        
        Args:
            output_dir: Directory to save collected data
            camera_id: Camera device ID (default: 0)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.camera_id = camera_id
        self.cap = None
        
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
        
    def start_camera(self):
        """Start the webcam."""
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.camera_id}")
        
        # Set camera properties for better quality
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
    def stop_camera(self):
        """Release the webcam."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        
    def extract_landmarks(self, image):
        """
        Extract hand landmarks from an image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            landmarks: List of hand landmarks or None
            annotated_image: Image with drawn landmarks
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.hands.process(image_rgb)
        
        # Draw landmarks
        annotated_image = image.copy()
        landmarks_data = []
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks on image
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
                    hand_data.append({
                        'x': landmark.x,
                        'y': landmark.y,
                        'z': landmark.z
                    })
                landmarks_data.append(hand_data)
        
        return landmarks_data if landmarks_data else None, annotated_image
    
    def collect_sign(self, sign_name, num_samples=500, countdown=3):
        """
        Collect samples for a specific sign.
        
        Args:
            sign_name: Name of the sign to collect
            num_samples: Number of samples to collect
            countdown: Countdown seconds before starting collection
        """
        # Create sign directory
        sign_dir = self.output_dir / sign_name
        sign_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        images_dir = sign_dir / "images"
        landmarks_dir = sign_dir / "landmarks"
        images_dir.mkdir(exist_ok=True)
        landmarks_dir.mkdir(exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"Collecting data for sign: {sign_name}")
        print(f"Target samples: {num_samples}")
        print(f"{'='*60}\n")
        
        self.start_camera()
        
        # Countdown
        print(f"Get ready! Starting in {countdown} seconds...")
        start_time = time.time()
        
        while time.time() - start_time < countdown:
            ret, frame = self.cap.read()
            if not ret:
                continue
                
            remaining = countdown - int(time.time() - start_time)
            cv2.putText(frame, f"Starting in: {remaining}", (50, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
            cv2.imshow('Data Collection', frame)
            cv2.waitKey(1)
        
        # Collect samples
        collected = 0
        metadata = []
        
        print("\n🎥 Recording started! Show your sign gesture.")
        print("Press 'q' to quit early\n")
        
        while collected < num_samples:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to capture frame")
                break
            
            # Extract landmarks
            landmarks, annotated_frame = self.extract_landmarks(frame)
            
            if landmarks:
                # Generate unique filename
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"{sign_name}_{collected:04d}_{timestamp}"
                
                # Save image
                image_path = images_dir / f"{filename}.jpg"
                cv2.imwrite(str(image_path), frame)
                
                # Save landmarks
                landmarks_path = landmarks_dir / f"{filename}.json"
                with open(landmarks_path, 'w') as f:
                    json.dump({
                        'sign': sign_name,
                        'timestamp': timestamp,
                        'landmarks': landmarks
                    }, f, indent=2)
                
                # Store metadata
                metadata.append({
                    'sample_id': collected,
                    'sign': sign_name,
                    'timestamp': timestamp,
                    'image_path': str(image_path.relative_to(self.output_dir)),
                    'landmarks_path': str(landmarks_path.relative_to(self.output_dir)),
                    'num_hands': len(landmarks)
                })
                
                collected += 1
                
                # Display progress
                progress = (collected / num_samples) * 100
                cv2.putText(annotated_frame, f"Collected: {collected}/{num_samples} ({progress:.1f}%)",
                           (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(annotated_frame, "Press 'q' to quit", (50, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                # No hand detected
                cv2.putText(frame, "No hand detected! Show your hand.", (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, f"Collected: {collected}/{num_samples}", (50, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                annotated_frame = frame
            
            cv2.imshow('Data Collection', annotated_frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n⚠️  Collection stopped by user")
                break
        
        # Save metadata
        metadata_path = sign_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump({
                'sign': sign_name,
                'total_samples': collected,
                'collection_date': datetime.now().isoformat(),
                'samples': metadata
            }, f, indent=2)
        
        self.stop_camera()
        
        print(f"\n✅ Collection complete!")
        print(f"   Collected: {collected} samples")
        print(f"   Saved to: {sign_dir}")
        print(f"   Metadata: {metadata_path}\n")
        
        return collected
    
    def collect_multiple_signs(self, signs, samples_per_sign=500, pause_between=5):
        """
        Collect data for multiple signs.
        
        Args:
            signs: List of sign names
            samples_per_sign: Number of samples per sign
            pause_between: Pause (seconds) between signs
        """
        print(f"\n{'='*60}")
        print(f"Multi-Sign Data Collection")
        print(f"{'='*60}")
        print(f"Signs to collect: {', '.join(signs)}")
        print(f"Samples per sign: {samples_per_sign}")
        print(f"{'='*60}\n")
        
        results = {}
        
        for idx, sign in enumerate(signs, 1):
            print(f"\n📝 Sign {idx}/{len(signs)}: {sign}")
            
            collected = self.collect_sign(sign, samples_per_sign)
            results[sign] = collected
            
            # Pause between signs (except after last one)
            if idx < len(signs):
                print(f"\n⏸️  Pausing for {pause_between} seconds...")
                print(f"   Next sign: {signs[idx]}\n")
                time.sleep(pause_between)
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"📊 Collection Summary")
        print(f"{'='*60}")
        for sign, count in results.items():
            print(f"   {sign}: {count} samples")
        print(f"{'='*60}\n")
        
        return results


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Collect sign language gesture data"
    )
    parser.add_argument(
        "--sign",
        type=str,
        required=True,
        help="Name of the sign to collect"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=500,
        help="Number of samples to collect (default: 500)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw",
        help="Output directory (default: data/raw)"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device ID (default: 0)"
    )
    parser.add_argument(
        "--countdown",
        type=int,
        default=3,
        help="Countdown before starting (default: 3)"
    )
    
    args = parser.parse_args()
    
    # Create collector
    collector = SignLanguageDataCollector(
        output_dir=args.output,
        camera_id=args.camera
    )
    
    # Collect data
    collector.collect_sign(
        sign_name=args.sign,
        num_samples=args.samples,
        countdown=args.countdown
    )


if __name__ == "__main__":
    main()
