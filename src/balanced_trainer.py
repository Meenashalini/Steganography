import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
from typing import List, Tuple, Dict
import json

from .image_processor import ImageProcessor
from .steganography import SteganographySimulator
from .ml_models import SteganographyDetector

class BalancedDatasetTrainer:
    """Balanced training pipeline for realistic steganography detection"""
    
    def __init__(self):
        self.image_processor = ImageProcessor()
        self.stego_simulator = SteganographySimulator()
        self.detector = SteganographyDetector()
    
    def create_balanced_dataset(self, num_samples: int = 400, output_dir: str = "data/processed") -> Tuple[np.ndarray, np.ndarray]:
        """Create balanced dataset with realistic steganography"""
        print(f"Creating balanced dataset with {num_samples} samples...")
        
        os.makedirs(f"{output_dir}/clean", exist_ok=True)
        os.makedirs(f"{output_dir}/stego", exist_ok=True)
        
        clean_paths = []
        stego_paths = []
        
        for i in range(num_samples // 2):
            # Create realistic images
            base_image = self._create_realistic_image()
            
            # Save clean image
            clean_path = f"{output_dir}/clean/clean_{i:04d}.png"
            cv2.imwrite(clean_path, cv2.cvtColor(base_image, cv2.COLOR_RGB2BGR))
            clean_paths.append(clean_path)
            
            # Create subtle stego image (15% embedding rate)
            stego_image = self._create_subtle_stego(base_image)
            stego_path = f"{output_dir}/stego/stego_{i:04d}.png"
            cv2.imwrite(stego_path, cv2.cvtColor((stego_image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            stego_paths.append(stego_path)
        
        # Load and extract features
        all_paths = clean_paths + stego_paths
        all_labels = [0] * len(clean_paths) + [1] * len(stego_paths)
        
        features, labels = self.load_dataset_from_paths(all_paths, all_labels)
        
        # Save dataset info
        dataset_info = {
            'num_samples': len(labels),
            'num_clean': len(clean_paths),
            'num_stego': len(stego_paths),
            'feature_dim': features.shape[1] if len(features) > 0 else 0,
            'dataset_type': 'balanced_realistic'
        }
        
        with open(f"{output_dir}/dataset_info.json", 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        return features, labels
    
    def _create_realistic_image(self) -> np.ndarray:
        """Create realistic image with natural patterns"""
        # Create gradient background
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        
        # Add smooth gradients
        for i in range(256):
            for j in range(256):
                image[i, j, 0] = int(100 + i * 0.3)  # Red gradient
                image[i, j, 1] = int(50 + j * 0.4)   # Green gradient
                image[i, j, 2] = int(150 + (i + j) * 0.2)  # Blue gradient
        
        # Add some natural-looking patterns
        for _ in range(3):
            x, y = np.random.randint(20, 236, 2)
            radius = np.random.randint(10, 30)
            color = np.random.randint(80, 180, 3)
            
            # Create circular gradient
            for i in range(max(0, x-radius), min(256, x+radius)):
                for j in range(max(0, y-radius), min(256, y+radius)):
                    dist = np.sqrt((i-x)**2 + (j-y)**2)
                    if dist < radius:
                        alpha = 1 - (dist / radius)
                        image[i, j] = image[i, j] * (1-alpha*0.5) + color * alpha*0.5
        
        # Add subtle noise
        noise = np.random.normal(0, 3, image.shape)
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
        
        return image
    
    def _create_subtle_stego(self, clean_image: np.ndarray) -> np.ndarray:
        """Create subtle stego image with realistic embedding"""
        # Convert to float for processing
        stego_image = clean_image.astype(np.float32) / 255.0
        
        # Apply subtle LSB steganography (15% embedding rate)
        stego_image = self.stego_simulator.lsb_steganography(stego_image, embedding_rate=0.15)
        
        return stego_image
    
    def load_dataset_from_paths(self, image_paths: List[str], labels: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Load and extract features from dataset"""
        features = []
        valid_labels = []
        
        print("Extracting features from balanced dataset...")
        
        for img_path, label in tqdm(zip(image_paths, labels), total=len(image_paths)):
            try:
                # Load and preprocess image
                image = self.image_processor.load_image(img_path)
                image = self.image_processor.preprocess_image(image)
                
                # Extract features
                feature_vector = self.image_processor.extract_all_features(image)
                
                features.append(feature_vector)
                valid_labels.append(label)
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        
        return np.array(features), np.array(valid_labels)
    
    def train_balanced_model_pipeline(self, features: np.ndarray, labels: np.ndarray,
                                    model_dir: str = "models") -> Dict:
        """Complete training pipeline with balanced approach"""
        print("Starting balanced training pipeline...")
        
        # Prepare data
        X_train, X_test, y_train, y_test, scaler = self.detector.prepare_data(features, labels)
        
        print(f"Training set size: {X_train.shape}")
        print(f"Test set size: {X_test.shape}")
        
        # Train models without aggressive optimization
        results = self.detector.train_all_models(
            X_train, y_train, X_test, y_test, scaler, optimize=False
        )
        
        # Save models
        os.makedirs(model_dir, exist_ok=True)
        
        for model_name in self.detector.models.keys():
            model_path = os.path.join(model_dir, f"{model_name}_balanced_model.pkl")
            self.detector.save_model(model_name, model_path)
        
        # Save training results
        results_summary = {}
        for model_name, result in results.items():
            results_summary[model_name] = {
                'accuracy': float(result['accuracy']),
                'cv_mean': float(result['cv_mean']),
                'cv_std': float(result['cv_std'])
            }
        
        with open(os.path.join(model_dir, "balanced_training_results.json"), 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print("\nBalanced training completed!")
        print("Results summary:")
        for model_name, metrics in results_summary.items():
            print(f"  {model_name}: {metrics['accuracy']:.4f} accuracy")
        
        return results
