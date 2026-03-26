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

class EnhancedDatasetTrainer:
    """Enhanced training pipeline with better steganography simulation"""
    
    def __init__(self):
        self.image_processor = ImageProcessor()
        self.stego_simulator = SteganographySimulator()
        self.detector = SteganographyDetector()
    
    def create_realistic_dataset(self, num_samples: int = 300, output_dir: str = "data/processed") -> Tuple[np.ndarray, np.ndarray]:
        """Create more realistic dataset with distinguishable steganography"""
        print(f"Creating enhanced dataset with {num_samples} samples...")
        
        os.makedirs(f"{output_dir}/clean", exist_ok=True)
        os.makedirs(f"{output_dir}/stego", exist_ok=True)
        
        clean_paths = []
        stego_paths = []
        
        for i in range(num_samples // 2):
            # Create more structured images (not just random noise)
            base_image = self._create_structured_image()
            
            # Save clean image
            clean_path = f"{output_dir}/clean/clean_{i:04d}.png"
            cv2.imwrite(clean_path, cv2.cvtColor(base_image, cv2.COLOR_RGB2BGR))
            clean_paths.append(clean_path)
            
            # Create more obvious stego image with higher embedding rate
            stego_image = self._create_obvious_stego(base_image)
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
            'dataset_type': 'enhanced_realistic'
        }
        
        with open(f"{output_dir}/dataset_info.json", 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        return features, labels
    
    def _create_structured_image(self) -> np.ndarray:
        """Create a more structured image instead of pure random noise"""
        # Create base patterns
        image = np.random.randint(50, 200, (256, 256, 3), dtype=np.uint8)
        
        # Add some structure
        # Add gradients
        for i in range(256):
            image[i, :, :] = image[i, :, :] + (i * 0.3)
        
        # Add some blocks/patterns
        for _ in range(5):
            x, y = np.random.randint(0, 200, 2)
            w, h = np.random.randint(20, 50, 2)
            color = np.random.randint(0, 256, 3)
            image[x:x+w, y:y+h] = color
        
        # Add some noise
        noise = np.random.normal(0, 10, image.shape)
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
        
        return image
    
    def _create_obvious_stego(self, clean_image: np.ndarray) -> np.ndarray:
        """Create stego image with more obvious modifications"""
        # Convert to float for processing
        stego_image = clean_image.astype(np.float32) / 255.0
        
        # Apply multiple steganography techniques with higher impact
        
        # 1. Heavy LSB modification (30% embedding rate)
        stego_image = self.stego_simulator.lsb_steganography(stego_image, embedding_rate=0.3)
        
        # 2. Add some pixel value modifications to make it more detectable
        flat_image = stego_image.flatten()
        num_modifications = int(len(flat_image) * 0.1)  # Modify 10% of pixels
        
        for _ in range(num_modifications):
            pos = np.random.randint(0, len(flat_image))
            # Add small but detectable changes
            flat_image[pos] = flat_image[pos] + np.random.uniform(-0.05, 0.05)
            flat_image[pos] = np.clip(flat_image[pos], 0, 1)
        
        stego_image = flat_image.reshape(stego_image.shape)
        
        # 3. Apply some frequency domain changes
        gray = cv2.cvtColor((stego_image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        
        # Add some high frequency noise
        noise = np.random.normal(0, 5, gray.shape)
        gray_noisy = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        
        # Blend back to color image
        stego_image[:, :, 0] = gray_noisy / 255.0
        
        return stego_image
    
    def load_dataset_from_paths(self, image_paths: List[str], labels: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Load and extract features from dataset"""
        features = []
        valid_labels = []
        
        print("Extracting features from enhanced dataset...")
        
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
    
    def train_enhanced_model_pipeline(self, features: np.ndarray, labels: np.ndarray,
                                    model_dir: str = "models", optimize: bool = True) -> Dict:
        """Complete training pipeline with enhanced features"""
        print("Starting enhanced training pipeline...")
        
        # Prepare data
        X_train, X_test, y_train, y_test, scaler = self.detector.prepare_data(features, labels)
        
        print(f"Training set size: {X_train.shape}")
        print(f"Test set size: {X_test.shape}")
        
        # Enable optimization for better results
        results = self.detector.train_all_models(
            X_train, y_train, X_test, y_test, scaler, optimize=True
        )
        
        # Save models
        os.makedirs(model_dir, exist_ok=True)
        
        for model_name in self.detector.models.keys():
            model_path = os.path.join(model_dir, f"{model_name}_enhanced_model.pkl")
            self.detector.save_model(model_name, model_path)
        
        # Save training results
        results_summary = {}
        for model_name, result in results.items():
            results_summary[model_name] = {
                'accuracy': float(result['accuracy']),
                'cv_mean': float(result['cv_mean']),
                'cv_std': float(result['cv_std'])
            }
        
        with open(os.path.join(model_dir, "enhanced_training_results.json"), 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print("\nEnhanced training completed!")
        print("Results summary:")
        for model_name, metrics in results_summary.items():
            print(f"  {model_name}: {metrics['accuracy']:.4f} accuracy")
        
        return results
