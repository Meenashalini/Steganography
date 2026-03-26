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

class DatasetTrainer:
    """Main training pipeline for steganography detection"""
    
    def __init__(self):
        self.image_processor = ImageProcessor()
        self.stego_simulator = SteganographySimulator()
        self.detector = SteganographyDetector()
        
    def load_dataset_from_paths(self, image_paths: List[str], labels: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Load and extract features from dataset"""
        features = []
        valid_labels = []
        
        print("Extracting features from dataset...")
        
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
    
    def create_sample_dataset(self, num_samples: int = 100, output_dir: str = "data/processed") -> Tuple[np.ndarray, np.ndarray]:
        """Create a sample dataset using generated images"""
        print(f"Creating sample dataset with {num_samples} images...")
        
        os.makedirs(f"{output_dir}/clean", exist_ok=True)
        os.makedirs(f"{output_dir}/stego", exist_ok=True)
        
        # Generate random images
        clean_paths = []
        stego_paths = []
        
        for i in range(num_samples // 2):
            # Generate random image
            image = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
            
            # Save clean image
            clean_path = f"{output_dir}/clean/clean_{i:04d}.png"
            cv2.imwrite(clean_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            clean_paths.append(clean_path)
            
            # Create stego version
            stego_image = self.stego_simulator.lsb_steganography(image.astype(np.float32) / 255.0)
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
            'feature_dim': features.shape[1] if len(features) > 0 else 0
        }
        
        with open(f"{output_dir}/dataset_info.json", 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        return features, labels
    
    def train_model_pipeline(self, features: np.ndarray, labels: np.ndarray,
                           model_dir: str = "models", optimize: bool = False) -> Dict:
        """Complete training pipeline"""
        print("Starting training pipeline...")
        
        # Prepare data
        X_train, X_test, y_train, y_test, scaler = self.detector.prepare_data(features, labels)
        
        print(f"Training set size: {X_train.shape}")
        print(f"Test set size: {X_test.shape}")
        
        # Train models
        results = self.detector.train_all_models(
            X_train, y_train, X_test, y_test, scaler, optimize
        )
        
        # Save models
        os.makedirs(model_dir, exist_ok=True)
        
        for model_name in self.detector.models.keys():
            model_path = os.path.join(model_dir, f"{model_name}_model.pkl")
            self.detector.save_model(model_name, model_path)
        
        # Save training results
        results_summary = {}
        for model_name, result in results.items():
            results_summary[model_name] = {
                'accuracy': float(result['accuracy']),
                'cv_mean': float(result['cv_mean']),
                'cv_std': float(result['cv_std'])
            }
        
        with open(os.path.join(model_dir, "training_results.json"), 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print("\nTraining completed!")
        print("Results summary:")
        for model_name, metrics in results_summary.items():
            print(f"  {model_name}: {metrics['accuracy']:.4f} accuracy")
        
        return results
    
    def load_and_train_from_directory(self, clean_dir: str, stego_dir: str,
                                    model_dir: str = "models", optimize: bool = False) -> Dict:
        """Load images from directories and train models"""
        # Get image paths
        clean_images = []
        stego_images = []
        
        for file in os.listdir(clean_dir):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                clean_images.append(os.path.join(clean_dir, file))
        
        for file in os.listdir(stego_dir):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                stego_images.append(os.path.join(stego_dir, file))
        
        print(f"Found {len(clean_images)} clean images and {len(stego_images)} stego images")
        
        # Create dataset
        image_paths = clean_images + stego_images
        labels = [0] * len(clean_images) + [1] * len(stego_images)
        
        # Extract features
        features, valid_labels = self.load_dataset_from_paths(image_paths, labels)
        
        if len(features) == 0:
            raise ValueError("No valid images found!")
        
        # Train models
        return self.train_model_pipeline(features, valid_labels, model_dir, optimize)
    
    def evaluate_on_test_set(self, test_dir: str, model_path: str = None, model_name: str = 'random_forest') -> Dict:
        """Evaluate trained model on test set"""
        # Load model
        if model_path:
            self.detector.load_model(model_path, model_name)
        
        # Get test images
        test_images = []
        test_labels = []
        
        # Assume directory structure: test_dir/clean/ and test_dir/stego/
        clean_dir = os.path.join(test_dir, 'clean')
        stego_dir = os.path.join(test_dir, 'stego')
        
        if os.path.exists(clean_dir):
            for file in os.listdir(clean_dir):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    test_images.append(os.path.join(clean_dir, file))
                    test_labels.append(0)
        
        if os.path.exists(stego_dir):
            for file in os.listdir(stego_dir):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    test_images.append(os.path.join(stego_dir, file))
                    test_labels.append(1)
        
        print(f"Evaluating on {len(test_images)} test images...")
        
        # Make predictions
        predictions = []
        probabilities = []
        
        for img_path in tqdm(test_images):
            try:
                image = self.image_processor.load_image(img_path)
                image = self.image_processor.preprocess_image(image)
                features = self.image_processor.extract_all_features(image)
                
                pred, prob = self.detector.predict_single(features, model_name)
                predictions.append(pred)
                probabilities.append(prob)
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                predictions.append(-1)  # Error indicator
                probabilities.append(0.0)
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        
        valid_indices = [i for i, p in enumerate(predictions) if p != -1]
        valid_predictions = [predictions[i] for i in valid_indices]
        valid_labels = [test_labels[i] for i in valid_indices]
        
        accuracy = accuracy_score(valid_labels, valid_predictions)
        report = classification_report(valid_labels, valid_predictions, output_dict=True)
        cm = confusion_matrix(valid_labels, valid_predictions)
        
        results = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': valid_predictions,
            'probabilities': [probabilities[i] for i in valid_indices],
            'true_labels': valid_labels
        }
        
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Confusion Matrix:\n{cm}")
        print(f"Classification Report:\n{classification_report(valid_labels, valid_predictions)}")
        
        return results
