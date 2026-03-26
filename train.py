#!/usr/bin/env python3
"""
Training script for steganography detection system
"""

import os
import sys
import argparse

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.trainer import DatasetTrainer

def main():
    parser = argparse.ArgumentParser(description='Train steganography detection models')
    parser.add_argument('--samples', type=int, default=200, 
                       help='Number of sample images to generate (default: 200)')
    parser.add_argument('--optimize', action='store_true',
                       help='Enable hyperparameter optimization (slower)')
    parser.add_argument('--data-dir', type=str, default='data/processed',
                       help='Directory to store processed data')
    parser.add_argument('--model-dir', type=str, default='models',
                       help='Directory to save trained models')
    
    args = parser.parse_args()
    
    print("🚀 Starting Steganography Detection Training")
    print("=" * 50)
    
    # Initialize trainer
    trainer = DatasetTrainer()
    
    # Create sample dataset
    print(f"\n📊 Creating dataset with {args.samples} samples...")
    features, labels = trainer.create_sample_dataset(
        num_samples=args.samples,
        output_dir=args.data_dir
    )
    
    print(f"✅ Dataset created:")
    print(f"   - Total samples: {len(labels)}")
    print(f"   - Feature dimension: {features.shape[1]}")
    print(f"   - Clean images: {sum(1 for label in labels if label == 0)}")
    print(f"   - Stego images: {sum(1 for label in labels if label == 1)}")
    
    # Train models
    print(f"\n🤖 Training machine learning models...")
    print(f"   - Optimization: {'Enabled' if args.optimize else 'Disabled'}")
    print(f"   - Model directory: {args.model_dir}")
    
    results = trainer.train_model_pipeline(
        features=features,
        labels=labels,
        model_dir=args.model_dir,
        optimize=args.optimize
    )
    
    # Display final results
    print("\n📈 Training Results Summary:")
    print("-" * 30)
    for model_name, result in results.items():
        print(f"{model_name:20} | Accuracy: {result['accuracy']:.4f} | CV: {result['cv_mean']:.4f}±{result['cv_std']:.4f}")
    
    print("\n✅ Training completed successfully!")
    print(f"\n🎯 Next steps:")
    print(f"1. Run the web app: streamlit run app.py")
    print(f"2. Load the model in the sidebar")
    print(f"3. Upload images for steganography detection")
    
    # Find best model
    best_model = max(results.keys(), key=lambda k: results[k]['accuracy'])
    print(f"\n🏆 Best performing model: {best_model} (Accuracy: {results[best_model]['accuracy']:.4f})")

if __name__ == "__main__":
    main()
