#!/usr/bin/env python3
"""
Balanced training script for realistic steganography detection
"""

import os
import sys
import argparse

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.balanced_trainer import BalancedDatasetTrainer

def main():
    parser = argparse.ArgumentParser(description='Balanced steganography detection training')
    parser.add_argument('--samples', type=int, default=400, 
                       help='Number of sample images to generate (default: 400)')
    parser.add_argument('--data-dir', type=str, default='data/processed',
                       help='Directory to store processed data')
    parser.add_argument('--model-dir', type=str, default='models',
                       help='Directory to save trained models')
    
    args = parser.parse_args()
    
    print("🚀 Starting Balanced Steganography Detection Training")
    print("=" * 60)
    
    # Initialize balanced trainer
    trainer = BalancedDatasetTrainer()
    
    # Create balanced dataset
    print(f"\n📊 Creating balanced dataset with {args.samples} samples...")
    features, labels = trainer.create_balanced_dataset(
        num_samples=args.samples,
        output_dir=args.data_dir
    )
    
    print(f"✅ Balanced dataset created:")
    print(f"   - Total samples: {len(labels)}")
    print(f"   - Feature dimension: {features.shape[1]}")
    print(f"   - Clean images: {sum(1 for label in labels if label == 0)}")
    print(f"   - Stego images: {sum(1 for label in labels if label == 1)}")
    print(f"   - Dataset type: Balanced realistic with subtle steganography")
    
    # Train models
    print(f"\n🤖 Training balanced machine learning models...")
    print(f"   - Model directory: {args.model_dir}")
    
    results = trainer.train_balanced_model_pipeline(
        features=features,
        labels=labels,
        model_dir=args.model_dir
    )
    
    # Display final results
    print("\n📈 Balanced Training Results Summary:")
    print("-" * 40)
    for model_name, result in results.items():
        print(f"{model_name:20} | Accuracy: {result['accuracy']:.4f} | CV: {result['cv_mean']:.4f}±{result['cv_std']:.4f}")
    
    print("\n✅ Balanced training completed successfully!")
    
    # Find best model
    best_model = max(results.keys(), key=lambda k: results[k]['accuracy'])
    print(f"\n🏆 Best performing balanced model: {best_model} (Accuracy: {results[best_model]['accuracy']:.4f})")
    
    # Update app.py to use balanced models
    print(f"\n📝 Updating app.py to use balanced models...")
    update_app_for_balanced_models(best_model)

def update_app_for_balanced_models(best_model: str):
    """Update app.py to use balanced models"""
    app_file = "app.py"
    
    # Read current app.py
    with open(app_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Update model path references
    content = content.replace('random_forest_enhanced_model.pkl', f'{best_model}_balanced_model.pkl')
    content = content.replace('logistic_regression_enhanced_model.pkl', f'{best_model}_balanced_model.pkl')
    content = content.replace('svm_enhanced_model.pkl', f'{best_model}_balanced_model.pkl')
    
    # Update display text
    content = content.replace('Random Forest (Enhanced)', f'{best_model.replace("_", " ").title()} (Balanced)')
    content = content.replace('Logistic Regression (Enhanced)', f'{best_model.replace("_", " ").title()} (Balanced)')
    content = content.replace('SVM (Enhanced)', f'{best_model.replace("_", " ").title()} (Balanced)')
    
    # Write updated app.py
    with open(app_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✅ Updated app.py to use {best_model} balanced model")

if __name__ == "__main__":
    main()
