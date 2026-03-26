#!/usr/bin/env python3
"""
Enhanced training script for better steganography detection
"""

import os
import sys
import argparse

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.enhanced_trainer import EnhancedDatasetTrainer

def main():
    parser = argparse.ArgumentParser(description='Enhanced steganography detection training')
    parser.add_argument('--samples', type=int, default=300, 
                       help='Number of sample images to generate (default: 300)')
    parser.add_argument('--optimize', action='store_true', default=True,
                       help='Enable hyperparameter optimization (enabled by default)')
    parser.add_argument('--data-dir', type=str, default='data/processed',
                       help='Directory to store processed data')
    parser.add_argument('--model-dir', type=str, default='models',
                       help='Directory to save trained models')
    
    args = parser.parse_args()
    
    print("🚀 Starting Enhanced Steganography Detection Training")
    print("=" * 60)
    
    # Initialize enhanced trainer
    trainer = EnhancedDatasetTrainer()
    
    # Create enhanced dataset
    print(f"\n📊 Creating enhanced dataset with {args.samples} samples...")
    features, labels = trainer.create_realistic_dataset(
        num_samples=args.samples,
        output_dir=args.data_dir
    )
    
    print(f"✅ Enhanced dataset created:")
    print(f"   - Total samples: {len(labels)}")
    print(f"   - Feature dimension: {features.shape[1]}")
    print(f"   - Clean images: {sum(1 for label in labels if label == 0)}")
    print(f"   - Stego images: {sum(1 for label in labels if label == 1)}")
    print(f"   - Dataset type: Enhanced realistic with obvious steganography")
    
    # Train models with optimization
    print(f"\n🤖 Training enhanced machine learning models...")
    print(f"   - Optimization: {'Enabled' if args.optimize else 'Disabled'}")
    print(f"   - Model directory: {args.model_dir}")
    
    results = trainer.train_enhanced_model_pipeline(
        features=features,
        labels=labels,
        model_dir=args.model_dir,
        optimize=args.optimize
    )
    
    # Display final results
    print("\n📈 Enhanced Training Results Summary:")
    print("-" * 40)
    for model_name, result in results.items():
        print(f"{model_name:20} | Accuracy: {result['accuracy']:.4f} | CV: {result['cv_mean']:.4f}±{result['cv_std']:.4f}")
    
    print("\n✅ Enhanced training completed successfully!")
    print(f"\n🎯 Next steps:")
    print(f"1. Update the web app to use enhanced models")
    print(f"2. Run: streamlit run app.py")
    print(f"3. Load the enhanced model in the sidebar")
    print(f"4. Test with uploaded images")
    
    # Find best model
    best_model = max(results.keys(), key=lambda k: results[k]['accuracy'])
    print(f"\n🏆 Best performing enhanced model: {best_model} (Accuracy: {results[best_model]['accuracy']:.4f})")
    
    # Update app.py to use enhanced models
    print(f"\n📝 Updating app.py to use enhanced models...")
    update_app_for_enhanced_models(best_model)

def update_app_for_enhanced_models(best_model: str):
    """Update app.py to use enhanced models"""
    app_file = "app.py"
    
    # Read current app.py
    with open(app_file, 'r') as f:
        content = f.read()
    
    # Update model path references
    content = content.replace('random_forest_model.pkl', f'{best_model}_enhanced_model.pkl')
    content = content.replace('logistic_regression_model.pkl', f'{best_model}_enhanced_model.pkl')
    content = content.replace('svm_model.pkl', f'{best_model}_enhanced_model.pkl')
    
    # Update model name references
    content = content.replace("'random_forest'", f"'{best_model}'")
    content = content.replace("'logistic_regression'", f"'{best_model}'")
    content = content.replace("'svm'", f"'{best_model}'")
    
    # Update display text
    content = content.replace('"Random Forest"', f'"{best_model.replace("_", " ").title()}"')
    content = content.replace('"Logistic Regression"', f'"{best_model.replace("_", " ").title()}"')
    content = content.replace('"SVM"', f'"{best_model.replace("_", " ").title()}"')
    
    # Write updated app.py
    with open(app_file, 'w') as f:
        f.write(content)
    
    print(f"✅ Updated app.py to use {best_model} enhanced model")

if __name__ == "__main__":
    main()
