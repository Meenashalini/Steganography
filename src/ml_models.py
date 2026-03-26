import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import pickle
import os
from typing import Tuple, Dict, Any

class SteganographyDetector:
    """Machine learning models for steganography detection"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_names = None
        
    def prepare_data(self, features: np.ndarray, labels: np.ndarray, 
                    test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """Prepare training and testing data"""
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=test_size, 
            random_state=random_state, stratify=labels
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, scaler
    
    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray,
                           optimize: bool = True) -> RandomForestClassifier:
        """Train Random Forest classifier"""
        if optimize:
            # Hyperparameter optimization
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            rf = RandomForestClassifier(random_state=42)
            grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            
            model = grid_search.best_estimator_
            print(f"Best RF params: {grid_search.best_params_}")
        else:
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train, y_train)
        
        self.models['random_forest'] = model
        return model
    
    def train_svm(self, X_train: np.ndarray, y_train: np.ndarray,
                  optimize: bool = True) -> SVC:
        """Train Support Vector Machine classifier"""
        if optimize:
            param_grid = {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto'],
                'kernel': ['rbf', 'linear']
            }
            
            svm = SVC(random_state=42)
            grid_search = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            
            model = grid_search.best_estimator_
            print(f"Best SVM params: {grid_search.best_params_}")
        else:
            model = SVC(
                C=1.0,
                kernel='rbf',
                gamma='scale',
                probability=True,
                random_state=42
            )
            model.fit(X_train, y_train)
        
        self.models['svm'] = model
        return model
    
    def train_logistic_regression(self, X_train: np.ndarray, y_train: np.ndarray,
                                 optimize: bool = True) -> LogisticRegression:
        """Train Logistic Regression classifier"""
        if optimize:
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
            
            lr = LogisticRegression(random_state=42, max_iter=1000)
            grid_search = GridSearchCV(lr, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            
            model = grid_search.best_estimator_
            print(f"Best LR params: {grid_search.best_params_}")
        else:
            model = LogisticRegression(
                C=1.0,
                penalty='l2',
                solver='liblinear',
                random_state=42,
                max_iter=1000
            )
            model.fit(X_train, y_train)
        
        self.models['logistic_regression'] = model
        return model
    
    def evaluate_model(self, model, X_test: np.ndarray, y_test: np.ndarray,
                      model_name: str = "Model") -> Dict[str, Any]:
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        y_proba = None
        
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_test, y_test, cv=5, scoring='accuracy')
        
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_proba
        }
        
        print(f"\n{model_name} Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        print(f"Confusion Matrix:\n{cm}")
        print(f"Classification Report:\n{classification_report(y_test, y_pred)}")
        
        return results
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray,
                        scaler: StandardScaler, optimize: bool = False) -> Dict[str, Any]:
        """Train all models and return results"""
        self.scalers['standard'] = scaler
        
        results = {}
        
        # Train Random Forest
        rf_model = self.train_random_forest(X_train, y_train, optimize)
        results['random_forest'] = self.evaluate_model(rf_model, X_test, y_test, "Random Forest")
        
        # Train SVM
        svm_model = self.train_svm(X_train, y_train, optimize)
        results['svm'] = self.evaluate_model(svm_model, X_test, y_test, "SVM")
        
        # Train Logistic Regression
        lr_model = self.train_logistic_regression(X_train, y_train, optimize)
        results['logistic_regression'] = self.evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
        
        return results
    
    def predict_single(self, image_features: np.ndarray, model_name: str = 'random_forest') -> Tuple[int, float]:
        """Predict single image"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained")
        
        # Scale features
        if 'standard' in self.scalers:
            features_scaled = self.scalers['standard'].transform(image_features.reshape(1, -1))
        else:
            features_scaled = image_features.reshape(1, -1)
        
        model = self.models[model_name]
        prediction = model.predict(features_scaled)[0]
        probability = None
        
        if hasattr(model, 'predict_proba'):
            probability = model.predict_proba(features_scaled)[0, 1]
        
        return prediction, probability
    
    def get_feature_importance(self, model_name: str = 'random_forest') -> np.ndarray:
        """Get feature importance from tree-based models"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained")
        
        model = self.models[model_name]
        if hasattr(model, 'feature_importances_'):
            return model.feature_importances_
        else:
            return None
    
    def save_model(self, model_name: str, filepath: str):
        """Save trained model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained")
        
        model_data = {
            'model': self.models[model_name],
            'scaler': self.scalers.get('standard'),
            'feature_names': self.feature_names
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model {model_name} saved to {filepath}")
    
    def load_model(self, filepath: str, model_name: str):
        """Load trained model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.models[model_name] = model_data['model']
        if model_data['scaler']:
            self.scalers['standard'] = model_data['scaler']
        self.feature_names = model_data.get('feature_names')
        
        print(f"Model {model_name} loaded from {filepath}")
    
    def ensemble_predict(self, image_features: np.ndarray) -> Tuple[int, float]:
        """Ensemble prediction using all available models"""
        if not self.models:
            raise ValueError("No models trained")
        
        predictions = []
        probabilities = []
        
        # Scale features
        if 'standard' in self.scalers:
            features_scaled = self.scalers['standard'].transform(image_features.reshape(1, -1))
        else:
            features_scaled = image_features.reshape(1, -1)
        
        for name, model in self.models.items():
            pred = model.predict(features_scaled)[0]
            predictions.append(pred)
            
            if hasattr(model, 'predict_proba'):
                prob = model.predict_proba(features_scaled)[0, 1]
                probabilities.append(prob)
        
        # Majority voting for final prediction
        final_prediction = max(set(predictions), key=predictions.count)
        
        # Average probability
        final_probability = np.mean(probabilities) if probabilities else None
        
        return final_prediction, final_probability
