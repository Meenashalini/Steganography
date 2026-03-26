import cv2
import numpy as np
from typing import Tuple, List
import os

class ImageProcessor:
    """Handle image loading, preprocessing, and feature extraction"""
    
    def __init__(self):
        self.target_size = (256, 256)
    
    def load_image(self, image_path: str) -> np.ndarray:
        """Load and validate image"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for feature extraction"""
        # Resize to standard size
        image = cv2.resize(image, self.target_size)
        
        # Normalize pixel values
        image = image.astype(np.float32) / 255.0
        
        return image
    
    def extract_pixel_features(self, image: np.ndarray) -> np.ndarray:
        """Extract basic pixel-level features"""
        # Convert to grayscale for some features
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        
        features = []
        
        # Basic statistics
        features.extend([
            np.mean(image),           # Mean RGB values
            np.std(image),            # Standard deviation
            np.min(image),            # Min values
            np.max(image),            # Max values
        ])
        
        # Histogram features
        hist_r = cv2.calcHist([image], [0], None, [64], [0, 1])
        hist_g = cv2.calcHist([image], [1], None, [64], [0, 1])
        hist_b = cv2.calcHist([image], [2], None, [64], [0, 1])
        
        features.extend(hist_r.flatten())
        features.extend(hist_g.flatten())
        features.extend(hist_b.flatten())
        
        # Texture features (simplified)
        features.extend([
            np.mean(gray),            # Grayscale mean
            np.std(gray),             # Grayscale std
            cv2.Laplacian(gray, cv2.CV_64F).var(),  # Laplacian variance
        ])
        
        # Edge features
        edges = cv2.Canny(gray, 50, 150)
        features.extend([
            np.sum(edges) / (gray.shape[0] * gray.shape[1]),  # Edge density
        ])
        
        return np.array(features)
    
    def extract_advanced_features(self, image: np.ndarray) -> np.ndarray:
        """Extract more sophisticated steganalysis features"""
        # Convert to different color spaces
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        yuv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2YUV)
        hsv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        
        features = []
        
        # LSB analysis features
        features.extend(self._extract_lsb_features(image))
        
        # Wavelet-like features (simplified)
        features.extend(self._extract_wavelet_features(gray))
        
        # Co-occurrence matrix features
        features.extend(self._extract_cooccurrence_features(gray))
        
        # Color space features
        features.extend([
            np.mean(yuv[:,:,0]), np.std(yuv[:,:,0]),  # Y channel
            np.mean(yuv[:,:,1]), np.std(yuv[:,:,1]),  # U channel
            np.mean(yuv[:,:,2]), np.std(yuv[:,:,2]),  # V channel
            np.mean(hsv[:,:,0]), np.std(hsv[:,:,0]),  # H channel
            np.mean(hsv[:,:,1]), np.std(hsv[:,:,1]),  # S channel
            np.mean(hsv[:,:,2]), np.std(hsv[:,:,2]),  # V channel
        ])
        
        return np.array(features)
    
    def _extract_lsb_features(self, image: np.ndarray) -> List[float]:
        """Extract LSB (Least Significant Bit) features"""
        lsb_features = []
        
        for channel in range(3):
            channel_data = (image[:,:,channel] * 255).astype(np.uint8)
            lsb = channel_data & 1  # Get LSB
            
            # LSB randomness
            lsb_features.append(np.mean(lsb))
            lsb_features.append(np.std(lsb))
            
            # Adjacent pixel correlation in LSB
            diff_h = np.diff(lsb, axis=1)
            diff_v = np.diff(lsb, axis=0)
            lsb_features.append(np.mean(diff_h))
            lsb_features.append(np.mean(diff_v))
        
        return lsb_features
    
    def _extract_wavelet_features(self, gray: np.ndarray) -> List[float]:
        """Extract wavelet-like features using simple filters"""
        features = []
        
        # Simple horizontal and vertical differences
        h_diff = np.diff(gray, axis=1)
        v_diff = np.diff(gray, axis=0)
        
        features.extend([
            np.mean(np.abs(h_diff)),
            np.std(h_diff),
            np.mean(np.abs(v_diff)),
            np.std(v_diff),
        ])
        
        # Diagonal differences
        diag_diff = np.diff(np.diff(gray, axis=1), axis=0)
        features.extend([
            np.mean(np.abs(diag_diff)),
            np.std(diag_diff),
        ])
        
        return features
    
    def _extract_cooccurrence_features(self, gray: np.ndarray) -> List[float]:
        """Extract co-occurrence matrix features"""
        features = []
        
        # Simplified co-occurrence for adjacent pixels
        h_pairs = np.column_stack((gray[:,:-1].flatten(), gray[:,1:].flatten()))
        v_pairs = np.column_stack((gray[:-1,:].flatten(), gray[1:,:].flatten()))
        
        # Calculate correlation for horizontal and vertical pairs
        h_corr = np.corrcoef(h_pairs.T)[0,1] if h_pairs.shape[0] > 1 else 0
        v_corr = np.corrcoef(v_pairs.T)[0,1] if v_pairs.shape[0] > 1 else 0
        
        features.extend([
            h_corr if not np.isnan(h_corr) else 0,
            v_corr if not np.isnan(v_corr) else 0,
        ])
        
        return features
    
    def extract_all_features(self, image: np.ndarray) -> np.ndarray:
        """Extract all features and combine them"""
        pixel_features = self.extract_pixel_features(image)
        advanced_features = self.extract_advanced_features(image)
        
        return np.concatenate([pixel_features, advanced_features])
