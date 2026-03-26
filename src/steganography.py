import cv2
import numpy as np
import random
from typing import Tuple
import os

class SteganographySimulator:
    """Simulate steganography techniques for generating training data"""
    
    def __init__(self):
        self.seed = 42
        np.random.seed(self.seed)
        random.seed(self.seed)
    
    def lsb_steganography(self, image: np.ndarray, message: str = None, embedding_rate: float = 0.1) -> np.ndarray:
        """Implement LSB steganography"""
        # Ensure image is in integer format (0-255)
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = (image * 255).astype(np.uint8)
        
        if message is None:
            # Generate random message
            message = "This is a hidden message for testing purposes" * 10
        
        # Convert message to binary
        binary_message = ''.join(format(ord(char), '08b') for char in message)
        binary_message += '00000000'  # Add delimiter
        
        # Make a copy of the image
        stego_image = image.copy()
        
        # Flatten image for easier processing
        flat_image = stego_image.flatten()
        
        # Calculate how many pixels to modify based on embedding rate
        max_capacity = len(flat_image) // 8  # Max bits we can store
        bits_to_embed = min(len(binary_message), int(max_capacity * embedding_rate))
        
        # Embed message in LSBs
        for i in range(bits_to_embed):
            # Clear the LSB and set it to message bit
            flat_image[i] = (flat_image[i] & 0xFE) | int(binary_message[i])
        
        # Reshape back to original shape
        stego_image = flat_image.reshape(stego_image.shape)
        
        return stego_image
    
    def random_lsb_steganography(self, image: np.ndarray, embedding_rate: float = 0.05) -> np.ndarray:
        """Random LSB steganography for more realistic simulation"""
        # Ensure image is in integer format (0-255)
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = (image * 255).astype(np.uint8)
        
        stego_image = image.copy()
        flat_image = stego_image.flatten()
        
        # Calculate number of bits to modify
        num_bits = int(len(flat_image) * embedding_rate)
        
        # Randomly select positions to modify
        positions = random.sample(range(len(flat_image)), num_bits)
        
        for pos in positions:
            # Flip the LSB randomly
            flat_image[pos] = flat_image[pos] ^ 1  # XOR with 1 flips LSB
        
        # Reshape back
        stego_image = flat_image.reshape(stego_image.shape)
        
        return stego_image
    
    def dct_steganography(self, image: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Simple DCT-based steganography simulation"""
        # Convert to grayscale for DCT
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Apply DCT to 8x8 blocks
        stego_gray = gray.copy().astype(np.float32)
        h, w = gray.shape
        
        for i in range(0, h-7, 8):
            for j in range(0, w-7, 8):
                block = stego_gray[i:i+8, j:j+8]
                
                # Apply DCT
                dct_block = cv2.dct(block)
                
                # Modify mid-frequency coefficients (simple simulation)
                # Target coefficients that are less perceptible
                for di in range(2, 6):
                    for dj in range(2, 6):
                        if random.random() < 0.1:  # Randomly modify some coefficients
                            dct_block[di, dj] += strength * random.uniform(-1, 1)
                
                # Apply inverse DCT
                stego_gray[i:i+8, j:j+8] = cv2.idct(dct_block)
        
        # Convert back to original format
        stego_gray = np.clip(stego_gray, 0, 255).astype(np.uint8)
        
        if len(image.shape) == 3:
            stego_image = image.copy()
            stego_image[:, :, 0] = stego_gray
            return stego_image
        else:
            return stego_gray
    
    def adaptive_steganography(self, image: np.ndarray, embedding_rate: float = 0.1) -> np.ndarray:
        """Adaptive steganography that modifies complex regions more"""
        # Ensure image is in integer format (0-255)
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = (image * 255).astype(np.uint8)
        
        # Convert to grayscale for complexity analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Calculate local complexity (using variance)
        kernel_size = 3
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
        local_var = cv2.filter2D(gray.astype(np.float32), -1, kernel**2) - \
                   (cv2.filter2D(gray.astype(np.float32), -1, kernel))**2
        
        # Normalize complexity to [0, 1]
        local_var = (local_var - local_var.min()) / (local_var.max() - local_var.min() + 1e-8)
        
        stego_image = image.copy()
        flat_image = stego_image.flatten()
        flat_complexity = local_var.flatten()
        
        # Select pixels based on complexity (higher complexity = more likely to embed)
        num_bits = int(len(flat_image) * embedding_rate)
        
        # Weighted random selection based on complexity
        probabilities = flat_complexity / flat_complexity.sum()
        positions = np.random.choice(len(flat_image), num_bits, replace=False, p=probabilities)
        
        for pos in positions:
            # Modify LSB
            flat_image[pos] = flat_image[pos] ^ 1
        
        stego_image = flat_image.reshape(stego_image.shape)
        
        return stego_image
    
    def generate_stego_dataset(self, clean_images: list, output_dir: str, techniques: list = None) -> Tuple[list, list]:
        """Generate steganography dataset from clean images"""
        if techniques is None:
            techniques = ['lsb', 'random_lsb', 'dct', 'adaptive']
        
        os.makedirs(output_dir, exist_ok=True)
        stego_paths = []
        labels = []
        
        for img_path in clean_images:
            try:
                # Load image
                image = cv2.imread(img_path)
                if image is None:
                    continue
                
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Generate stego images using different techniques
                for technique in techniques:
                    if technique == 'lsb':
                        stego_img = self.lsb_steganography(image, embedding_rate=0.1)
                    elif technique == 'random_lsb':
                        stego_img = self.random_lsb_steganography(image, embedding_rate=0.05)
                    elif technique == 'dct':
                        stego_img = self.dct_steganography(image, strength=0.5)
                    elif technique == 'adaptive':
                        stego_img = self.adaptive_steganography(image, embedding_rate=0.1)
                    else:
                        continue
                    
                    # Save stego image
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    stego_filename = f"{base_name}_{technique}.png"
                    stego_path = os.path.join(output_dir, stego_filename)
                    
                    stego_bgr = cv2.cvtColor(stego_img, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(stego_path, stego_bgr)
                    
                    stego_paths.append(stego_path)
                    labels.append(1)  # 1 for stego
                    
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        
        return stego_paths, labels
    
    def create_training_pairs(self, clean_dir: str, stego_dir: str) -> Tuple[list, list]:
        """Create training pairs with labels"""
        clean_images = []
        stego_images = []
        
        # Get clean images
        for file in os.listdir(clean_dir):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                clean_images.append(os.path.join(clean_dir, file))
        
        # Get stego images
        for file in os.listdir(stego_dir):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                stego_images.append(os.path.join(stego_dir, file))
        
        # Create dataset
        image_paths = clean_images + stego_images
        labels = [0] * len(clean_images) + [1] * len(stego_images)  # 0=clean, 1=stego
        
        return image_paths, labels
