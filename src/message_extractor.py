import cv2
import numpy as np
from typing import Optional, Tuple

class MessageExtractor:
    """Extract hidden messages from steganographic images"""
    
    def __init__(self):
        pass
    
    def extract_lsb_message(self, image: np.ndarray, message_length: int = None) -> Optional[str]:
        """Extract hidden message from LSB steganography"""
        # Ensure image is in integer format
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = (image * 255).astype(np.uint8)
        
        # Extract LSBs from the image
        flat_image = image.flatten()
        lsb_bits = []
        
        # Extract LSBs from each pixel
        for pixel in flat_image:
            lsb_bits.append(str(pixel & 1))
        
        # Convert bits to bytes
        binary_string = ''.join(lsb_bits)
        
        # If message length is specified, only extract that many bits
        if message_length:
            binary_string = binary_string[:message_length * 8]
        
        # Convert binary to text
        message = ""
        for i in range(0, len(binary_string), 8):
            if i + 8 <= len(binary_string):
                byte = binary_string[i:i+8]
                try:
                    char = chr(int(byte, 2))
                    # Stop at null terminator or non-printable character
                    if char == '\x00' or ord(char) < 32 or ord(char) > 126:
                        break
                    message += char
                except:
                    break
        
        return message if message else None
    
    def extract_random_lsb_message(self, image: np.ndarray) -> Optional[str]:
        """Extract message from random LSB steganography"""
        # For random LSB, we need to try different patterns
        # This is a simplified approach - in reality, we'd need to know the random seed
        
        # Try extracting from first 1000 pixels (common for hidden messages)
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = (image * 255).astype(np.uint8)
        
        flat_image = image.flatten()[:1000]  # Check first 1000 pixels
        lsb_bits = []
        
        for pixel in flat_image:
            lsb_bits.append(str(pixel & 1))
        
        binary_string = ''.join(lsb_bits)
        
        # Try to find readable text
        message = ""
        for i in range(0, len(binary_string), 8):
            if i + 8 <= len(binary_string):
                byte = binary_string[i:i+8]
                try:
                    char = chr(int(byte, 2))
                    if char == '\x00' or ord(char) < 32 or ord(char) > 126:
                        if len(message) > 5:  # Only break if we have some readable text
                            break
                        else:
                            continue
                    message += char
                except:
                    continue
        
        return message if len(message) > 5 else None
    
    def analyze_steganography_type(self, image: np.ndarray) -> Tuple[str, Optional[str]]:
        """Analyze image and extract message if steganography is detected"""
        # Ensure image is in integer format
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = (image * 255).astype(np.uint8)
        
        # Try different extraction methods
        extracted_message = None
        stego_type = "None detected"
        
        # Method 1: Standard LSB extraction
        message1 = self.extract_lsb_message(image)
        if message1 and len(message1) > 3:
            extracted_message = message1
            stego_type = "LSB Steganography"
        
        # Method 2: Random LSB extraction
        if not extracted_message:
            message2 = self.extract_random_lsb_message(image)
            if message2 and len(message2) > 3:
                extracted_message = message2
                stego_type = "Random LSB Steganography"
        
        # Method 3: Try different message lengths
        if not extracted_message:
            for length in [50, 100, 200, 500]:
                message3 = self.extract_lsb_message(image, message_length=length)
                if message3 and len(message3) > 3:
                    extracted_message = message3
                    stego_type = f"LSB Steganography ({length} chars)"
                    break
        
        return stego_type, extracted_message
    
    def get_lsb_statistics(self, image: np.ndarray) -> dict:
        """Get LSB statistics to help detect steganography"""
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = (image * 255).astype(np.uint8)
        
        flat_image = image.flatten()
        
        # Count LSB values
        lsb_zeros = np.sum(flat_image & 1 == 0)
        lsb_ones = np.sum(flat_image & 1 == 1)
        
        # Calculate LSB randomness
        lsb_ratio = lsb_ones / len(flat_image)
        
        # Adjacent pixel LSB correlation
        lsb_array = (flat_image & 1).astype(int)
        if len(lsb_array) > 1:
            correlation = np.corrcoef(lsb_array[:-1], lsb_array[1:])[0, 1]
            if np.isnan(correlation):
                correlation = 0
        else:
            correlation = 0
        
        return {
            'total_pixels': len(flat_image),
            'lsb_zeros': int(lsb_zeros),
            'lsb_ones': int(lsb_ones),
            'lsb_ratio': float(lsb_ratio),
            'adjacent_correlation': float(correlation),
            'potential_steganography': abs(lsb_ratio - 0.5) > 0.1 or abs(correlation) > 0.1
        }
