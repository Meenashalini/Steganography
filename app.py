import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import sys

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.image_processor import ImageProcessor
from src.ml_models import SteganographyDetector
from src.message_extractor import MessageExtractor

# Page configuration
st.set_page_config(
    page_title="Steganography Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .result-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .clean-result {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .stego-result {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
    }
    .info-box {
        background-color: #e7f3ff;
        border: 1px solid #b3d9ff;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'image_processor' not in st.session_state:
    st.session_state.image_processor = ImageProcessor()
if 'detector' not in st.session_state:
    st.session_state.detector = SteganographyDetector()
if 'message_extractor' not in st.session_state:
    st.session_state.message_extractor = MessageExtractor()

def load_model():
    """Load the trained model"""
    model_path = "models/random_forest_balanced_model.pkl"
    
    if os.path.exists(model_path):
        try:
            st.session_state.detector.load_model(model_path, 'random_forest')
            st.session_state.model_loaded = True
            return True
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
    else:
        st.warning("Model not found. Please train the model first.")
        return False

def process_uploaded_image(uploaded_file):
    """Process uploaded image and make prediction"""
    try:
        # Reset file pointer to beginning
        uploaded_file.seek(0)
        
        # Read image using PIL first, then convert to OpenCV format
        from PIL import Image
        pil_image = Image.open(uploaded_file)
        
        # Convert PIL to OpenCV format
        image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        if image is None:
            st.error("Could not read the uploaded image. Please try a different file.")
            return None, None
        
        # Convert RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        processed_image = st.session_state.image_processor.preprocess_image(image)
        
        # Extract features
        features = st.session_state.image_processor.extract_all_features(processed_image)
        
        # Make prediction using the best model
        prediction, probability = st.session_state.detector.predict_single(features, 'random_forest')
        
        # Extract hidden message if steganography detected
        extracted_message = None
        stego_type = None
        if prediction == 1:
            stego_type, extracted_message = st.session_state.message_extractor.analyze_steganography_type(image)
        
        return image, (prediction, probability, extracted_message, stego_type)
        
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return None, None

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Steganography Detection System</h1>', unsafe_allow_html=True)
    
    # Introduction
    st.markdown("""
    <div class="info-box">
        <strong>🚀 About this system:</strong><br>
        This AI-powered system detects hidden messages in images using advanced machine learning techniques.
        Upload an image to analyze whether it contains steganographic content.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.markdown('<h2 class="sub-header">⚙️ Settings</h2>', unsafe_allow_html=True)
    
    # Model loading
    if not st.session_state.model_loaded:
        if st.sidebar.button("🔄 Load Model", type="primary"):
            with st.spinner("Loading model..."):
                if load_model():
                    st.sidebar.success("✅ Model loaded successfully!")
                else:
                    st.sidebar.error("❌ Failed to load model")
    else:
        st.sidebar.success("✅ Model is loaded")
        if st.sidebar.button("🔄 Reload Model"):
            st.session_state.model_loaded = False
            st.rerun()
    
    # Main content
    if st.session_state.model_loaded:
        # File upload
        st.markdown('<h2 class="sub-header">📤 Upload Image</h2>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose an image file...",
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
            help="Supported formats: PNG, JPG, JPEG, BMP, TIFF"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("**Original Image:**")
                image = Image.open(uploaded_file)
                st.image(image, use_container_width=True)
                
                # Image info
                st.markdown("**Image Information:**")
                st.info(f"""
                - **Filename:** {uploaded_file.name}
                - **Size:** {image.size[0]} × {image.size[1]} pixels
                - **Format:** {image.format}
                """)
            
            with col2:
                st.markdown("**Analysis Results:**")
                
                with st.spinner("Analyzing image..."):
                    processed_image, result_data = process_uploaded_image(uploaded_file)
                
                if processed_image is not None:
                    prediction, probability, extracted_message, stego_type = result_data
                    # Display result
                    if prediction == 0:
                        st.markdown(f"""
                        <div class="result-box clean-result">
                            <h3>✅ CLEAN IMAGE</h3>
                            <p><strong>Confidence:</strong> {(1-probability)*100:.2f}%</p>
                            <p>No steganographic content detected.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="result-box stego-result">
                            <h3>⚠️ STEGANOGRAPHY DETECTED</h3>
                            <p><strong>Confidence:</strong> {probability*100:.2f}%</p>
                            <p><strong>Type:</strong> {stego_type}</p>
                            <p>Hidden content detected in this image!</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Display extracted message
                        if extracted_message:
                            st.markdown("""
                            <div class="info-box">
                                <h3>🔓 Extracted Hidden Message:</h3>
                                <p><strong>Message:</strong> <code>{}</code></p>
                            </div>
                            """.format(extracted_message))
                        else:
                            st.warning("⚠️ Steganography detected but message could not be extracted. The hidden data may be encrypted or use an unknown technique.")
                    
                    # Probability meter
                    st.markdown("**Detection Confidence:**")
                    if probability is not None:
                        if prediction == 0:
                            confidence = (1 - probability) * 100
                        else:
                            confidence = probability * 100
                        
                        # Progress bar
                        st.progress(confidence / 100)
                        st.write(f"Confidence: {confidence:.2f}%")
                    
                    # Feature information
                    with st.expander("🔬 Technical Details"):
                        st.markdown("**Feature Analysis:**")
                        st.info("""
                        - **Pixel Statistics:** Mean, variance, min/max values
                        - **Histogram Features:** Color distribution analysis
                        - **Texture Features:** Laplacian variance, edge density
                        - **LSB Analysis:** Least Significant Bit patterns
                        - **Wavelet Features:** Frequency domain analysis
                        - **Co-occurrence Features:** Spatial relationships
                        """)
                        
                        if probability is not None:
                            st.markdown("**Model Prediction Details:**")
                            st.json({
                                "Predicted Class": "Steganography" if prediction == 1 else "Clean",
                                "Probability (Stego)": f"{probability:.4f}",
                                "Probability (Clean)": f"{1-probability:.4f}",
                                "Model Used": "Random Forest (Balanced)"
                            })
        
        # Sample images section
        st.markdown("---")
        st.markdown('<h2 class="sub-header">🎯 Test with Sample Images</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📷 Generate Clean Sample"):
                # Generate random clean image
                sample_image = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
                sample_pil = Image.fromarray(sample_image)
                
                st.image(sample_pil, caption="Sample Clean Image", use_container_width=True)
                
                # Analyze sample
                processed_image = st.session_state.image_processor.preprocess_image(sample_image.astype(np.float32) / 255.0)
                features = st.session_state.image_processor.extract_all_features(processed_image)
                prediction, probability = st.session_state.detector.predict_single(features, 'random_forest')
                
                if prediction == 0:
                    st.success("✅ Correctly identified as Clean")
                else:
                    st.error("❌ Incorrectly identified as Stego")
        
        with col2:
            if st.button("🔐 Generate Stego Sample"):
                # Generate stego image
                clean_image = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
                from src.steganography import SteganographySimulator
                stego_sim = SteganographySimulator()
                stego_image = stego_sim.lsb_steganography(clean_image.astype(np.float32) / 255.0)
                stego_pil = Image.fromarray((stego_image * 255).astype(np.uint8))
                
                st.image(stego_pil, caption="Sample Stego Image", use_container_width=True)
                
                # Analyze sample
                processed_image = st.session_state.image_processor.preprocess_image(stego_image)
                features = st.session_state.image_processor.extract_all_features(processed_image)
                prediction, probability = st.session_state.detector.predict_single(features, 'random_forest')
                
                if prediction == 1:
                    st.success("✅ Correctly identified as Steganography")
                else:
                    st.error("❌ Incorrectly identified as Clean")
    
    else:
        # Model not loaded - show instructions
        st.markdown("""
        <div class="info-box">
            <h3>🚀 Getting Started</h3>
            <p>To use this steganography detection system:</p>
            <ol>
                <li>First, you need to train a machine learning model</li>
                <li>Use the training script to create and train models</li>
                <li>Load the trained model using the sidebar button</li>
                <li>Upload images for steganography detection</li>
            </ol>
            
            <h4>📋 Training Instructions:</h4>
            <p>Run the following command to train a model:</p>
            <code>python train.py</code>
            
            <p>This will create a sample dataset and train the detection models.</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🔍 Steganography Detection System | Built with Machine Learning</p>
        <p>Uses Random Forest, SVM, and Logistic Regression classifiers</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
