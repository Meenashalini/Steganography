import os
import cv2
import numpy as np
from flask import Flask, render_template, request, send_from_directory
from stegano import lsb
import joblib
from PIL import Image
from datetime import datetime
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model (for fallback only)
model = joblib.load('model/stego_ml_model.pkl')


# ======================
# FEATURE EXTRACTION (used only as fallback)
# ======================
def extract_features(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist = hist.flatten() / np.sum(hist)
    mean = np.mean(img)
    std = np.std(img)
    return np.hstack([hist, mean, std])


# ======================
# ANALYZE IMAGE — FIXED & ROBUST DETECTION
# ======================
def analyze_image(image_path):
    # STEP 1: ALWAYS try LSB reveal first (this is deterministic and works on ANY image we embedded)
    try:
        message = lsb.reveal(image_path)
        if message and str(message).strip():          # message exists and is not empty
            return "✅ Hidden message detected!", str(message)
    except Exception:
        pass  # Not an LSB stego image or corrupted

    # STEP 2: If no LSB message found, fall back to ML model (for unknown stego methods)
    features = extract_features(image_path)
    if features is None:
        return "Error loading image", ""

    prediction = model.predict(features.reshape(1, -1))[0]

    if prediction == 1:
        return "⚠️ Possible steganography detected (but no readable LSB message)", ""
    else:
        return "❌ No hidden message detected", ""


# ======================
# EMBED MESSAGE (LSB Hiding) — No changes needed, but improved safety
# ======================
def embed_message(cover_path, secret_message):
    try:
        # Hide message using LSB
        stego_img = lsb.hide(cover_path, secret_message)
        
        # Create unique filename
        original_name = os.path.basename(cover_path)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        stego_name = f"stego_{timestamp}_{original_name}"
        
        # Force .png extension (best for LSB)
        if not stego_name.lower().endswith('.png'):
            stego_name = os.path.splitext(stego_name)[0] + '.png'
        
        stego_path = os.path.join(app.config['UPLOAD_FOLDER'], stego_name)
        stego_img.save(stego_path)
        
        return stego_name
    except Exception as e:
        print("Embed error:", e)
        return None


# ======================
# ROUTES
# ======================
@app.route('/', methods=['GET', 'POST'])
def index():
    result = ""
    message = ""
    now = ""
    scroll_to_detect = False

    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            result = "⚠️ No file selected"
        else:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            result, message = analyze_image(filepath)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        scroll_to_detect = True

    return render_template('index.html',
                           result=result,
                           message=message,
                           now=now,
                           scroll_to_detect=scroll_to_detect)


@app.route('/embed', methods=['GET', 'POST'])
def embed():
    stego_filename = None
    original_filename = None
    message_hidden = False
    secret_message = ""

    if request.method == 'POST':
        file = request.files.get('cover_image')
        secret_message = request.form.get('secret_message', '').strip()

        if file and file.filename and secret_message:
            filename = secure_filename(file.filename)
            cover_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(cover_path)

            stego_filename = embed_message(cover_path, secret_message)

            if stego_filename:
                original_filename = filename
                message_hidden = True

    return render_template('embed.html',
                           stego_filename=stego_filename,
                           original_filename=original_filename,
                           message_hidden=message_hidden,
                           secret_message=secret_message)


@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


# ======================
# RUN
# ======================
if __name__ == '__main__':
    app.run(debug=True)