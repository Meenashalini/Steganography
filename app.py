import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import sys
import io

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.image_processor import ImageProcessor
from src.ml_models import SteganographyDetector

st.set_page_config(page_title="Steganography Detector", page_icon="🔍", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html,body,.stApp{background:#0f1117;color:#e2e8f0;font-family:'IBM Plex Sans',sans-serif;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:2rem 2.5rem;max-width:1150px;}
.page-title{font-size:2.2rem;font-weight:700;color:#f1f5f9;letter-spacing:-1px;margin-bottom:0.2rem;}
.page-sub{font-family:'IBM Plex Mono',monospace;font-size:0.8rem;color:#38bdf8;letter-spacing:2px;text-transform:uppercase;margin-bottom:2rem;}
.card{background:#1e2130;border:1px solid #2d3354;border-radius:14px;padding:1.6rem;margin-bottom:1.2rem;}
.card-label{font-family:'IBM Plex Mono',monospace;font-size:0.72rem;color:#38bdf8;letter-spacing:2px;text-transform:uppercase;margin-bottom:1rem;}
.detect-clean{background:#052e16;border:1.5px solid #16a34a;border-radius:12px;padding:1.4rem 1.6rem;margin:1rem 0;}
.detect-stego{background:#1c0a0a;border:1.5px solid #dc2626;border-radius:12px;padding:1.4rem 1.6rem;margin:1rem 0;}
.detect-warn{background:#1c150a;border:1.5px solid #ca8a04;border-radius:12px;padding:1.4rem 1.6rem;margin:1rem 0;}
.detect-title-clean{font-size:1.3rem;font-weight:700;color:#4ade80;margin-bottom:0.3rem;}
.detect-title-stego{font-size:1.3rem;font-weight:700;color:#f87171;margin-bottom:0.3rem;}
.detect-title-warn{font-size:1.3rem;font-weight:700;color:#fbbf24;margin-bottom:0.3rem;}
.detect-sub{font-size:0.88rem;color:#94a3b8;line-height:1.5;}
.extracted-box{background:#0d1117;border:1px solid #38bdf8;border-radius:10px;padding:1.2rem;margin:1rem 0;font-family:'IBM Plex Mono',monospace;font-size:0.9rem;color:#7dd3fc;word-break:break-word;white-space:pre-wrap;line-height:1.6;}
.extracted-label{font-family:'IBM Plex Mono',monospace;font-size:0.7rem;color:#38bdf8;letter-spacing:2px;text-transform:uppercase;margin-bottom:0.5rem;}
.meter-bg{background:#2d3354;border-radius:6px;height:8px;margin:0.6rem 0;overflow:hidden;}
.meter-fill-stego{height:100%;border-radius:6px;background:linear-gradient(90deg,#dc2626,#f87171);}
.meter-fill-clean{height:100%;border-radius:6px;background:linear-gradient(90deg,#16a34a,#4ade80);}
.meter-fill-warn{height:100%;border-radius:6px;background:linear-gradient(90deg,#ca8a04,#fbbf24);}
.stat-row{display:flex;justify-content:space-between;padding:0.5rem 0;border-bottom:1px solid #2d3354;font-size:0.85rem;}
.stat-row:last-child{border-bottom:none;}
.stat-key{color:#64748b;}
.stat-val{color:#e2e8f0;font-family:'IBM Plex Mono',monospace;}
.signal-yes{background:#052e16;border:1px solid #16a34a;border-radius:8px;padding:0.8rem;text-align:center;}
.signal-no{background:#1c0a0a;border:1px solid #dc2626;border-radius:8px;padding:0.8rem;text-align:center;}
.signal-na{background:#1a1a2e;border:1px solid #334155;border-radius:8px;padding:0.8rem;text-align:center;}
.signal-val-yes{color:#4ade80;font-weight:700;font-size:0.85rem;}
.signal-val-no{color:#f87171;font-weight:700;font-size:0.85rem;}
.signal-val-na{color:#94a3b8;font-weight:700;font-size:0.85rem;}
.signal-lbl{color:#64748b;font-size:0.72rem;margin-top:3px;}
.stButton>button{background:linear-gradient(135deg,#0369a1,#0284c7)!important;color:white!important;border:none!important;border-radius:10px!important;font-family:'IBM Plex Sans',sans-serif!important;font-weight:600!important;padding:0.55rem 1.4rem!important;width:100%!important;transition:all 0.2s!important;}
.stButton>button:hover{transform:translateY(-1px)!important;box-shadow:0 6px 18px rgba(2,132,199,0.35)!important;}
.stTabs [data-baseweb="tab-list"]{background:#1e2130!important;border-radius:10px!important;padding:0.3rem!important;gap:0.3rem!important;border:1px solid #2d3354!important;}
.stTabs [data-baseweb="tab"]{background:transparent!important;color:#64748b!important;border-radius:7px!important;font-family:'IBM Plex Sans',sans-serif!important;font-weight:600!important;}
.stTabs [aria-selected="true"]{background:#0284c7!important;color:white!important;}
.stFileUploader>div{background:#1e2130!important;border:2px dashed #2d3354!important;border-radius:12px!important;}
label{color:#94a3b8!important;font-size:0.85rem!important;}
.stSelectbox>div>div,.stTextInput>div>div>input,.stTextArea>div>div>textarea{background:#0f1117!important;border:1px solid #2d3354!important;color:#e2e8f0!important;border-radius:8px!important;font-family:'IBM Plex Mono',monospace!important;}
hr{border-color:#2d3354!important;margin:1.5rem 0!important;}
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# CORE FUNCTIONS
# ════════════════════════════════════════════════════════════════

def text_to_bits(text: str) -> list:
    bits = []
    for byte in text.encode('utf-8'):
        bits.extend([int(b) for b in format(byte, '08b')])
    bits.extend([0] * 8)  # null terminator
    return bits

def hide_message_lsb(img_array: np.ndarray, message: str) -> np.ndarray:
    """Embed message into LSB of Red channel."""
    stego = img_array.copy()
    bits = text_to_bits(message)
    h, w, _ = stego.shape
    flat = stego[:, :, 0].flatten().copy()
    if len(bits) > len(flat):
        raise ValueError(f"Message too long! Max ~{len(flat)//8} characters for this image.")
    for i, bit in enumerate(bits):
        flat[i] = (flat[i] & 0xFE) | bit
    stego[:, :, 0] = flat.reshape(h, w)
    return stego

def is_real_text(text: str, min_len: int = 8) -> tuple:
    """
    Strict validation: is this actually human-readable text?
    Fixes the bug where garbage unicode (ý û ÿ) passed the old isprintable() check.
    All 5 conditions must pass.
    """
    if len(text) < min_len:
        return False, 0.0
    # 1. Must be >92% strict ASCII (32-126) — rejects all garbage unicode
    ascii_count = sum(1 for c in text if 32 <= ord(c) <= 126)
    ascii_ratio = ascii_count / len(text)
    if ascii_ratio < 0.92:
        return False, 0.0
    # 2. Must have spaces (real sentences have spaces)
    space_ratio = text.count(' ') / len(text)
    if space_ratio < 0.05 or space_ratio > 0.40:
        return False, 0.0
    # 3. Must have enough letters
    letter_ratio = sum(1 for c in text if c.isalpha()) / len(text)
    if letter_ratio < 0.40:
        return False, 0.0
    # 4. Must form actual words
    words = text.split()
    if len(words) < 2:
        return False, 0.0
    valid_words = [w for w in words if 1 <= len(w) <= 20 and any(c.isalpha() for c in w)]
    word_ratio = len(valid_words) / max(len(words), 1)
    if word_ratio < 0.70:
        return False, 0.0
    confidence = ascii_ratio * 0.4 + letter_ratio * 0.3 + word_ratio * 0.3
    return True, confidence

def extract_bits_to_text(bits: list, max_chars: int = 2000) -> str:
    """Convert LSB bits → text. Stop at null byte. Reject non-ASCII inline."""
    chars = []
    for i in range(0, min(len(bits) - 7, max_chars * 8), 8):
        byte_val = int(''.join(map(str, bits[i:i+8])), 2)
        if byte_val == 0:
            break
        if 32 <= byte_val <= 126 or byte_val in (9, 10, 13):
            chars.append(chr(byte_val))
        else:
            chars.append('\x00')
    return ''.join(chars).strip('\x00')

def lsb_extract_text(img_array: np.ndarray, max_chars: int = 2000) -> list:
    """Extract hidden text from LSB of each channel + combined RGB. Returns validated results only."""
    results = []
    for ch in range(3):
        flat = img_array[:, :, ch].flatten()
        bits = [int(p) & 1 for p in flat[:max_chars * 8]]
        text = extract_bits_to_text(bits, max_chars)
        valid, conf = is_real_text(text)
        if valid:
            results.append((ch, text.strip(), conf))
    # Combined RGB
    r = (img_array[:, :, 0] & 1).flatten()
    g = (img_array[:, :, 1] & 1).flatten()
    b = (img_array[:, :, 2] & 1).flatten()
    combined = []
    for i in range(min(len(r), max_chars * 8 // 3)):
        combined += [int(r[i]), int(g[i]), int(b[i])]
    text = extract_bits_to_text(combined[:max_chars * 8], max_chars)
    valid, conf = is_real_text(text)
    if valid:
        results.append(('RGB', text.strip(), conf))
    return results

def statistical_analysis(img_array: np.ndarray) -> dict:
    """
    LSB steganalysis per channel.

    ROOT CAUSE of false positives on clean images:
    - Old threshold was 52% — too low; synthetic/gradient images score ~50-60% naturally
    - Old formula counted LSB deviation from 0.5 as suspicious, but clean images also
      have LSB ratio ≈ 0.5 due to natural even/odd pixel distribution

    FIX:
    - Weight chi-square more heavily (the real differentiator)
    - Raise threshold to 65%
    - Add yellow "slightly unusual" zone for 40-65% so users aren't misled
    """
    channel_names = ['Red', 'Green', 'Blue']
    results = {}

    for ch, name in enumerate(channel_names):
        flat = img_array[:, :, ch].flatten().astype(np.int32)
        lsbs = (flat & 1).astype(np.float64)
        total = len(lsbs)
        ones  = int(np.sum(lsbs))
        zeros = total - ones
        lsb_ratio = ones / total

        # Chi-square
        expected = total / 2.0
        chi_sq   = ((ones - expected)**2 + (zeros - expected)**2) / expected
        chi_norm = min(chi_sq / total * 1000, 100.0)

        # Run-length
        runs = 1 + int(np.sum(np.diff(lsbs.astype(np.int32)) != 0))
        expected_runs = (2.0 * ones * zeros / total) + 1
        run_ratio = runs / max(expected_runs, 1.0)

        # Pair analysis
        pairs      = flat[::2]
        pair_diff  = np.abs(np.diff(pairs))
        pair_score = float(np.mean(pair_diff < 2))

        # Scoring — chi is the most reliable signal
        lsb_dev = abs(lsb_ratio - 0.5)
        chi_suspicion  = max(0.0, 1.0 - chi_norm / 60.0)
        pair_suspicion = max(0.0, (pair_score - 0.45) / 0.35)
        lsb_suspicion  = max(0.0, 1.0 - lsb_dev / 0.03) if lsb_dev < 0.03 else 0.0

        suspicion = min(100.0,
            chi_suspicion  * 50 +
            pair_suspicion * 30 +
            lsb_suspicion  * 20
        )
        results[name] = {
            'lsb_ratio': lsb_ratio, 'chi_sq': chi_norm,
            'run_ratio': run_ratio, 'pair_score': pair_score,
            'suspicion': suspicion,
        }

    overall = float(np.mean([results[n]['suspicion'] for n in channel_names]))
    results['overall_suspicion']  = overall
    results['statistical_verdict'] = overall > 65   # raised from 52 → reduces false positives
    return results

def load_ml_model():
    for p in ["models/random_forest_balanced_model.pkl",
              "models/random_forest_enhanced_model.pkl",
              "models/random_forest_model.pkl"]:
        if os.path.exists(p):
            return p
    return None

# ════════════════════════════════════════════════════════════════
# SESSION STATE
# ════════════════════════════════════════════════════════════════
for key, val in [('model_loaded', False), ('processor', ImageProcessor()), ('detector', SteganographyDetector())]:
    if key not in st.session_state:
        st.session_state[key] = val

# ════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Model Status")
    model_path = load_ml_model()
    if model_path and not st.session_state.model_loaded:
        try:
            st.session_state.detector.load_model(model_path, 'random_forest')
            st.session_state.model_loaded = True
        except Exception as e:
            st.error(f"Auto-load failed: {e}")

    if st.session_state.model_loaded:
        st.success(f"✅ ML Model loaded\n`{model_path}`")
        if st.button("🔄 Reload Model"):
            st.session_state.model_loaded = False
            st.rerun()
    else:
        st.warning("⚠️ No ML model.\nRun: `python train_balanced.py`")
        if st.button("🔄 Try Load"):
            p = load_ml_model()
            if p:
                try:
                    st.session_state.detector.load_model(p, 'random_forest')
                    st.session_state.model_loaded = True
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    st.markdown("---")
    st.markdown("""
### 📋 How It Works
**2 Detection Methods:**
1. **ML Model** — Random Forest, 232 features
2. **Statistical** — Chi-square + LSB ratio + pair analysis

**Fix for clean images showing suspicious:**
Threshold raised from 52% → 65%. Yellow warning zone added for 40–65%.

**Hide & Test tab:**
Embed your own message → download PNG → upload back to verify ✅

**Model needs more training?**
Yes — run `python train_balanced.py --samples 1000` for better accuracy on real photos.
""")

# ════════════════════════════════════════════════════════════════
# HEADER + TABS
# ════════════════════════════════════════════════════════════════
st.markdown('<div class="page-title">🔍 Steganography Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Detect · Extract · Hide & Test · Statistical Analysis</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍  Detect + Extract", "🔐  Hide & Test", "📊  Statistical Analysis"])

# ════════════════════════════════════════════════════════════════
# TAB 1 — DETECT + EXTRACT
# ════════════════════════════════════════════════════════════════
with tab1:
    uploaded = st.file_uploader("Upload an image to analyze", type=['png','jpg','jpeg','bmp','tiff'],
                                key="detect_upload", help="⚠️ Use PNG — JPEG destroys LSB data!")
    if uploaded:
        pil_img   = Image.open(uploaded).convert('RGB')
        img_array = np.array(pil_img)
        img_cv    = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        h, w      = img_array.shape[:2]

        col_img, col_result = st.columns([1, 1.2])

        with col_img:
            st.markdown('<div class="card"><div class="card-label">📷 Uploaded Image</div>', unsafe_allow_html=True)
            st.image(pil_img, use_container_width=True)
            st.markdown(f"""
            <div class="stat-row"><span class="stat-key">Filename</span><span class="stat-val">{uploaded.name}</span></div>
            <div class="stat-row"><span class="stat-key">Dimensions</span><span class="stat-val">{w} × {h} px</span></div>
            <div class="stat-row"><span class="stat-key">Max LSB capacity</span><span class="stat-val">~{(w*h)//8} chars</span></div>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_result:
            # ML Detection
            st.markdown('<div class="card-label">🤖 ML MODEL DETECTION</div>', unsafe_allow_html=True)
            ml_prediction = None
            if st.session_state.model_loaded:
                try:
                    processed = st.session_state.processor.preprocess_image(img_cv.astype(np.float32)/255.0)
                    features  = st.session_state.processor.extract_all_features(processed)
                    ml_prediction, probability = st.session_state.detector.predict_single(features, 'random_forest')
                    if ml_prediction == 1:
                        conf = probability * 100
                        st.markdown(f'<div class="detect-stego"><div class="detect-title-stego">⚠️ STEGANOGRAPHY DETECTED</div><div class="detect-sub">ML model is <b>{conf:.1f}%</b> confident hidden data is present.</div><div class="meter-bg"><div class="meter-fill-stego" style="width:{conf}%"></div></div></div>', unsafe_allow_html=True)
                    else:
                        conf = (1 - probability) * 100
                        st.markdown(f'<div class="detect-clean"><div class="detect-title-clean">✅ IMAGE APPEARS CLEAN</div><div class="detect-sub">ML model is <b>{conf:.1f}%</b> confident this is a normal image.</div><div class="meter-bg"><div class="meter-fill-clean" style="width:{conf}%"></div></div></div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"ML error: {e}")
            else:
                st.info("⚠️ ML model not loaded — run `python train_balanced.py` first.")

            # Statistical Detection
            st.markdown('<div class="card-label" style="margin-top:1.2rem;">📊 STATISTICAL DETECTION</div>', unsafe_allow_html=True)
            stats        = statistical_analysis(img_array)
            stat_verdict = stats['statistical_verdict']
            stat_score   = stats['overall_suspicion']

            if stat_verdict:
                st.markdown(f'<div class="detect-stego"><div class="detect-title-stego">⚠️ SUSPICIOUS LSB PATTERNS</div><div class="detect-sub">Abnormal distribution. Suspicion: <b>{stat_score:.1f}%</b></div><div class="meter-bg"><div class="meter-fill-stego" style="width:{stat_score}%"></div></div></div>', unsafe_allow_html=True)
            elif stat_score > 40:
                st.markdown(f'<div class="detect-warn"><div class="detect-title-warn">🟡 SLIGHTLY UNUSUAL — LIKELY CLEAN</div><div class="detect-sub">Minor irregularities ({stat_score:.1f}%). Common in synthetic/gradient images. Probably clean.</div><div class="meter-bg"><div class="meter-fill-warn" style="width:{stat_score}%"></div></div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="detect-clean"><div class="detect-title-clean">✅ LSB PATTERNS NORMAL</div><div class="detect-sub">Natural LSB distribution. Score: <b>{stat_score:.1f}%</b></div><div class="meter-bg"><div class="meter-fill-clean" style="width:{100-stat_score}%"></div></div></div>', unsafe_allow_html=True)

        # Extraction
        st.markdown("---")
        st.markdown('<div class="card-label">🔓 HIDDEN MESSAGE EXTRACTION (LSB)</div>', unsafe_allow_html=True)
        with st.spinner("Scanning LSB bits for hidden text..."):
            extracted = lsb_extract_text(img_array)

        ch_names = {0:'Red channel', 1:'Green channel', 2:'Blue channel', 'RGB':'RGB combined'}
        if extracted:
            st.success(f"✅ Readable hidden text found in {len(extracted)} channel(s)!")
            for ch, text, conf in extracted:
                st.markdown(f'<div class="extracted-label">📨 {ch_names.get(ch, ch)} — confidence: {conf*100:.0f}%</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="extracted-box">{text[:1000]}</div>', unsafe_allow_html=True)
                if len(text) > 1000:
                    st.caption(f"Showing first 1000 of {len(text)} characters")
        else:
            st.info("**No readable text found.** The image is likely clean, or data is encrypted/uses non-LSB method.")

        # Final Verdict
        st.markdown("---")
        st.markdown('<div class="card-label">🏁 FINAL VERDICT</div>', unsafe_allow_html=True)
        ml_stego   = (ml_prediction == 1) if ml_prediction is not None else None
        text_found = len(extracted) > 0
        signals    = sum([ml_stego == True, stat_verdict, text_found])

        if signals >= 2:
            st.markdown('<div class="detect-stego"><div class="detect-title-stego">🚨 HIGH CONFIDENCE: STEGANOGRAPHY PRESENT</div><div class="detect-sub">Multiple detection methods agree — hidden data very likely present.</div></div>', unsafe_allow_html=True)
        elif signals == 1:
            st.markdown('<div class="detect-warn"><div class="detect-title-warn">⚠️ POSSIBLE — INCONCLUSIVE</div><div class="detect-sub">Only one signal found. May be clean or contain encrypted/non-LSB data.</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="detect-clean"><div class="detect-title-clean">✅ CLEAN — NO HIDDEN DATA</div><div class="detect-sub">All methods agree: normal image with no steganographic content.</div></div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        def signal_box(col, label, val):
            if val is True:
                col.markdown(f'<div class="signal-yes"><div class="signal-val-yes">✅ YES</div><div class="signal-lbl">{label}</div></div>', unsafe_allow_html=True)
            elif val is False:
                col.markdown(f'<div class="signal-no"><div class="signal-val-no">❌ NO</div><div class="signal-lbl">{label}</div></div>', unsafe_allow_html=True)
            else:
                col.markdown(f'<div class="signal-na"><div class="signal-val-na">— N/A</div><div class="signal-lbl">{label}</div></div>', unsafe_allow_html=True)

        signal_box(c1, "ML Model → Stego", ml_stego)
        signal_box(c2, "Stats → Suspicious", stat_verdict)
        signal_box(c3, "Text Extracted", text_found if text_found else False)

    else:
        st.markdown('<div class="card" style="text-align:center;padding:3rem;"><div style="font-size:3rem;margin-bottom:1rem;">🖼️</div><div style="font-size:1.1rem;color:#94a3b8;">Upload an image above to start analysis</div><div style="font-size:0.85rem;color:#475569;margin-top:0.5rem;">Use PNG format — JPEG destroys hidden LSB data</div></div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# TAB 2 — HIDE & TEST
# ════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="card"><div class="card-label">ℹ️ Purpose of this tab</div><div style="color:#94a3b8;font-size:0.9rem;line-height:1.7;">Use this to <b style="color:#e2e8f0;">embed a secret message</b> into any PNG image, then upload the result to the <b style="color:#e2e8f0;">Detect + Extract</b> tab to confirm your model correctly finds and reads it. This is how you test model accuracy end-to-end.</div></div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown('<div class="card-label">📁 Step 1 — Upload Cover Image (PNG)</div>', unsafe_allow_html=True)
        cover_file = st.file_uploader("PNG image to hide message inside", type=['png','bmp'], key="hide_upload")

        st.markdown('<div class="card-label" style="margin-top:1rem;">✉️ Step 2 — Type Your Secret Message</div>', unsafe_allow_html=True)
        secret_msg = st.text_area("Secret message", placeholder="e.g. This is a hidden message for testing!", height=120, key="secret_msg", label_visibility="collapsed")

        if cover_file and secret_msg:
            arr = np.array(Image.open(cover_file).convert('RGB'))
            max_c = arr.shape[0] * arr.shape[1] // 8
            rem   = max_c - len(secret_msg)
            color = "#4ade80" if rem > 0 else "#f87171"
            st.markdown(f'<div style="font-family:monospace;font-size:0.8rem;color:{color};">Chars used: {len(secret_msg)} / {max_c} | Remaining: {rem}</div>', unsafe_allow_html=True)

        hide_btn = st.button("🔐 Embed Message & Download", key="hide_btn")

    with col_right:
        if cover_file and secret_msg and hide_btn:
            try:
                cover_pil = Image.open(cover_file).convert('RGB')
                cover_arr = np.array(cover_pil)
                stego_arr = hide_message_lsb(cover_arr, secret_msg)
                stego_pil = Image.fromarray(stego_arr)
                buf = io.BytesIO()
                stego_pil.save(buf, format='PNG')
                buf.seek(0)

                st.markdown('<div class="detect-clean"><div class="detect-title-clean">✅ Message Hidden Successfully!</div><div class="detect-sub">Image looks identical but contains your message in Red channel LSB. Download and test in Detect tab.</div></div>', unsafe_allow_html=True)
                st.image(stego_pil, caption="Stego image (contains hidden message)", use_container_width=True)
                st.download_button("⬇️ Download Stego Image (PNG)", buf, "stego_test_image.png", "image/png")
                st.markdown(f"""
                <div class="card" style="margin-top:1rem;">
                    <div class="card-label">📋 Embed Summary</div>
                    <div class="stat-row"><span class="stat-key">Message length</span><span class="stat-val">{len(secret_msg)} characters</span></div>
                    <div class="stat-row"><span class="stat-key">Hidden in</span><span class="stat-val">Red channel LSB</span></div>
                    <div class="stat-row"><span class="stat-key">Image size</span><span class="stat-val">{cover_arr.shape[1]} × {cover_arr.shape[0]} px</span></div>
                </div>""", unsafe_allow_html=True)
                st.info("💡 **Next:** Upload `stego_test_image.png` in the **Detect + Extract** tab — it should detect STEGO and show your exact message!")
            except ValueError as e:
                st.error(f"❌ {e}")
            except Exception as e:
                st.error(f"❌ Error: {e}")
        else:
            st.markdown('<div class="card" style="text-align:center;padding:2.5rem;"><div style="font-size:2.5rem;margin-bottom:0.8rem;">🔐</div><div style="color:#94a3b8;">Upload a PNG and type a message on the left, then click Embed</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="card">
        <div class="card-label">🧪 End-to-End Testing Workflow</div>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:1rem;margin-top:0.5rem;">
            <div style="background:#0f1117;border-radius:10px;padding:1rem;text-align:center;">
                <div style="font-size:1.5rem;">1️⃣</div>
                <div style="color:#e2e8f0;font-weight:600;margin:0.4rem 0;font-size:0.9rem;">Upload PNG</div>
                <div style="color:#64748b;font-size:0.8rem;">Any clean PNG from your computer</div>
            </div>
            <div style="background:#0f1117;border-radius:10px;padding:1rem;text-align:center;">
                <div style="font-size:1.5rem;">2️⃣</div>
                <div style="color:#e2e8f0;font-weight:600;margin:0.4rem 0;font-size:0.9rem;">Type & Embed</div>
                <div style="color:#64748b;font-size:0.8rem;">Type a sentence, click Embed & Download</div>
            </div>
            <div style="background:#0f1117;border-radius:10px;padding:1rem;text-align:center;">
                <div style="font-size:1.5rem;">3️⃣</div>
                <div style="color:#e2e8f0;font-weight:600;margin:0.4rem 0;font-size:0.9rem;">Go to Detect tab</div>
                <div style="color:#64748b;font-size:0.8rem;">Upload the downloaded stego PNG</div>
            </div>
            <div style="background:#0f1117;border-radius:10px;padding:1rem;text-align:center;">
                <div style="font-size:1.5rem;">4️⃣</div>
                <div style="color:#e2e8f0;font-weight:600;margin:0.4rem 0;font-size:0.9rem;">Verify</div>
                <div style="color:#64748b;font-size:0.8rem;">App should say STEGO and show your exact message</div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# TAB 3 — STATISTICAL ANALYSIS
# ════════════════════════════════════════════════════════════════
with tab3:
    st.info("Upload an image in the **Detect + Extract** tab first, then come here for detailed per-channel stats.")
    try:
        if uploaded is not None:
            stats = statistical_analysis(np.array(Image.open(uploaded).convert('RGB')))
            ch_colors = {'Red':'#f87171','Green':'#4ade80','Blue':'#60a5fa'}
            for ch_name in ['Red','Green','Blue']:
                r = stats[ch_name]; color = ch_colors[ch_name]; susp = r['suspicion']
                st.markdown(f"""
                <div class="card">
                    <div class="card-label" style="color:{color};">● {ch_name} Channel — Suspicion: {susp:.1f}%</div>
                    <div class="meter-bg"><div class="meter-fill-stego" style="width:{susp}%;background:{color};"></div></div>
                    <div class="stat-row"><span class="stat-key">LSB Ratio (natural: 0.44–0.56)</span><span class="stat-val">{r['lsb_ratio']:.5f}</span></div>
                    <div class="stat-row"><span class="stat-key">Chi-Square (low = suspicious)</span><span class="stat-val">{r['chi_sq']:.4f}</span></div>
                    <div class="stat-row"><span class="stat-key">Run-Length Ratio (1.0 = normal)</span><span class="stat-val">{r['run_ratio']:.4f}</span></div>
                    <div class="stat-row"><span class="stat-key">Pair Score (>0.55 = suspicious)</span><span class="stat-val">{r['pair_score']:.4f}</span></div>
                </div>""", unsafe_allow_html=True)
            overall = stats['overall_suspicion']
            verdict_text = "🚨 STEGO" if stats['statistical_verdict'] else ("🟡 BORDERLINE" if overall > 40 else "✅ CLEAN")
            st.markdown(f"""
            <div class="card">
                <div class="card-label">📊 Overall Score</div>
                <div class="stat-row"><span class="stat-key">Overall Suspicion</span><span class="stat-val">{overall:.1f}%</span></div>
                <div class="stat-row"><span class="stat-key">Verdict (threshold: 65%)</span><span class="stat-val">{verdict_text}</span></div>
                <div class="stat-row"><span class="stat-key">Old threshold (caused false positives)</span><span class="stat-val">52% → fixed to 65%</span></div>
            </div>""", unsafe_allow_html=True)
    except Exception:
        pass

st.markdown("---")
st.markdown('<div style="text-align:center;color:#334155;font-family:monospace;font-size:0.72rem;padding:0.5rem 0;">Steganography Detector • ML + Statistical Steganalysis • LSB Extraction & Embedding</div>', unsafe_allow_html=True)