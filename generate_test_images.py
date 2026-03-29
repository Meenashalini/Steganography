"""
generate_test_images.py
=======================
Generates test images for your Steganography Detector — no internet needed!

Creates:
  test_images/
    clean/        → Normal images (no hidden data)
    stego_lsb/    → Images with LSB hidden text
    stego_dct/    → Images with DCT-like hidden data
    stego_random/ → Images with random LSB modifications

Run:
    python generate_test_images.py

Then upload any image from these folders into your app to test it!
"""

import numpy as np
from PIL import Image
import os
import random
import string

# ── Output folders ────────────────────────────────────────────
FOLDERS = {
    "clean":        "test_images/clean",
    "stego_lsb":    "test_images/stego_lsb",
    "stego_dct":    "test_images/stego_dct",
    "stego_random": "test_images/stego_random",
}

for folder in FOLDERS.values():
    os.makedirs(folder, exist_ok=True)

# ── Helper: random natural-looking image ──────────────────────
def make_natural_image(size=256) -> np.ndarray:
    """Create a natural-looking image (gradients + noise, like a real photo)."""
    img = np.zeros((size, size, 3), dtype=np.uint8)

    # Random gradient base
    x = np.linspace(0, 1, size)
    y = np.linspace(0, 1, size)
    xx, yy = np.meshgrid(x, y)

    r_base = random.randint(80, 200)
    g_base = random.randint(80, 200)
    b_base = random.randint(80, 200)

    img[:, :, 0] = np.clip(r_base + (xx * 60) + (yy * 40), 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(g_base + (yy * 50) + (xx * 30), 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(b_base + ((1 - xx) * 40) + ((1 - yy) * 50), 0, 255).astype(np.uint8)

    # Add natural noise (like real camera sensor noise)
    noise = np.random.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img

# ── Text to bits ──────────────────────────────────────────────
def text_to_bits(text: str) -> list:
    bits = []
    for char in text.encode('utf-8'):
        bits.extend([int(b) for b in format(char, '08b')])
    # Add null terminator
    bits.extend([0] * 8)
    return bits

# ── METHOD 1: LSB Steganography ───────────────────────────────
def embed_lsb(img_array: np.ndarray, message: str, channel: int = 0) -> np.ndarray:
    """Embed message into LSB of a single channel."""
    stego = img_array.copy()
    bits = text_to_bits(message)

    flat = stego[:, :, channel].flatten().copy()
    if len(bits) > len(flat):
        raise ValueError("Message too long for this image!")

    for i, bit in enumerate(bits):
        flat[i] = (flat[i] & 0xFE) | bit

    h, w = stego.shape[:2]
    stego[:, :, channel] = flat.reshape(h, w)
    return stego

# ── METHOD 2: Multi-channel LSB (harder to detect) ───────────
def embed_lsb_multichannel(img_array: np.ndarray, message: str) -> np.ndarray:
    """Spread message bits across R, G, B channels."""
    stego = img_array.copy()
    bits = text_to_bits(message)

    h, w, _ = stego.shape
    r = stego[:, :, 0].flatten().copy()
    g = stego[:, :, 1].flatten().copy()
    b = stego[:, :, 2].flatten().copy()

    for i, bit in enumerate(bits):
        ch = i % 3
        pixel_idx = i // 3
        if pixel_idx >= len(r):
            break
        if ch == 0:
            r[pixel_idx] = (r[pixel_idx] & 0xFE) | bit
        elif ch == 1:
            g[pixel_idx] = (g[pixel_idx] & 0xFE) | bit
        else:
            b[pixel_idx] = (b[pixel_idx] & 0xFE) | bit

    stego[:, :, 0] = r.reshape(h, w)
    stego[:, :, 1] = g.reshape(h, w)
    stego[:, :, 2] = b.reshape(h, w)
    return stego

# ── METHOD 3: DCT-like (modify mid-frequency pixels) ─────────
def embed_dct_like(img_array: np.ndarray, message: str) -> np.ndarray:
    """Simulate DCT steganography by modifying mid-value pixels."""
    stego = img_array.copy()
    bits = text_to_bits(message)

    h, w, _ = stego.shape
    flat = stego[:, :, 0].flatten().copy().astype(np.int16)

    # Only modify pixels in mid-range (like DCT coefficients)
    mid_pixels = [i for i in range(len(flat)) if 64 < flat[i] < 192]

    for j, bit in enumerate(bits):
        if j >= len(mid_pixels):
            break
        idx = mid_pixels[j]
        # Make pixel value even or odd based on bit
        if bit == 0:
            flat[idx] = flat[idx] & 0xFE
        else:
            flat[idx] = flat[idx] | 0x01

    stego[:, :, 0] = np.clip(flat, 0, 255).reshape(h, w).astype(np.uint8)
    return stego

# ── METHOD 4: Random LSB (simulate encrypted stego) ──────────
def embed_random_lsb(img_array: np.ndarray, density: float = 0.3) -> np.ndarray:
    """Randomly flip LSBs — simulates encrypted / binary hidden data."""
    stego = img_array.copy()
    for ch in range(3):
        flat = stego[:, :, ch].flatten().copy()
        num_modify = int(len(flat) * density)
        indices = np.random.choice(len(flat), num_modify, replace=False)
        random_bits = np.random.randint(0, 2, num_modify)
        for idx, bit in zip(indices, random_bits):
            flat[idx] = (flat[idx] & 0xFE) | bit
        h, w = stego.shape[:2]
        stego[:, :, ch] = flat.reshape(h, w)
    return stego

# ── Sample messages to hide ───────────────────────────────────
MESSAGES = [
    "This is a secret message hidden inside the image!",
    "Meet me at the library at 9pm. Come alone.",
    "Password: Sunshine2024! Do not share this.",
    "Operation Phoenix begins at dawn. All units ready.",
    "Hidden data transmission successful. Code: ALPHA-7.",
    "The treasure is buried under the old oak tree.",
    "Confidential: Project files uploaded to server X.",
    "This message proves steganography detection works!",
]

# ─────────────────────────────────────────────────────────────
# GENERATE ALL TEST IMAGES
# ─────────────────────────────────────────────────────────────

print("=" * 55)
print("  Steganography Test Image Generator")
print("=" * 55)

NUM_IMAGES = 10
sizes = [256, 384, 512]

# ── 1. CLEAN images ──────────────────────────────────────────
print(f"\n📷 Generating {NUM_IMAGES} CLEAN images...")
for i in range(NUM_IMAGES):
    size = random.choice(sizes)
    img = make_natural_image(size)
    pil = Image.fromarray(img)
    path = f"{FOLDERS['clean']}/clean_{i+1:02d}.png"
    pil.save(path)
    print(f"   ✅ {path}")

# ── 2. LSB STEGO images ──────────────────────────────────────
print(f"\n🔐 Generating {NUM_IMAGES} LSB STEGO images (readable text)...")
for i in range(NUM_IMAGES):
    size = random.choice(sizes)
    img = make_natural_image(size)
    msg = MESSAGES[i % len(MESSAGES)]
    channel = i % 3  # alternate R, G, B channels
    ch_name = ['Red', 'Green', 'Blue'][channel]
    try:
        stego = embed_lsb(img, msg, channel)
        pil = Image.fromarray(stego)
        path = f"{FOLDERS['stego_lsb']}/lsb_{ch_name.lower()}_{i+1:02d}.png"
        pil.save(path)
        print(f"   ✅ {path}  |  msg: \"{msg[:40]}...\"  |  channel: {ch_name}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

# ── 3. MULTI-CHANNEL LSB images ───────────────────────────────
print(f"\n🔐 Generating {NUM_IMAGES} MULTI-CHANNEL LSB STEGO images...")
for i in range(NUM_IMAGES):
    size = random.choice(sizes)
    img = make_natural_image(size)
    msg = random.choice(MESSAGES)
    try:
        stego = embed_lsb_multichannel(img, msg)
        pil = Image.fromarray(stego)
        path = f"{FOLDERS['stego_lsb']}/lsb_multichannel_{i+1:02d}.png"
        pil.save(path)
        print(f"   ✅ {path}  |  msg: \"{msg[:40]}...\"")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

# ── 4. DCT-LIKE images ────────────────────────────────────────
print(f"\n🔐 Generating {NUM_IMAGES} DCT-LIKE STEGO images...")
for i in range(NUM_IMAGES):
    size = random.choice(sizes)
    img = make_natural_image(size)
    msg = random.choice(MESSAGES)
    try:
        stego = embed_dct_like(img, msg)
        pil = Image.fromarray(stego)
        path = f"{FOLDERS['stego_dct']}/dct_{i+1:02d}.png"
        pil.save(path)
        print(f"   ✅ {path}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

# ── 5. RANDOM LSB (encrypted-like) ───────────────────────────
print(f"\n🔐 Generating {NUM_IMAGES} RANDOM LSB STEGO images (no readable text)...")
for i in range(NUM_IMAGES):
    size = random.choice(sizes)
    img = make_natural_image(size)
    density = random.uniform(0.2, 0.5)
    try:
        stego = embed_random_lsb(img, density)
        pil = Image.fromarray(stego)
        path = f"{FOLDERS['stego_random']}/random_{i+1:02d}.png"
        pil.save(path)
        print(f"   ✅ {path}  |  LSB density: {density:.0%}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

# ── SUMMARY ───────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  ✅ ALL DONE!")
print("=" * 55)
print(f"""
📁 Generated images are in: test_images/

  clean/           → {NUM_IMAGES} clean images (no hidden data)
  stego_lsb/       → {NUM_IMAGES*2} stego images (LSB + multichannel)
  stego_dct/       → {NUM_IMAGES} stego images (DCT-like method)
  stego_random/    → {NUM_IMAGES} stego images (random/encrypted LSB)

🧪 HOW TO TEST:
  1. Run:  python -m streamlit run app.py
  2. Upload images from test_images/clean/     → should show CLEAN
  3. Upload images from test_images/stego_lsb/ → should show STEGO + extract text
  4. Upload images from test_images/stego_dct/ → should show STEGO
  5. Upload images from test_images/stego_random/ → should show STEGO (no readable text)

💡 WHAT TO EXPECT:
  ✅ stego_lsb images  → App WILL extract the hidden text message
  ⚠️  stego_dct images  → App detects stego but won't extract text (different method)
  ⚠️  stego_random images → App detects stego but no readable text (encrypted-like)
  ✅ clean images      → App shows CLEAN / no hidden data
""")