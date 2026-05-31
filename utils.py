import os
import json
import numpy as np
import cv2
import docx
from io import BytesIO
import pytesseract

# Configure default Tesseract path for Windows installations
if os.name == 'nt':
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Model and labeling variables
MODEL_PATH = "ProjectOutput/braille_model_v6.keras"
LABELS_PATH = "ProjectOutput/labels.json"

# Load labels if available
label_index = {}
index_to_label = {}
try:
    with open(LABELS_PATH, "r") as f:
        data = json.load(f)
        label_index = data.get("label_to_index", {})
        index_to_label = {int(k): v for k, v in data.get("index_to_label", {}).items()}
except Exception as e:
    print(f"Warning: Could not load labels: {e}")

# Braille dot layouts for Smart Predict
BD_DOTS = {
    'a':{1},'b':{1,2},'c':{1,4},'d':{1,4,5},'e':{1,5},'f':{1,2,4},
    'g':{1,2,4,5},'h':{1,2,5},'i':{2,4},'j':{2,4,5},'k':{1,3},
    'l':{1,2,3},'m':{1,3,4},'n':{1,3,4,5},'o':{1,3,5},'p':{1,2,3,4},
    'q':{1,2,3,4,5},'r':{1,2,3,5},'s':{2,3,4},'t':{2,3,4,5},'u':{1,3,6},
    'v':{1,2,3,6},'w':{2,4,5,6},'x':{1,3,4,6},'y':{1,3,4,5,6},'z':{1,3,5,6}
}
BD_INV = {frozenset(v): k for k, v in BD_DOTS.items()}
BD_INV[frozenset()] = ' '

ENGLISH_TO_BRAILLE = {
    'a': '⠁', 'b': '⠃', 'c': '⠉', 'd': '⠙', 'e': '⠑', 'f': '⠋', 'g': '⠛', 'h': '⠓', 'i': '⠊', 'j': '⠚',
    'k': '⠅', 'l': '⠇', 'm': '⠍', 'n': '⠝', 'o': '⠕', 'p': '⠏', 'q': '⠟', 'r': '⠗', 's': '⠎', 't': '⠞',
    'u': '⠥', 'v': '⠧', 'w': '⠺', 'x': '⠭', 'y': '⠽', 'z': '⠵', ' ': ' ',
    '1': '⠼⠁', '2': '⠼⠃', '3': '⠼⠉', '4': '⠼⠙', '5': '⠼⠑', '6': '⠼⠋', '7': '⠼⠛', '8': '⠼⠓', '9': '⠼⠊', '0': '⠼⠚',
    '.': '⠲', ',': '⠂', '?': '⠦', '!': '⠖', ';': '⠆', ':': '⠒', '-': '⠤', '(': '⠐⠣', ')': '⠐⠜'
}

# Comprehensive Bharati Braille map (Devanagari)
HINDI_TO_BRAILLE = {
    # Independent Vowels
    'अ': '⠁', 'आ': '⠜', 'इ': '⠊', 'ई': '⠔', 'उ': '⠥', 'ऊ': '⠳', 'ऋ': '⠠⠗', 'ए': '⠑', 'ऐ': '⠣', 'ओ': '⠕', 'औ': '⠪',
    # Dependent Vowels (Matras)
    'ा': '⠜', 'ि': '⠊', 'ी': '⠔', 'ु': '⠥', 'ू': '⠳', 'ृ': '⠠⠗', 'े': '⠑', 'ै': '⠣', 'ो': '⠕', 'ौ': '⠪',
    # Consonants
    'क': '⠅', 'ख': '⠨', 'ग': '⠛', 'घ': '⠣', 'ङ': '⠬',
    'च': '⠉', 'छ': '⠡', 'ज': '⠚', 'झ': '⠴', 'ञ': '⠒',
    'ट': '⠾', 'ठ': '⠺', 'ड': '⠫', 'ढ': '⠻', 'ण': '⠼',
    'त': '⠞', 'थ': '⠹', 'द': '⠙', 'ध': '⠮', 'न': '⠝',
    'प': '⠏', 'फ': '⠖', 'ब': '⠃', 'भ': '⠘', 'म': '⠍',
    'य': '⠽', 'र': '⠗', 'ल': '⠇', 'व': '⠧', 'श': '⠩',
    'ष': '⠯', 'स': '⠎', 'ह': '⠓', 'ळ': '⠷', 'क्ष': '⠯', 'ज्ञ': '⠱',
    # Modifiers & Punctuation
    'ं': '⠰', 'ः': '⠤', 'ँ': '⠢', '्': '⠈', '़': '⠐',
    '।': '⠲', '॥': '⠲⠲', ' ': ' ',
    # Numerals
    '०': '⠼⠚', '१': '⠼⠁', '२': '⠼⠃', '३': '⠼⠉', '४': '⠼⠙',
    '५': '⠼⠑', '६': '⠼⠋', '७': '⠼⠛', '८': '⠼⠓', '९': '⠼⠊'
}


def english_to_braille(text):
    result = ""
    for char in text.lower():
        result += ENGLISH_TO_BRAILLE.get(char, char)
    return result

def hindi_to_braille(text):
    result = ""
    for char in text:
        result += HINDI_TO_BRAILLE.get(char, char)
    return result

def process_docx_to_braille(file_stream):
    doc = docx.Document(file_stream)
    new_doc = docx.Document()
    
    for para in doc.paragraphs:
        braille_text = english_to_braille(para.text)
        new_doc.add_paragraph(braille_text)
        
    output = BytesIO()
    new_doc.save(output)
    output.seek(0)
    return output

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

def extract_text_from_image(image):
    # Try using Gemini Vision first (bypasses Tesseract requirement)
    if HAS_GENAI:
        try:
            model = genai.GenerativeModel('gemini-2.5-flash')
            response = model.generate_content([
                "Read the text in this image. Fix any obvious spelling mistakes. Output ONLY the clean text, nothing else.",
                image
            ])
            return response.text.strip()
        except Exception:
            pass # Fallback to Tesseract if API key is not configured
            
    # Fallback to Tesseract
    try:
        text = pytesseract.image_to_string(image)
        return text.strip()
    except Exception as e:
        return f"OCR Error: {e} (Is Tesseract installed?)"

def smart_predict(gray_img, model):
    if model is None or not index_to_label:
        return "Model/Labels not loaded", 0.0

    IMG_SIZE = (32, 32)
    img = cv2.resize(gray_img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(img, (3, 3), 0)

    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=7,
        param1=40, param2=10, minRadius=2, maxRadius=11)

    if circles is not None:
        circs = np.round(circles[0]).astype(int)
        if 5 <= len(circs) <= 7:
            med_x = np.median(circs[:, 0])
            left  = sorted([c for c in circs if c[0] <  med_x], key=lambda c: c[1])
            right = sorted([c for c in circs if c[0] >= med_x], key=lambda c: c[1])
            ordered = (left + right)[:6]
            if len(ordered) == 6:
                active = set()
                for i, (cx, cy, r) in enumerate(ordered):
                    mask = np.zeros_like(img)
                    cv2.circle(mask, (cx, cy), max(r-2, 1), 255, -1)
                    if cv2.mean(img, mask=mask)[0] < 140:
                        active.add(i + 1)
                key = frozenset(active)
                if key in BD_INV:
                    return BD_INV[key], 1.0

    # CNN fallback
    def cnn_predict(arr):
        t = arr.astype(np.float32)[np.newaxis, :, :, np.newaxis] / 255.0
        probs = model(t, training=False).numpy()[0]
        idx = int(np.argmax(probs))
        return index_to_label.get(idx, "?"), float(probs[idx])

    norm = img if img.mean() <= 127 else cv2.bitwise_not(img)
    inv  = cv2.bitwise_not(norm)

    ch_n, conf_n = cnn_predict(norm)
    ch_i, conf_i = cnn_predict(inv)
    return (ch_n, conf_n) if conf_n >= conf_i else (ch_i, conf_i)
