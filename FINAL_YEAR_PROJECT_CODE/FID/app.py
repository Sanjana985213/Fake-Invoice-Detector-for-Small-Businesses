from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import hashlib
import pytesseract
from pytesseract import Output
import os

# Set Tesseract executable path
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

app = Flask(__name__)

# Configure paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_IMAGES = os.path.join(BASE_DIR, "inv_img", "train")
TEMPLATES = os.path.join(BASE_DIR, "templates")

# Ensure directories exist
os.makedirs(TEMPLATES, exist_ok=True)

# Initialize templates from training images
def init_templates():
    for i, img in enumerate(os.listdir(TRAIN_IMAGES)):
        img_path = os.path.join(TRAIN_IMAGES, img)
        template = cv2.imread(img_path)
        if template is not None:
            cv2.imwrite(f"{TEMPLATES}/template_{i}.jpg", template)

init_templates()  # Create templates on startup

def preprocess_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    processed = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    kernel = np.ones((1, 1), np.uint8)
    processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
    return processed

def generate_image_hash(img):
    return hashlib.sha256(cv2.imencode('.jpg', img)[1]).hexdigest()

def match_template(uploaded_img, template_img):
    img_gray = cv2.cvtColor(uploaded_img, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(img_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    return max_val

def extract_text(img):
    custom_config = r'--oem 3 --psm 6'
    d = pytesseract.image_to_data(img, output_type=Output.DICT, config=custom_config)
    extracted = {}
    for i, text in enumerate(d['text']):
        if text.strip():
            extracted[text] = (d['left'][i], d['top'][i], d['width'][i], d['height'][i])
    return extracted

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/verify", methods=["POST"])
def verify():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    # Read image
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Invalid image"}), 400

    # Generate hash and check for exact match
    img_hash = generate_image_hash(img)
    train_hashes = {}
    for train_img in os.listdir(TRAIN_IMAGES):
        train_img_path = os.path.join(TRAIN_IMAGES, train_img)
        train_img_data = cv2.imread(train_img_path)
        if train_img_data is not None:
            train_hashes[train_img] = generate_image_hash(train_img_data)

    if img_hash in train_hashes.values():
        matched_img = [k for k, v in train_hashes.items() if v == img_hash][0]
        return jsonify({
            "result": "Original",
            "reason": f"Exact hash match with {matched_img}",
            "extracted_text": {}
        })

    # If no hash match, check templates
    best_score = 0
    best_template = None
    for template_file in os.listdir(TEMPLATES):
        template = cv2.imread(os.path.join(TEMPLATES, template_file))
        if template is not None:
            score = match_template(img, template)
            if score > best_score:
                best_score = score
                best_template = template_file

    # Extract text
    processed_img = preprocess_image(img)
    extracted_text = extract_text(processed_img)

    # Determine result
    if best_score > 0.8:
        template_img = cv2.imread(os.path.join(TEMPLATES, best_template))
        template_processed = preprocess_image(template_img)
        template_text = extract_text(template_processed)
        common_fields = set(extracted_text.keys()) & set(template_text.keys())
        match_percentage = len(common_fields) / max(len(extracted_text), len(template_text)) * 100

        if match_percentage > 70:
            return jsonify({
                "result": "Original",
                "reason": f"Template match ({best_score:.2f}) with {best_template} & {match_percentage:.1f}% text match",
                "extracted_text": extracted_text
            })
        else:
            return jsonify({
                "result": "Fake",
                "reason": f"Template matched but text mismatch ({match_percentage:.1f}%)",
                "extracted_text": extracted_text
            })
    else:
        return jsonify({
            "result": "Fake",
            "reason": f"No template match (best score: {best_score:.2f})",
            "extracted_text": extracted_text
        })

if __name__ == "__main__":
    app.run(debug=True)