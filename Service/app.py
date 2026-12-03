from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np
import cv2
from PIL import Image
import base64
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
import os
import io

app = Flask(__name__)
CORS(app)

# ------------------ CONFIG ------------------
# Checkpoint dari run final: ~/eye_disease_final/jobs/seg_f0_s42.pth (fold 1, seed 42)
CHECKPOINT_PATH = os.environ.get("EYE_CKPT", "deeplabv3plus_resnet18_f0_s42.pth")
# Ambang tau dari validation set model yang sama (lihat jobs/seg_f0_s42.json -> "tau")
TAU = int(os.environ.get("EYE_TAU", "100"))
IMG_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

# ------------------ CLASSES & COLORS (9 kelas + background) ------------------
classes = [
    "Background", "Central Serous Chorioretinopathy",
    "Diabetic Retinopathy", "Disc Edema", "Glaucoma", "Healthy",
    "Macular Scar", "Myopia", "Pterygium", "Retinal Detachment",
]
NUM_CLASSES = len(classes)
HEALTHY_IDX = classes.index("Healthy")

COLORS = np.array([
    [0, 0, 0], [70, 70, 255], [255, 200, 0],
    [255, 0, 180], [0, 255, 230], [160, 0, 0],
    [0, 160, 0], [11, 106, 160], [160, 160, 0],
    [160, 0, 160],
], dtype=np.uint8)

# ------------------ MODEL ------------------
def build_model():
    return smp.DeepLabV3Plus(encoder_name="resnet18", encoder_weights=None,
                             in_channels=3, classes=NUM_CLASSES)

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

model = build_model().to(DEVICE)
state = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
if isinstance(state, dict) and ("model" in state or "state_dict" in state):
    state = state.get("model", state.get("state_dict"))
state = {k.removeprefix("module.").removeprefix("model."): v for k, v in state.items()}
model.load_state_dict(state, strict=True)          # strict: gagal keras kalau checkpoint tidak cocok
model.eval()
print(f"[INFO] Model loaded: DeepLabV3+ ResNet-18, tau={TAU}")

infer_transform = A.Compose([
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

# ------------------ PREDICTION (sama dengan pipeline paper) ------------------
def predict_label_map(image_np):
    """Return label map 256x256 (uint8)."""
    small = cv2.resize(image_np, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    tensor = infer_transform(image=small)["image"].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(tensor)
    return out.argmax(1)[0].cpu().numpy().astype(np.uint8)

def diagnose(label_map, tau=TAU):
    """Aturan Section 3.6 pada label map 256x256. Return (class_idx atau -1 untuk ungradable, area_ratio)."""
    fg = label_map[label_map > 0]
    if fg.size == 0 or fg.size < tau:
        return -1, 0.0
    if np.all(fg == HEALTHY_IDX):
        return HEALTHY_IDX, 1.0
    counts = np.bincount(fg, minlength=NUM_CLASSES)
    counts[0] = 0
    counts[HEALTHY_IDX] = 0
    k = int(counts.argmax())
    if counts[k] < tau:
        return HEALTHY_IDX, float((fg == HEALTHY_IDX).mean())
    return k, float(counts[k] / fg.size)

def make_overlay(img_rgb, label_map, cls_idx, alpha=0.45):
    """Overlay region kelas hasil diagnosis (resolusi asli) + kontur putih."""
    if cls_idx < 0:
        return img_rgb.copy()
    H, W = img_rgb.shape[:2]
    mask = cv2.resize((label_map == cls_idx).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    overlay = img_rgb.astype(np.float32).copy()
    overlay[mask == 1] = alpha * COLORS[cls_idx].astype(np.float32) + (1 - alpha) * overlay[mask == 1]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
    return np.clip(overlay, 0, 255).astype(np.uint8)

def run_pipeline(img_np):
    """Seluruh proses untuk satu citra RGB: prediksi -> diagnosis -> overlay -> PNG base64."""
    label_map = predict_label_map(img_np)
    cls_idx, ratio = diagnose(label_map)
    overlay = make_overlay(img_np, label_map, cls_idx)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode image")
    if cls_idx < 0:
        detected = [{"class": "Ungradable", "percentage": 0.0}]
    else:
        detected = [{"class": classes[cls_idx],
                     "pixels": int((label_map == cls_idx).sum()),
                     "percentage": round(100 * ratio, 2)}]
    return base64.b64encode(buf).decode("utf-8"), detected

# ------------------ ROUTES ------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": str(DEVICE), "model": "DeepLabV3+ ResNet-18", "tau": TAU})

@app.route("/predict", methods=["POST"])
def route_predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Use form-data with key 'file'."}), 400
    try:
        img = Image.open(io.BytesIO(request.files["file"].read())).convert("RGB")
        b64, detected = run_pipeline(np.array(img))
        return jsonify({"status": "success", "overlay": b64, "detected_labels": detected})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
