from flask import Flask, render_template, request, jsonify, send_from_directory
from ultralytics import YOLO
import cv2
import os
import uuid
import sqlite3

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ================= DATABASE =================

def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS machines (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE,
        expected_count INTEGER,
        model_name TEXT DEFAULT 'all'
    )
    ''')
    try:
        c.execute("ALTER TABLE machines ADD COLUMN model_name TEXT DEFAULT 'all'")
    except Exception:
        pass
    conn.commit()
    conn.close()

init_db()

# ================= MODELS =================
# Only two models: best.pt (all classes) and bests.pt (no_bolt only)

MODELS = {}

def load_model(name):
    """Lazy-load and cache a YOLO model by name."""
    if name not in MODELS:
        path = os.path.join("models", f"{name}.pt")
        if os.path.exists(path):
            MODELS[name] = YOLO(path)
        else:
            return None
    return MODELS[name]

# Pre-load all models at startup
for _m in ["best", "bests"]:
    load_model(_m)

# ================= NMS HELPERS =================

def compute_iou(a, b):
    """
    Compute Intersection over Union (IoU) between two normalised boxes.
    Each box dict must have keys: x1, y1, x2, y2
    """
    x1 = max(a["x1"], b["x1"])
    y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"])
    y2 = min(a["y2"], b["y2"])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def nms_across_models(boxes, iou_threshold=0.5):
    """
    Suppress duplicate / overlapping boxes from different models.

    - Sorted by confidence descending so the most-confident detection wins.
    - Only suppresses within the same semantic class (no_bolt never suppresses
      a bolt box and vice versa).

    Args:
        boxes         : list of box dicts (x1,y1,x2,y2 normalised, conf, label, source)
        iou_threshold : overlap threshold above which the weaker box is dropped

    Returns:
        Deduplicated list of box dicts.
    """
    if not boxes:
        return []

    sorted_boxes = sorted(boxes, key=lambda b: b["conf"], reverse=True)
    kept = []

    for candidate in sorted_boxes:
        suppress = False
        for kept_box in kept:
            if candidate["label"].lower() != kept_box["label"].lower():
                continue
            if compute_iou(candidate, kept_box) > iou_threshold:
                suppress = True
                break
        if not suppress:
            kept.append(candidate)

    return kept


# ================= DETECTION HELPERS =================

def run_single_model(model, img, img_w, img_h, filter_class=None):
    """
    Run a single YOLO model on an image and return normalised boxes.

    Args:
        model        : loaded YOLO model
        img          : OpenCV BGR image
        img_w/img_h  : image dimensions (used to normalise coordinates)
        filter_class : if set (string), only return detections for that class

    Returns:
        List of box dicts with normalised x1,y1,x2,y2, conf, and label.
    """
    results = model(img)
    boxes = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = model.names.get(cls_id, str(cls_id)) if model.names else str(cls_id)

            if filter_class and label.lower() != filter_class.lower():
                continue

            boxes.append({
                "x1":    round(x1 / img_w, 6),
                "y1":    round(y1 / img_h, 6),
                "x2":    round(x2 / img_w, 6),
                "y2":    round(y2 / img_h, 6),
                "conf":  round(conf, 3),
                "label": label,
            })
    return boxes


def run_all_models(img, img_w, img_h, iou_threshold=0.5):
    """
    Run both models on the same image, merge results, then apply cross-model
    NMS to remove overlapping duplicate detections.

    Rules:
      - best  : all classes
      - bests : ONLY 'no_bolt' detections (missing-bolt inspector)

    Args:
        img           : OpenCV BGR image
        img_w/img_h   : image dimensions
        iou_threshold : IoU threshold passed to nms_across_models

    Returns:
        (boxes, no_bolt_found)
        boxes         : deduplicated list of box dicts
        no_bolt_found : True if any 'no_bolt' box survived NMS
    """
    raw_boxes = []

    # --- best: all classes ---
    mb = load_model("best")
    if mb:
        detected = run_single_model(mb, img, img_w, img_h)
        for b in detected:
            b["source"] = "best"
        raw_boxes.extend(detected)

    # --- bests: no_bolt class only ---
    mbs = load_model("bests")
    if mbs:
        detected = run_single_model(mbs, img, img_w, img_h, filter_class="no_bolt")
        for b in detected:
            b["source"] = "bests"
        raw_boxes.extend(detected)

    # Cross-model NMS: remove overlapping duplicates
    boxes = nms_across_models(raw_boxes, iou_threshold=iou_threshold)

    no_bolt_found = any(b["label"].lower() == "no_bolt" for b in boxes)

    return boxes, no_bolt_found


def decode_and_detect(file, machine, model_override, iou_threshold):
    """
    Shared detection logic used by both the file-upload endpoint and the
    live-camera endpoint.

    Saves the uploaded file with a unique name (avoids race conditions when
    rapid live frames all arrive as 'blob'), reads it with OpenCV, runs the
    selected model(s), then immediately deletes the temp file.

    Returns a JSON-serialisable dict ready to be passed to jsonify().
    """
    # --- Look up machine ---
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT expected_count, model_name FROM machines WHERE name=?", (machine,))
    row = c.fetchone()
    conn.close()

    if not row:
        return {"message": "Machine not found", "detected": 0,
                "expected": 0, "ok": False, "boxes": []}

    expected   = row[0]
    model_name = model_override if model_override else (row[1] or "all")

    # --- Save with a unique filename to prevent live-frame race conditions ---
    ext = os.path.splitext(file.filename)[1] if file.filename else ".jpg"
    if not ext or ext.lower() in ["", ".blob"]:
        ext = ".jpg"
    unique_name = f"frame_{uuid.uuid4().hex}{ext}"
    path = os.path.join(UPLOAD_FOLDER, unique_name)
    file.save(path)

    # --- Decode image ---
    img = cv2.imread(path)

    # Delete temp file immediately after reading (keeps disk clean for live streams)
    try:
        os.remove(path)
    except OSError:
        pass

    if img is None:
        return {"message": "Could not read image", "detected": 0,
                "expected": expected, "ok": False, "boxes": []}

    img_h, img_w = img.shape[:2]

    # --- Run detection ---
    if model_name == "all":
        boxes, no_bolt_found = run_all_models(img, img_w, img_h,
                                              iou_threshold=iou_threshold)

        bolt_boxes = [b for b in boxes if b["label"].lower() != "no_bolt"]
        detected   = len(bolt_boxes)

        if no_bolt_found:
            no_bolt_count = sum(1 for b in boxes if b["label"].lower() == "no_bolt")
            ok  = False
            msg = (f"❌ Missing Bolt Detected — "
                   f"{no_bolt_count} missing bolt(s) found by inspection model")
        elif detected >= expected:
            ok  = True
            msg = f"✅ All Bolts Present — Found {detected}"
        else:
            ok  = False
            msg = f"❌ Missing Bolt — Expected {expected}, Found {detected}"

        used_model = "all (best + bests) with NMS"

    else:
        # --- Single model mode ---
        model = load_model(model_name)
        if model is None:
            return {"message": f"Model '{model_name}' not found on server",
                    "detected": 0, "expected": expected,
                    "ok": False, "boxes": []}

        # bests used solo → filter to no_bolt only
        filter_cls = "no_bolt" if model_name == "bests" else None
        raw_boxes  = run_single_model(model, img, img_w, img_h, filter_class=filter_cls)
        boxes      = nms_across_models(raw_boxes, iou_threshold=iou_threshold)

        if model_name == "bests":
            detected      = len(boxes)
            no_bolt_found = detected > 0
            if no_bolt_found:
                ok  = False
                msg = f"❌ Missing Bolt Detected — {detected} missing bolt(s) found"
            else:
                ok  = True
                msg = "✅ No Missing Bolts Detected"
        else:
            detected = len(boxes)
            ok  = detected >= expected
            msg = (f"✅ All Bolts Present — Found {detected}"
                   if ok else
                   f"❌ Missing Bolt — Expected {expected}, Found {detected}")

        used_model = model_name

    return {
        "message":    msg,
        "detected":   detected,
        "expected":   expected,
        "ok":         ok,
        "boxes":      boxes,
        "model_used": used_model,
    }


# ================= ROUTES =================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/annotate")
def annotate():
    return render_template("annotate.html")

@app.route("/detect-page")
def detect_page():
    return render_template("detect.html")

@app.route("/live")
def live_page():
    return render_template("live.html")

@app.route("/demo-annotate")
def demo_annotate():
    return render_template("annotate.html", demo_image="/uploads/bolt.jpeg")

@app.route("/demo-detect")
def demo_detect():
    return render_template("detect.html", demo_image="/uploads/bolt11.jpeg")


# ================= AVAILABLE MODELS =================

@app.route("/available-models")
def available_models():
    available = ["all"]  # Always offer the combined mode
    for m in ["best", "bests"]:
        path = os.path.join("models", f"{m}.pt")
        if os.path.exists(path):
            available.append(m)
    return jsonify(available)


# ================= SAVE MACHINE =================

@app.route("/save-machine", methods=["POST"])
def save_machine():
    file       = request.files["image"]
    machine    = request.form["machine"]
    count      = int(request.form.get("count", 0))
    model_name = request.form.get("model", "all")

    # Save reference image with a stable name (annotate/setup flow, not live)
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT * FROM machines WHERE name=?", (machine,))
    existing = c.fetchone()

    if existing:
        c.execute(
            "UPDATE machines SET expected_count=?, model_name=? WHERE name=?",
            (count, model_name, machine),
        )
    else:
        c.execute(
            "INSERT INTO machines (name, expected_count, model_name) VALUES (?, ?, ?)",
            (machine, count, model_name),
        )

    conn.commit()
    conn.close()
    return jsonify({"message": "Machine saved successfully"})


# ================= GET MACHINES =================

@app.route("/machines")
def get_machines():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT id, name, expected_count, model_name FROM machines")
    data = c.fetchall()
    conn.close()
    return jsonify(data)


# ================= DETECT (file upload) =================

@app.route("/detect-machine", methods=["POST"])
def detect_machine():
    file            = request.files["image"]
    machine         = request.form["machine"]
    model_override  = request.form.get("model", None)

    try:
        iou_threshold = float(request.form.get("iou_threshold", 0.5))
        iou_threshold = max(0.1, min(iou_threshold, 0.95))
    except (ValueError, TypeError):
        iou_threshold = 0.5

    result = decode_and_detect(file, machine, model_override, iou_threshold)
    return jsonify(result)


# ================= LIVE CAMERA DETECT =================
# Separate endpoint for live camera frames.
# - Accepts the same POST body as /detect-machine.
# - Uses the shared decode_and_detect() helper which:
#     • saves each frame with a UUID filename (no race condition)
#     • deletes the temp file immediately after cv2.imread
#     • runs both best.pt + bests.pt when model == "all"
# - The frontend (live.html) should POST frames here at its capture interval
#   and must include: image (blob), machine (name), model ("all" recommended).

@app.route("/detect-live", methods=["POST"])
def detect_live():
    if "image" not in request.files:
        return jsonify({"message": "No image provided", "detected": 0,
                        "expected": 0, "ok": False, "boxes": []}), 400

    file           = request.files["image"]
    machine        = request.form.get("machine", "")
    # Default to "all" so both models always run for live camera
    model_override = request.form.get("model", "all")

    try:
        iou_threshold = float(request.form.get("iou_threshold", 0.5))
        iou_threshold = max(0.1, min(iou_threshold, 0.95))
    except (ValueError, TypeError):
        iou_threshold = 0.5

    if not machine:
        return jsonify({"message": "No machine specified", "detected": 0,
                        "expected": 0, "ok": False, "boxes": []}), 400

    result = decode_and_detect(file, machine, model_override, iou_threshold)
    return jsonify(result)


# ================= SERVE IMAGES =================

@app.route("/uploads/<filename>")
def serve(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


# ================= RUN =================

if __name__ == "__main__":
    app.run(debug=True, port=5001)