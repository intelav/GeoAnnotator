import os
import json
import faiss
import numpy as np
import cv2
import uuid
import shutil
import time
import gc
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from ultralytics import YOLO
from ultralytics.engine.results import Results
from werkzeug.utils import secure_filename

# --- Configuration ---
# IMPORTANT: Update this to the correct path for your model.
MODEL_PATH = "../runs/detect/satellite_detector_v4_large_final/weights/best.pt"
SESSION_BASE_DIR = "user_sessions"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tif', 'tiff'}

# --- Flask App Initialization ---
app = Flask(__name__)
CORS(app)
app.config['SESSION_BASE_DIR'] = SESSION_BASE_DIR

# --- Model Path Validation ---
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"FATAL: Model weights not found at '{MODEL_PATH}'. Please update the path.")
print(f"INFO: Using YOLO model from: {MODEL_PATH}")


# --- Helper Functions ---
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_session_paths(session_id):
    session_dir = os.path.join(app.config['SESSION_BASE_DIR'], session_id)
    images_dir = os.path.join(session_dir, 'images')
    predictions_dir = os.path.join(session_dir, 'predictions')
    return session_dir, images_dir, predictions_dir


# --- API Endpoints ---

@app.route('/start_session', methods=['POST'])
def start_session():
    session_id = str(uuid.uuid4())
    session_dir, images_dir, predictions_dir = get_session_paths(session_id)
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)
    print(f"INFO: --- New session started: {session_id} ---")
    return jsonify({"session_id": session_id})


@app.route('/process_image/<session_id>', methods=['POST'])
def process_image_endpoint(session_id):
    start_time = time.time()
    print(f"\nDEBUG: [{time.time():.2f}] Received /process_image request for session {session_id}")
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    file = request.files['image']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file or file type"}), 400

    original_filename = secure_filename(file.filename)
    filename_base = os.path.splitext(original_filename)[0]
    png_filename = f"{filename_base}.png"
    print(f"DEBUG: [{time.time():.2f}] Processing '{original_filename}', saving as '{png_filename}'")

    session_dir, images_dir, predictions_dir = get_session_paths(session_id)
    temp_path = os.path.join(images_dir, f"temp_{uuid.uuid4()}")
    file.save(temp_path)

    model = None  # Initialize model variable for this request
    try:
        # --- FIX: Load model per-request to ensure statelessness ---
        print(f"DEBUG: [{time.time():.2f}] Loading fresh YOLO model instance for request.")
        model_load_start = time.time()
        model = YOLO(MODEL_PATH)
        model.fuse()
        print(f"DEBUG: [{time.time():.2f}] Model loaded and fused in {time.time() - model_load_start:.2f}s.")

        image = cv2.imread(temp_path, cv2.IMREAD_UNCHANGED)
        if image is None: raise ValueError("Could not read image file.")

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        png_path = os.path.join(images_dir, png_filename)
        cv2.imwrite(png_path, image)
        print(f"DEBUG: [{time.time():.2f}] Image saved to '{png_path}'")

        results = model.predict(source=image, conf=0.25, verbose=False)

        # --- FIX: Add robust check for prediction results format ---
        if not results or not isinstance(results[0], Results):
            print(f"ERROR: YOLO prediction did not return a valid Results object. Got: {type(results[0])}")
            raise TypeError("YOLO prediction failed to produce a valid result format.")

        boxes = results[0].boxes.cpu().numpy()
        annotations, new_vectors = [], []

        if len(boxes) > 0:
            print(f"DEBUG: [{time.time():.2f}] Detected {len(boxes)} objects. Extracting features...")
            cropped_objects = [image[int(b[1]):int(b[3]), int(b[0]):int(b[2])] for b in boxes.xyxy if
                               int(b[3]) > int(b[1]) and int(b[2]) > int(b[0])]
            if cropped_objects:
                feature_vectors = model.embed(source=cropped_objects, save=False)
                for i, box_data in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box_data.xyxy[0])
                    annotations.append({
                        "class_name": model.names[int(box_data.cls[0])], "confidence": float(box_data.conf[0]),
                        "box": [x1, y1, x2, y2], "feature_vector": feature_vectors[i].tolist()
                    })
                    new_vectors.append(feature_vectors[i].tolist())

        json_filename = f"{filename_base}_predictions.json"
        json_path = os.path.join(predictions_dir, json_filename)
        with open(json_path, 'w') as f:
            json.dump(annotations, f)
        print(f"DEBUG: [{time.time():.2f}] Saved {len(annotations)} annotations to {json_filename}")

        # --- FIX: Load existing index and append, or create new one ---
        if new_vectors:
            index_path = os.path.join(session_dir, 'session.index')
            if os.path.exists(index_path):
                print(f"DEBUG: [{time.time():.2f}] Loading existing FAISS index to append.")
                index = faiss.read_index(index_path)
            else:
                print(f"DEBUG: [{time.time():.2f}] No FAISS index found, creating new one.")
                d = len(new_vectors[0])
                index = faiss.IndexFlatL2(d)

            index.add(np.array(new_vectors).astype('float32'))
            faiss.write_index(index, index_path)
            print(f"DEBUG: [{time.time():.2f}] Saved FAISS index. Total vectors now: {index.ntotal}")

        print(f"INFO: Finished processing {original_filename} in {time.time() - start_time:.2f}s.")
        return jsonify({"annotations": annotations, "image_filename": png_filename})

    except Exception as e:
        print(f"ERROR: Processing {original_filename} failed: {e}")
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path): os.remove(temp_path)
        # --- FIX: Explicitly release model resources ---
        if model:
            del model
            gc.collect()
            print(f"DEBUG: [{time.time():.2f}] YOLO model instance for request has been released.")


@app.route('/get_feature_vector/<session_id>', methods=['POST'])
def get_feature_vector(session_id):
    start_time = time.time()
    data = request.get_json()
    image_filename = data.get('image_filename')
    box = data.get('box')
    print(f"\nDEBUG: [{time.time():.2f}] Received /get_feature_vector for {image_filename}")

    session_dir, images_dir, _ = get_session_paths(session_id)
    image_path = os.path.join(images_dir, image_filename)
    if not os.path.exists(image_path): return jsonify({"error": "Image not found on server"}), 404

    model = None
    try:
        # --- FIX: Load model per-request ---
        print(f"DEBUG: [{time.time():.2f}] Loading fresh YOLO model instance for feature extraction.")
        model = YOLO(MODEL_PATH)
        model.fuse()

        image = cv2.imread(image_path)
        x1, y1, x2, y2 = map(int, box)
        cropped_object = image[y1:y2, x1:x2]
        if cropped_object.size == 0: return jsonify({"error": "Cannot get features for a zero-size box"}), 400

        feature_vector = model.embed(source=cropped_object, save=False)[0].tolist()
        print(f"DEBUG: [{time.time():.2f}] Generated new feature vector.")

        index_path = os.path.join(session_dir, 'session.index')
        if not os.path.exists(index_path): return jsonify({"error": "FAISS index does not exist."}), 404

        index = faiss.read_index(index_path)
        index.add(np.array([feature_vector]).astype('float32'))
        faiss.write_index(index, index_path)
        print(f"DEBUG: [{time.time():.2f}] Added new vector to FAISS index. Total vectors: {index.ntotal}")

        print(f"INFO: Finished /get_feature_vector in {time.time() - start_time:.2f}s.")
        return jsonify({"feature_vector": feature_vector})

    except Exception as e:
        print(f"ERROR: get_feature_vector failed: {e}")
        return jsonify({"error": str(e)}), 500
    finally:
        # --- FIX: Explicitly release model resources ---
        if model:
            del model
            gc.collect()
            print(f"DEBUG: [{time.time():.2f}] YOLO model instance for request has been released.")


@app.route('/update_annotations/<session_id>', methods=['POST'])
def update_annotations(session_id):
    data = request.get_json()
    filename = data.get('filename')
    annotations = data.get('annotations')
    filename_base = os.path.splitext(filename)[0]
    _, _, predictions_dir = get_session_paths(session_id)
    json_path = os.path.join(predictions_dir, f"{filename_base}_predictions.json")

    try:
        with open(json_path, 'w') as f:
            json.dump(annotations, f)
        print(f"INFO: Updated annotations for {filename} successfully.")
        return jsonify({"status": "success"})
    except Exception as e:
        print(f"ERROR: Failed to update annotations for {filename}: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/search/<session_id>', methods=['POST'])
def search(session_id):
    print(f"\nDEBUG: Received /search request for session {session_id}")
    session_dir, _, predictions_dir = get_session_paths(session_id)
    index_path = os.path.join(session_dir, 'session.index')
    if not os.path.exists(index_path): return jsonify({"error": "Index not found."}), 404

    data = request.get_json()
    query_vector = np.array([data['vector']]).astype('float32')
    k = data.get('k', 50)
    # --- FIX: Get the class name from the request for filtering ---
    class_name_filter = data.get('class_name', None)
    # --- FEATURE: Get filename to exclude from search results ---
    exclude_filename = data.get('exclude_filename', None)

    if class_name_filter: print(f"DEBUG: Filtering search for class: '{class_name_filter}'")
    if exclude_filename: print(f"DEBUG: Excluding file from search: '{exclude_filename}'")

    index = faiss.read_index(index_path)

    all_predictions = []
    for f in sorted(os.listdir(predictions_dir)):
        if f.endswith('.json'):
            with open(os.path.join(predictions_dir, f), 'r') as pred_file:
                preds = json.load(pred_file)
                for p in preds:
                    if p.get('feature_vector'):
                        source_image = f.replace('_predictions.json', '.png')
                        # --- FEATURE: Exclude predictions from the current image file ---
                        if source_image == exclude_filename:
                            continue
                        p['source_image'] = source_image
                        all_predictions.append(p)

    if index.ntotal != len(all_predictions):
         # This check needs to be smarter now since we are excluding files
         # We will check against the total number of vectors in all files instead
         total_vectors_in_json = 0
         for f in sorted(os.listdir(predictions_dir)):
             if f.endswith('.json'):
                 with open(os.path.join(predictions_dir, f), 'r') as pred_file:
                     preds = json.load(pred_file)
                     for p in preds:
                         if p.get('feature_vector'):
                             total_vectors_in_json += 1
         if index.ntotal != total_vectors_in_json:
            print(f"ERROR: Index size ({index.ntotal}) and total metadata vectors ({total_vectors_in_json}) mismatch.")
            return jsonify({"error": "Index and data mismatch. Please reset session."}), 500

    if not all_predictions:
        print("DEBUG: No other images to search in.")
        return jsonify([])

    # Rebuild a temporary index for searching if we've excluded files
    search_vectors = np.array([p['feature_vector'] for p in all_predictions]).astype('float32')
    temp_index = faiss.IndexFlatL2(search_vectors.shape[1])
    temp_index.add(search_vectors)

    distances, indices = temp_index.search(query_vector, index.ntotal)
    results = []
    initial_results = [all_predictions[i] for i in indices[0] if 0 <= i < len(all_predictions)]

    if class_name_filter:
        for res in initial_results:
            if res['class_name'] == class_name_filter:
                results.append(res)
    else:
        results = initial_results

    print(f"DEBUG: Search complete. Found {len(results)} total matches. Returning top {k}.")
    return jsonify(results[:k])


@app.route('/image/<session_id>/<path:image_name>')
def serve_image(session_id, image_name):
    _, images_dir, _ = get_session_paths(session_id)
    return send_from_directory(images_dir, image_name)


@app.route('/reset_session/<session_id>', methods=['POST'])
def reset_session(session_id):
    session_dir, _, _ = get_session_paths(session_id)
    if os.path.exists(session_dir):
        shutil.rmtree(session_dir)
        print(f"INFO: --- Session {session_id} has been reset. ---")
        return jsonify({"status": "success"})
    return jsonify({"status": "not_found"})


if __name__ == '__main__':
    os.makedirs(SESSION_BASE_DIR, exist_ok=True)
    print(f"--- Starting Server on http://localhost:5000 ---")
    app.run(port=5000, debug=True, use_reloader=False)

