import rasterio
import numpy as np
import cv2
import torch
from segment_anything import sam_model_registry, SamPredictor
import os
import json
import argparse

# --- Configuration (Defaults) ---
MODEL_TYPE = "vit_h"
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# --- Define Classes and Colors (Updated to match your ultimate model) ---
CLASSES = [
    'building', 'road', 'vehicle', 'playground', 'water_body', 'shed',
    'brick_kiln', 'solar_panel', 'stp', 'storage_tank', 'other_structure',
    'metro_shed', 'pond_dried', 'pond_filled', 'airport', 'helipad'
]
# Generate random colors for visualization
CLASS_COLORS = {name: tuple(np.random.randint(50, 255, 3).tolist()) for name in CLASSES}

# --- Globals for state management ---
current_box = []
drawing = False
display_image = None
overlay = None
all_annotations = []
is_waiting_for_class = False


def normalize_band(band_data):
    """Normalizes a single band to 0-255 uint8 for display."""
    percentile_2 = np.percentile(band_data, 2)
    percentile_98 = np.percentile(band_data, 98)
    if percentile_98 - percentile_2 == 0:
        return np.zeros_like(band_data, dtype=np.uint8)
    band_data = np.clip(band_data, percentile_2, percentile_98)
    normalized = (band_data - percentile_2) / (percentile_98 - percentile_2) * 255
    return normalized.astype(np.uint8)


def load_geotiff_as_rgb(path):
    """Loads a GeoTIFF file and converts it to a displayable RGB numpy array."""
    try:
        with rasterio.open(path) as src:
            if src.count < 3: return None
            rgb_bands = src.read([1, 2, 3])
            r, g, b = normalize_band(rgb_bands[0]), normalize_band(rgb_bands[1]), normalize_band(rgb_bands[2])
            return np.dstack((b, g, r))
    except Exception as e:
        print(f"An unexpected error occurred while loading GeoTIFF: {e}")
        return None


def redraw_all_annotations():
    """Redraws all stored annotations and their labels onto a clean image."""
    global overlay
    overlay = display_image.copy()
    alpha = 0.5

    for ann in all_annotations:
        mask = ann['mask']
        box = ann['box']
        cls = ann.get('class', 'default')
        color = CLASS_COLORS.get(cls, (255, 255, 255))

        mask_overlay = overlay.copy()
        mask_overlay[mask] = color
        cv2.addWeighted(mask_overlay, alpha, overlay, 1 - alpha, 0, overlay)
        cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]), color, 2)

        if cls != 'default' and cls is not None:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            font_thickness = 2
            text = cls
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
            text_origin_bg = (box[0], box[1] - text_height - baseline)
            text_origin = (box[0], box[1] - baseline)
            cv2.rectangle(overlay, text_origin_bg,
                          (text_origin_bg[0] + text_width, text_origin_bg[1] + text_height + baseline), color, -1)
            cv2.putText(overlay, text, text_origin, font, font_scale, (0, 0, 0), font_thickness)


def draw_callback(event, x, y, flags, param):
    """OpenCV mouse callback to draw a bounding box and trigger SAM."""
    global current_box, drawing, is_waiting_for_class

    if is_waiting_for_class: return

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        current_box = [x, y, x, y]
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            temp_overlay = overlay.copy()
            cv2.rectangle(temp_overlay, (current_box[0], current_box[1]), (x, y), (0, 255, 0), 2)
            cv2.imshow("Satellite Annotator", temp_overlay)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        current_box[2] = x
        current_box[3] = y

        if current_box[0] == current_box[2] or current_box[1] == current_box[3]:
            redraw_all_annotations()
            cv2.imshow("Satellite Annotator", overlay)
            return

        print(f"Box drawn: {current_box}. Running SAM prediction...")
        predictor = param['predictor']
        input_box = np.array(current_box)
        masks, scores, _ = predictor.predict(box=input_box[None, :], multimask_output=False)
        mask = masks[0]
        print(f"Mask generated with score: {scores[0]:.3f}")

        all_annotations.append({'box': current_box.copy(), 'mask': mask, 'class': None})
        redraw_all_annotations()
        cv2.imshow("Satellite Annotator", overlay)

        is_waiting_for_class = True
        print("\n--- SELECT A CLASS ---")
        for i, class_name in enumerate(CLASSES):
            key = i if i < 10 else chr(ord('a') + (i - 10))
            print(f"Press '{key}' for {class_name}")
        print("----------------------")


def save_annotations_to_json(image_path, annotations_dir):
    """Saves the annotations list to a JSON file named after the image."""
    annotations_to_save = [ann for ann in all_annotations if ann.get('class') is not None]
    if not annotations_to_save:
        print("No completed annotations to save.")
        return

    os.makedirs(annotations_dir, exist_ok=True)
    image_basename = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(annotations_dir, f"{image_basename}.json")
    print(f"Saving {len(annotations_to_save)} annotations to {output_path}...")

    output_data = []
    for ann in annotations_to_save:
        contours, _ = cv2.findContours(ann['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        segmentation = [contour.flatten().tolist() for contour in contours]
        output_data.append({'class': ann['class'], 'box': ann['box'], 'segmentation': segmentation})

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=4)
    print("Annotations saved successfully.")


def load_annotations_from_json(image_path, annotations_dir):
    """Loads annotations from a JSON file corresponding to the image."""
    global all_annotations
    image_basename = os.path.splitext(os.path.basename(image_path))[0]
    annotation_path = os.path.join(annotations_dir, f"{image_basename}.json")

    if not os.path.exists(annotation_path):
        print(f"No existing annotation file found at '{annotation_path}'.")
        return

    print(f"Loading annotations from {annotation_path}...")
    try:
        with open(annotation_path, 'r') as f:
            if os.fstat(f.fileno()).st_size == 0: return
            loaded_data = json.load(f)
    except Exception as e:
        print(f"Error reading annotation file: {e}")
        return

    height, width, _ = display_image.shape
    for ann_data in loaded_data:
        mask = np.zeros((height, width), dtype=np.uint8)
        seg_points_list = ann_data.get('segmentation', [])
        if seg_points_list:
            for seg_points in seg_points_list:
                contour = np.array(seg_points).reshape((-1, 1, 2)).astype(np.int32)
                cv2.fillPoly(mask, [contour], 1)

        all_annotations.append({'box': ann_data['box'], 'mask': mask.astype(bool), 'class': ann_data['class']})
    print(f"Loaded {len(all_annotations)} annotations.")


def main(args):
    global display_image, overlay, is_waiting_for_class

    try:
        if args.image.lower().endswith(('.tif', '.tiff')):
            image_bgr = load_geotiff_as_rgb(args.image)
        else:
            image_bgr = cv2.imread(args.image)
        if image_bgr is None: raise IOError("Could not load image file.")
    except Exception as e:
        print(f"Error loading image {args.image}: {e}")
        return

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    display_image = image_bgr.copy()
    overlay = image_bgr.copy()

    load_annotations_from_json(args.image, args.annotations_dir)
    redraw_all_annotations()

    print("Loading SAM model...")
    sam = sam_model_registry[MODEL_TYPE](checkpoint=args.sam_checkpoint).to(device=DEVICE)
    predictor = SamPredictor(sam)
    print("Setting image for SAM predictor...")
    predictor.set_image(image_rgb)
    print("SAM model ready.")

    window_name = "Satellite Annotator"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    params = {'predictor': predictor}
    cv2.setMouseCallback(window_name, draw_callback, params)

    print("\n--- Ready to Annotate! ---")
    print(f"Annotating image: {os.path.basename(args.image)}")
    print("1. Draw a box. 2. Assign a class (press 0-9, then a-f for 10-15). 3. 'u' to undo. 4. 'q' to SAVE and quit.")

    while True:
        cv2.imshow(window_name, overlay)
        key = cv2.waitKey(20) & 0xFF

        if key != 255:
            if is_waiting_for_class:
                key_val = -1
                if ord('0') <= key <= ord('9'):
                    key_val = key - ord('0')
                elif ord('a') <= key <= ord('f'):
                    key_val = key - ord('a') + 10

                if 0 <= key_val < len(CLASSES):
                    class_name = CLASSES[key_val]
                    all_annotations[-1]['class'] = class_name
                    print(f"Assigned class: '{class_name}'")
                    is_waiting_for_class = False
                    redraw_all_annotations()
                else:
                    print("Invalid class key. Cancelling last annotation.")
                    all_annotations.pop()
                    is_waiting_for_class = False
                    redraw_all_annotations()
            elif key == ord("q"):
                save_annotations_to_json(args.image, args.annotations_dir)
                break
            elif key == ord("u"):
                if all_annotations:
                    all_annotations.pop()
                    redraw_all_annotations()
                    print("Undid last annotation.")
                else:
                    print("No annotations to undo.")

    cv2.destroyAllWindows()
    print("Exiting.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive satellite image annotator using SAM.")
    parser.add_argument("--image", type=str, required=True, help="Path to the image file to annotate.")
    parser.add_argument("--annotations-dir", type=str, default="annotations",
                        help="Directory to load from and save to.")
    parser.add_argument("--sam-checkpoint", type=str, default="../sam_vit_h_4b8939.pth",
                        help="Path to the SAM model checkpoint file.")
    args = parser.parse_args()
    main(args)
