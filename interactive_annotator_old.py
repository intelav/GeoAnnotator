import rasterio
import numpy as np
import cv2
import torch
from segment_anything import sam_model_registry, SamPredictor
import os
import json

# --- Configuration ---
# UPDATE THIS PATH to your GeoTIFF file
IMAGE_PATH = "/media/avaish/aiwork/satellite-work/datasets/sat-images/Dataset/Main_Dataset/images/tile_1.3.tif"
# UPDATE THIS PATH to your SAM weights file
SAM_CHECKPOINT_PATH = "../weights/sam_vit_h_4b8939.pth"
MODEL_TYPE = "vit_h"
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
OUTPUT_ANNOTATIONS_PATH = "annotations.json"

# --- NEW: Define Classes and Colors ---
# Add or change classes as needed. The key pressed will correspond to the index + 1.
# E.g., Press '1' for 'building', '2' for 'vehicle'.
CLASSES = ['building', 'vehicle', 'road', 'field']
# BGR Colors
CLASS_COLORS = {
    'building': (255, 0, 0),  # Blue
    'vehicle': (0, 0, 255),  # Red
    'road': (255, 255, 0),  # Cyan
    'field': (0, 255, 0),  # Green
    'default': (255, 255, 255)  # White
}

# --- Globals for state management ---
current_box = []
drawing = False
display_image = None
overlay = None
all_annotations = []
is_waiting_for_class = False  # New state to wait for user input


def normalize_band(band_data):
    """Normalizes a single band to 0-255 uint8 for display."""
    percentile_2 = np.percentile(band_data, 2)
    percentile_98 = np.percentile(band_data, 98)
    band_data = np.clip(band_data, percentile_2, percentile_98)
    normalized = (band_data - percentile_2) / (percentile_98 - percentile_2) * 255
    return normalized.astype(np.uint8)


def load_geotiff_as_rgb(path):
    """Loads a GeoTIFF file and converts it to a displayable RGB numpy array."""
    print(f"Loading GeoTIFF from: {path}")
    try:
        with rasterio.open(path) as src:
            if src.count < 3:
                print("Error: Image has fewer than 3 bands.")
                return None
            print(f"Image has {src.count} bands. Reading bands 1, 2, and 3 for RGB.")
            rgb_bands = src.read([1, 2, 3])
            r = normalize_band(rgb_bands[0])
            g = normalize_band(rgb_bands[1])
            b = normalize_band(rgb_bands[2])
            rgb_image = np.dstack((b, g, r))
            return rgb_image
    except rasterio.errors.RasterioIOError as e:
        print(f"Error opening image with rasterio: {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None


def redraw_all_annotations():
    """Redraws all stored annotations onto a clean image."""
    global overlay
    overlay = display_image.copy()
    alpha = 0.5

    for ann in all_annotations:
        mask = ann['mask']
        box = ann['box']
        cls = ann.get('class', 'default')  # Use 'default' if class is not set
        color = CLASS_COLORS.get(cls, CLASS_COLORS['default'])

        mask_overlay = overlay.copy()
        mask_overlay[mask] = color
        cv2.addWeighted(mask_overlay, alpha, overlay, 1 - alpha, 0, overlay)
        cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]), color, 2)


def draw_callback(event, x, y, flags, param):
    """OpenCV mouse callback to draw a bounding box and trigger SAM."""
    global current_box, drawing, display_image, overlay, is_waiting_for_class

    if is_waiting_for_class:  # If waiting for a class label, do nothing
        return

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

        # Add the annotation with a temporary 'None' class
        all_annotations.append({'box': current_box.copy(), 'mask': mask, 'class': None})

        # Redraw to show the new mask (will use default color)
        redraw_all_annotations()
        cv2.imshow("Satellite Annotator", overlay)

        # Prompt user for class
        is_waiting_for_class = True
        print("\n--- SELECT A CLASS ---")
        for i, class_name in enumerate(CLASSES):
            print(f"Press '{i + 1}' for {class_name}")
        print("----------------------")


def save_annotations_to_json():
    """Saves the annotations list to a JSON file."""
    if not all_annotations:
        print("No annotations to save.")
        return

    # Filter out any annotations that haven't been assigned a class
    annotations_to_save = [ann for ann in all_annotations if ann.get('class') is not None]
    if not annotations_to_save:
        print("No completed annotations to save.")
        return

    print(f"Saving {len(annotations_to_save)} annotations to {OUTPUT_ANNOTATIONS_PATH}...")

    output_data = []
    for ann in annotations_to_save:
        contours, _ = cv2.findContours(ann['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        segmentation = [contour.flatten().tolist() for contour in contours]
        output_data.append({'class': ann['class'], 'box': ann['box'], 'segmentation': segmentation})

    with open(OUTPUT_ANNOTATIONS_PATH, 'w') as f:
        json.dump(output_data, f, indent=4)
    print("Annotations saved successfully.")


def load_annotations_from_json():
    """Loads annotations from a JSON file and reconstructs the masks."""
    global all_annotations
    if not os.path.exists(OUTPUT_ANNOTATIONS_PATH):
        print("No existing annotations file found.")
        return

    print(f"Loading annotations from {OUTPUT_ANNOTATIONS_PATH}...")
    try:
        with open(OUTPUT_ANNOTATIONS_PATH, 'r') as f:
            # Check if file is empty before trying to load
            if os.fstat(f.fileno()).st_size == 0:
                print("Annotations file is empty.")
                return
            loaded_data = json.load(f)
    except json.JSONDecodeError:
        print("Error: Could not decode JSON. The annotations file might be corrupted.")
        return
    except Exception as e:
        print(f"An unexpected error occurred while loading annotations: {e}")
        return

    # We need image dimensions to reconstruct the mask
    height, width, _ = display_image.shape

    for ann_data in loaded_data:
        mask = np.zeros((height, width), dtype=np.uint8)
        # Convert segmentation polygons back into a mask
        for seg_points in ann_data['segmentation']:
            contour = np.array(seg_points).reshape((-1, 1, 2)).astype(np.int32)
            cv2.fillPoly(mask, [contour], 1)

        all_annotations.append({
            'box': ann_data['box'],
            'mask': mask.astype(bool),
            'class': ann_data['class']
        })
    print(f"Loaded {len(all_annotations)} annotations.")


def main():
    global display_image, overlay, is_waiting_for_class

    image_bgr = load_geotiff_as_rgb(IMAGE_PATH)
    if image_bgr is None: return

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    display_image = image_bgr.copy()
    overlay = image_bgr.copy()

    # Load existing annotations before doing anything else
    load_annotations_from_json()
    redraw_all_annotations()

    print("Loading SAM model...")
    sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT_PATH).to(device=DEVICE)
    predictor = SamPredictor(sam)
    print("Setting image for SAM predictor...")
    predictor.set_image(image_rgb)
    print("SAM model ready.")

    cv2.namedWindow("Satellite Annotator")
    params = {'predictor': predictor}
    cv2.setMouseCallback("Satellite Annotator", draw_callback, params)

    print("\n--- Ready to Annotate! ---")
    print("1. Draw a box to segment an object.")
    print("2. Follow console prompts to assign a class.")
    print("3. Press 'u' to undo. Press 'q' to SAVE and quit.")

    while True:
        cv2.imshow("Satellite Annotator", overlay)
        # Wait for 20ms. This makes the UI responsive.
        key = cv2.waitKey(20) & 0xFF

        # The value for "no key pressed" is 255.
        # We only process a key if it's NOT 255.
        if key != 255:
            if is_waiting_for_class:
                # Expecting a number key '1', '2', etc.
                key_val = key - ord('0')
                if 1 <= key_val <= len(CLASSES):
                    class_name = CLASSES[key_val - 1]
                    all_annotations[-1]['class'] = class_name  # Assign class to the last annotation
                    print(f"Assigned class: '{class_name}'")
                    is_waiting_for_class = False
                    redraw_all_annotations()  # Redraw with the correct color
                else:
                    # Any other key will cancel the annotation
                    print("Invalid class key. Cancelling last annotation.")
                    all_annotations.pop()
                    is_waiting_for_class = False
                    redraw_all_annotations()

            elif key == ord("q"):
                save_annotations_to_json()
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
    main()
