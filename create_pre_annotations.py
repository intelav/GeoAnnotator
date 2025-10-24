import os
import cv2
import torch
import argparse
import json
import numpy as np
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
import glob


def main(args):
    """
    This script uses a trained YOLO model to pre-annotate a directory of new images.
    It detects objects, uses SAM to refine the masks, and saves the results
    as JSON files that can be loaded by the interactive annotator.
    """
    # --- Configuration ---
    YOLO_MODEL_PATH = args.model
    IMAGE_DIR = args.image_dir
    ANNOTATIONS_DIR = args.output_dir
    SAM_CHECKPOINT_PATH = "../weights/sam_vit_h_4b8939.pth"
    MODEL_TYPE = "vit_h"
    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    CONFIDENCE_THRESHOLD = 0.3  # Use a slightly higher confidence for pre-annotation

    # --- 1. Validate paths ---
    if not os.path.exists(YOLO_MODEL_PATH):
        print(f"Error: YOLO model not found at '{YOLO_MODEL_PATH}'")
        return
    if not os.path.isdir(IMAGE_DIR):
        print(f"Error: Image directory not found at '{IMAGE_DIR}'")
        return
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)

    # --- 2. Load Models (once, for efficiency) ---
    print("Loading YOLO and SAM models...")
    yolo_model = YOLO(YOLO_MODEL_PATH)
    sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT_PATH).to(device=DEVICE)
    sam_predictor = SamPredictor(sam)
    print("Models loaded successfully.")

    # --- 3. Find all images to process ---
    image_paths = glob.glob(os.path.join(IMAGE_DIR, "*.tif"))
    print(f"Found {len(image_paths)} images to process.")

    # --- 4. Loop through each image and pre-annotate ---
    for image_path in image_paths:
        image_basename = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(ANNOTATIONS_DIR, f"{image_basename}.json")

        # --- NEW: Skip if annotation already exists ---
        if os.path.exists(output_path):
            print(f"Annotation for {os.path.basename(image_path)} already exists. Skipping.")
            continue

        print(f"\n--- Processing: {os.path.basename(image_path)} ---")

        # Load and Prepare Image
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"  - Error: Could not read image. Skipping.")
            continue
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        sam_predictor.set_image(image_rgb)

        # Run YOLO Detection
        results = yolo_model.predict(source=image, conf=CONFIDENCE_THRESHOLD, verbose=False)
        result = results[0]
        boxes = result.boxes
        print(f"  - Found {len(boxes)} objects.")

        # Process Detections and Generate Annotations
        pre_annotations = []
        if len(boxes) > 0:
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                class_id = int(box.cls[0].cpu().numpy())
                class_name = yolo_model.names[class_id]

                masks, _, _ = sam_predictor.predict(box=xyxy, multimask_output=False)
                mask = masks[0]

                pre_annotations.append({'class': class_name, 'box': xyxy.tolist(), 'mask': mask})

        # Save the Pre-Annotations to JSON
        if not pre_annotations:
            print("  - No objects found above threshold. No annotation file created.")
            continue

        output_data = []
        for ann in pre_annotations:
            contours, _ = cv2.findContours(ann['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            segmentation = [contour.flatten().tolist() for contour in contours]
            output_data.append({'class': ann['class'], 'box': ann['box'], 'segmentation': segmentation})

        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=4)
        print(f"  - Saved {len(pre_annotations)} pre-annotations to {output_path}")

    print("\n--- Batch Pre-annotation complete! ---")
    print("You can now correct and complete the labels using interactive_annotator.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Use a trained YOLO model to pre-annotate a directory of images.")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to the trained YOLOv8 model weights file (best.pt).")
    parser.add_argument("--image-dir", type=str, required=True,
                        help="Path to the directory of new images to pre-annotate.")
    parser.add_argument("--output-dir", type=str, default="annotations",
                        help="Directory to save the output annotation JSON files.")
    args = parser.parse_args()
    main(args)
