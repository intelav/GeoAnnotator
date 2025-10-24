from ultralytics import YOLO
import cv2
import os
import argparse


def main(args):
    """
    This script runs your trained YOLOv8 model on a new image to detect objects
    and saves the result to a file.
    """
    # --- Configuration ---
    MODEL_PATH = args.model
    IMAGE_PATH = args.image
    OUTPUT_DIR = args.output_dir
    CONFIDENCE_THRESHOLD = 0.25

    # 1. Validate paths
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model weights not found at '{MODEL_PATH}'")
        return
    if not os.path.exists(IMAGE_PATH):
        print(f"Error: Image not found at '{IMAGE_PATH}'")
        return

    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 2. Load the trained YOLO model
    print(f"Loading trained model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # 3. Manually load and prepare the image to handle multiple channels
    image = cv2.imread(IMAGE_PATH, cv2.IMREAD_UNCHANGED)
    if image is None:
        print(f"Error: Could not read image at '{IMAGE_PATH}'")
        return

    if image.shape[2] == 4:
        print("Image has 4 channels. Converting to 3 channels (BGR)...")
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    # 4. Run inference on the image
    print(f"Running detection on: {os.path.basename(IMAGE_PATH)}")
    results = model.predict(source=image, conf=CONFIDENCE_THRESHOLD)
    result = results[0]

    # 5. Draw the results on the image
    output_image = result.plot()

    # --- NEW: Save the output image ---
    output_filename = f"{os.path.splitext(os.path.basename(IMAGE_PATH))[0]}_prediction.png"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    cv2.imwrite(output_path, output_image)
    print(f"\n--- Detection Complete! ---")
    print(f"Found {len(result.boxes)} objects.")
    print(f"Result saved to: {output_path}")

    # 6. Display the output image (optional)
    window_name = "YOLOv8 Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    img_height, img_width, _ = output_image.shape
    cv2.resizeWindow(window_name, img_width, img_height)
    cv2.imshow(window_name, output_image)
    print("Press any key in the image window to exit.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLOv8 object detection on an image and save the result.")
    parser.add_argument(
        "--model",
        type=str,
        default="runs/detect/satellite_detector_v2/weights/best.pt",
        help="Path to the trained YOLOv8 model weights file (best.pt)."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the image file for detection."
    )
    # --- NEW: Argument to specify where to save the output ---
    parser.add_argument(
        "--output-dir",
        type=str,
        default="predicted_images",
        help="Directory to save the prediction images."
    )
    args = parser.parse_args()
    main(args)
