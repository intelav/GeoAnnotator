import os
import torch
import cv2
import argparse
import numpy as np

# --- Globals for mouse interaction ---
all_boxes = []  # Stores all confirmed bounding boxes
current_box = []  # The box being currently drawn
drawing = False  # True if the mouse is currently being pressed


def draw_bounding_box(event, x, y, flags, param):
    """
    OpenCV mouse callback function to draw multiple bounding boxes.
    """
    global all_boxes, current_box, drawing

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        # Start a new box at the mouse position
        current_box = [x, y, x, y]

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            # Update the end coordinates of the box as the mouse moves
            current_box[2] = x
            current_box[3] = y

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        # Finalize the current box
        current_box[2] = x
        current_box[3] = y
        # Add the completed box to our list of boxes
        all_boxes.append(current_box)
        # Reset current_box
        current_box = []


def main(args):
    """
    Main function to run SAM segmentation with multiple interactive bounding box prompts.
    """
    # SETUP
    # ===========================================================================
    HOME = os.getcwd()
    print("HOME:", HOME)

    WEIGHTS_DIR = os.path.join(HOME, "weights")
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    CHECKPOINT_NAME = "sam_vit_h_4b8939.pth"
    CHECKPOINT_PATH = os.path.join(WEIGHTS_DIR, CHECKPOINT_NAME)

    if not os.path.isfile(CHECKPOINT_PATH):
        print("Downloading SAM weights...")
        import wget
        wget.download(
            "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
            out=CHECKPOINT_PATH
        )
        print("\nDownload complete.")

    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    MODEL_TYPE = "vit_h"
    print(f"Using device: {DEVICE}")

    # LOAD MODEL
    # ===========================================================================
    from segment_anything import sam_model_registry, SamPredictor

    sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH).to(device=DEVICE)
    predictor = SamPredictor(sam)
    print("Model loaded successfully.")

    # LOAD IMAGE AND START INTERACTIVE SESSION
    # ===========================================================================
    if not os.path.isfile(args.image):
        print(f"Error: Image not found at {args.image}")
        return

    print(f"Processing image: {args.image}")

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        print(f"Error: Could not read the image file at {args.image}")
        return

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Set the image for the predictor
    predictor.set_image(image_rgb)

    cv2.namedWindow("image")
    cv2.setMouseCallback("image", draw_bounding_box)

    print("\nInstructions:")
    print("1. Draw bounding boxes around the objects you want to segment.")
    print("2. Press 'c' to confirm the boxes and run segmentation.")
    print("3. Press 'u' to undo the last box.")
    print("4. Press 'r' to reset and clear all boxes.")
    print("5. Press 'q' to quit without saving.")

    while True:
        # Create a clean copy of the image to draw on in each frame
        display_image = image_bgr.copy()

        # Draw all confirmed boxes in blue
        for box in all_boxes:
            cv2.rectangle(display_image, (box[0], box[1]), (box[2], box[3]), (255, 0, 0), 2)

        # Draw the box currently being drawn in green
        if drawing and current_box:
            cv2.rectangle(display_image, (current_box[0], current_box[1]), (current_box[2], current_box[3]),
                          (0, 255, 0), 2)

        cv2.imshow("image", display_image)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("r"):  # Reset all boxes
            all_boxes.clear()
            print("All boxes cleared.")

        elif key == ord("u"):  # Undo last box
            if all_boxes:
                all_boxes.pop()
                print("Last box undone.")
            else:
                print("No boxes to undo.")

        elif key == ord("c"):  # Confirm bounding boxes
            if len(all_boxes) > 0:
                print(f"{len(all_boxes)} boxes confirmed. Running segmentation...")
                break
            else:
                print("No bounding boxes drawn. Please draw at least one box.")

        elif key == ord("q"):  # Quit
            print("Quitting.")
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()

    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    print(f"Saving cutouts to directory: {args.output}")

    # PROCESS EACH BOX
    # ===========================================================================
    for i, box in enumerate(all_boxes):
        print(f"Processing box {i + 1}/{len(all_boxes)}...")
        input_box = np.array(box)

        masks, scores, logits = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=input_box[None, :],
            multimask_output=False,
        )

        # COMPOSITE AND SAVE
        # =======================================================================
        mask = masks[0]

        # --- CREATE THE BACKGROUND ---
        if args.bg_mode == 'blur':
            # Create a blurred version of the original image
            background = cv2.GaussianBlur(image_bgr, (51, 51), 0)
        elif args.bg_mode == 'color':
            # Create a solid color background
            try:
                # Parse BGR color string
                color = tuple(map(int, args.bg_color.split(',')))
                if len(color) != 3: raise ValueError
            except (ValueError, AttributeError):
                print(f"Warning: Invalid color format '{args.bg_color}'. Defaulting to white.")
                color = (255, 255, 255)  # Default to white
            background = np.full(image_bgr.shape, color, dtype=np.uint8)

        # --- CREATE THE COMPOSITE IMAGE ---
        # Copy the original pixels where the mask is True onto the background
        composite_image = background.copy()
        composite_image[mask] = image_bgr[mask]

        # --- CROP THE CUTOUT TO THE OBJECT ---
        y_indices, x_indices = np.where(mask)
        if y_indices.size > 0 and x_indices.size > 0:
            x_min, x_max = x_indices.min(), x_indices.max()
            y_min, y_max = y_indices.min(), y_indices.max()

            # Crop the image to this bounding box
            cropped_composite = composite_image[y_min:y_max + 1, x_min:x_max + 1]
        else:
            # Handle cases where the mask might be empty
            print(f"  - Warning: Empty mask for box {i + 1}. Skipping save.")
            continue

        # Generate filename and save the cropped composite
        output_filename = f"cutout_{i + 1}.jpg"
        output_filepath = os.path.join(args.output, output_filename)
        cv2.imwrite(output_filepath, cropped_composite)

    print(f"\nSuccessfully saved {len(all_boxes)} cutout images to '{args.output}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run SAM to cut out multiple objects from an image using interactive bounding boxes."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input image."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="cutouts",
        help="Path to the directory to save the cutout images. It will be created if it doesn't exist."
    )
    parser.add_argument(
        "--bg-mode",
        type=str,
        default="blur",
        choices=['blur', 'color'],
        help="Background mode for the cutout: 'blur' (default) or 'color'."
    )
    parser.add_argument(
        "--bg-color",
        type=str,
        default="255,255,255",
        help="BGR color for the background if --bg-mode is 'color'. Example: '255,255,255' for white."
    )

    args = parser.parse_args()
    main(args)
