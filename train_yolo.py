from ultralytics import YOLO
import os
import argparse


def main(args):
    """
    This script trains a YOLOv8 model on your custom dataset using
    parameters passed from the command line.
    """
    # --- Configuration is now passed via args ---
    DATA_YAML_PATH = os.path.join("yolo_dataset_split", "data.yaml")

    # 1. Validate that the data.yaml file exists
    if not os.path.exists(DATA_YAML_PATH):
        print(f"Error: YOLO config file not found at '{DATA_YAML_PATH}'")
        return

    # 2. Load the pre-trained YOLO model
    print(f"Loading pre-trained model: {args.model}")
    model = YOLO(args.model)

    # 3. Start the training process
    # All parameters are now taken from the 'args' object.
    model.train(
        data=DATA_YAML_PATH,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.run_name,
        project=args.project_name,
        exist_ok=True
        # augment=True,
        # fliplr=0.5,
        # flipud=0.0,
        # degrees=15,
        # scale=0.1,
        # hsv_h=0.015,
        # hsv_s=0.7,
        # hsv_v=0.4,
        # mosaic=1.0,  # NEW: Added mosaic augmentation, very effective for this task.
        # verbose=True
    )


if __name__ == "__main__":
    # --- NEW: Use argparse to accept all parameters from the launcher script ---
    parser = argparse.ArgumentParser(description="YOLOv8 Training Script")
    parser.add_argument("--model", type=str, required=True, help="YOLO model configuration file (e.g., yolov8l.pt)")
    parser.add_argument("--epochs", type=int, required=True, help="Number of training epochs")
    parser.add_argument("--batch", type=int, required=True, help="Batch size for training")
    parser.add_argument("--imgsz", type=int, required=True, help="Image size for training")
    parser.add_argument("--run-name", type=str, required=True, help="Name for the training run directory")
    parser.add_argument("--project-name", type=str, required=True, help="Name for the project directory")

    args = parser.parse_args()
    main(args)
