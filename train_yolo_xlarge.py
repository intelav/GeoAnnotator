from ultralytics import YOLO
import os


def main():
    """
    This script trains the most powerful YOLOv8x model on your custom dataset
    with data augmentation enabled for maximum performance.
    """
    # --- Configuration ---
    DATA_YAML_PATH = os.path.join("yolo_dataset_split", "data.yaml")
    MODEL_CONFIG = 'yolov8x.pt'
    EPOCHS = 150
    IMAGE_SIZE = 640
    BATCH_SIZE = 2

    project_name = 'runs/detect'
    run_name = 'satellite_detector_v5_xlarge_augmented'

    # 1. Validate that the data.yaml file exists
    if not os.path.exists(DATA_YAML_PATH):
        print(f"Error: YOLO config file not found at '{DATA_YAML_PATH}'")
        return

    # 2. Load the pre-trained YOLO model
    print(f"Loading pre-trained model: {MODEL_CONFIG}")
    model = YOLO(MODEL_CONFIG)

    # 3. Start the training process
    # The detailed logs will be printed directly to the console by the YOLO library.
    model.train(
        data=DATA_YAML_PATH,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        name=run_name,
        project=project_name,
        exist_ok=True,
        augment=True,
        fliplr=0.5,
        flipud=0.5,
        degrees=25,
        scale=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        verbose=True
    )


if __name__ == "__main__":
    main()
