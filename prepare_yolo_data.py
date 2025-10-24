import json
import os
import cv2
import glob
import yaml
import random
import shutil

# --- Configuration ---
ANNOTATIONS_DIR = "annotations"
SOURCE_IMAGES_DIR = "/media/avaish/aiwork/satellite-work/datasets/sat-images/Dataset/Main_Dataset/images"
OUTPUT_DATASET_DIR = "yolo_dataset_split"

SPLIT_RATIO = {
    'train': 0.8,
    'val': 0.1,
    'test': 0.1
}

CLASSES = ['building', 'vehicle', 'road', 'field', 'tree', 'water', 'playground', 'hut']


def clamp(value, min_val=0.0, max_val=1.0):
    """Clamps a value between a minimum and maximum."""
    return max(min_val, min(value, max_val))


def convert_to_yolo_format(box, img_width, img_height):
    """
    Converts a bounding box to YOLO format and clamps values to prevent corruption.
    """
    xmin, ymin, xmax, ymax = box

    x_center = (xmin + xmax) / 2
    y_center = (ymin + ymax) / 2
    width = xmax - xmin
    height = ymax - ymin

    # Normalize and clamp values to be within [0.0, 1.0]
    x_center_norm = clamp(x_center / img_width)
    y_center_norm = clamp(y_center / img_height)
    width_norm = clamp(width / img_width)
    height_norm = clamp(height / img_height)

    return x_center_norm, y_center_norm, width_norm, height_norm


def create_yolo_yaml():
    """Creates the data.yaml file required for YOLO training."""
    yaml_path = os.path.join(OUTPUT_DATASET_DIR, "data.yaml")
    data = {
        'path': os.path.abspath(OUTPUT_DATASET_DIR),
        'train': os.path.join("images", "train"),
        'val': os.path.join("images", "val"),
        'test': os.path.join("images", "test"),
        'nc': len(CLASSES),
        'names': CLASSES
    }
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, sort_keys=False, default_flow_style=False)
    print(f"\nCreated YOLO config file at: {yaml_path}")


def main():
    """Main function to split data and create YOLO dataset."""
    if not os.path.isdir(ANNOTATIONS_DIR):
        print(f"Error: Annotations directory not found at '{ANNOTATIONS_DIR}'")
        return

    if os.path.exists(OUTPUT_DATASET_DIR):
        print(f"Removing existing dataset directory: '{OUTPUT_DATASET_DIR}'")
        shutil.rmtree(OUTPUT_DATASET_DIR)
    print(f"Creating new dataset directory: '{OUTPUT_DATASET_DIR}'")

    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(OUTPUT_DATASET_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DATASET_DIR, 'labels', split), exist_ok=True)

    json_files = glob.glob(os.path.join(ANNOTATIONS_DIR, "*.json"))
    valid_pairs = []
    for json_file_path in json_files:
        base_name = os.path.splitext(os.path.basename(json_file_path))[0]
        source_image_path = os.path.join(SOURCE_IMAGES_DIR, f"{base_name}.tif")
        if os.path.exists(source_image_path):
            valid_pairs.append({'json': json_file_path, 'image': source_image_path, 'base_name': base_name})
        else:
            print(f"Warning: Corresponding image for '{os.path.basename(json_file_path)}' not found. Skipping.")

    if not valid_pairs:
        print("Error: No valid image/annotation pairs found.")
        return

    random.shuffle(valid_pairs)
    total_files = len(valid_pairs)
    train_end = int(total_files * SPLIT_RATIO['train'])
    val_end = train_end + int(total_files * SPLIT_RATIO['val'])

    splits = {
        'train': valid_pairs[:train_end],
        'val': valid_pairs[train_end:val_end],
        'test': valid_pairs[val_end:]
    }

    for split_name, files in splits.items():
        print(f"\nProcessing {len(files)} files for the '{split_name}' set...")
        for pair in files:
            base_name = pair['base_name']
            image = cv2.imread(pair['image'])
            if image is None: continue
            img_height, img_width, _ = image.shape

            with open(pair['json'], 'r') as f:
                annotations = json.load(f)

            yolo_labels = []
            for ann in annotations:
                class_name = ann.get('class')
                if class_name not in CLASSES: continue
                class_id = CLASSES.index(class_name)
                box = ann.get('box')
                x_center, y_center, width, height = convert_to_yolo_format(box, img_width, img_height)
                yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

            if not yolo_labels: continue

            output_label_path = os.path.join(OUTPUT_DATASET_DIR, 'labels', split_name, f"{base_name}.txt")
            output_image_path = os.path.join(OUTPUT_DATASET_DIR, 'images', split_name, f"{base_name}.png")

            with open(output_label_path, 'w') as f:
                f.write("\n".join(yolo_labels))
            cv2.imwrite(output_image_path, image)

    create_yolo_yaml()
    print("\n--- Data Preparation Complete! ---")
    print(f"Split dataset ready in: '{OUTPUT_DATASET_DIR}'")


if __name__ == "__main__":
    main()
