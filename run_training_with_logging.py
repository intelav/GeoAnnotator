import subprocess
import sys
import os


def main():
    """
    This script launches the YOLO training process and captures all console
    output to a log file in real-time.
    """
    # --- Central Configuration ---
    # Define all your training parameters here.
    project_name = 'runs/detect'
    run_name = 'satellite_detector_v4_large'
    model_config = 'yolov8l.pt'
    epochs = 100
    batch_size = 2
    image_size = 640

    # --- Setup logging directory based on configuration ---
    results_dir = os.path.join(project_name, run_name)
    os.makedirs(results_dir, exist_ok=True)
    log_file_path = os.path.join(results_dir, 'training_log.txt')

    # --- NEW: Build the command with all parameters ---
    # This command will pass your settings to the train_yolo_seg.py script.
    command = [
        sys.executable,
        "train_yolo_seg.py",
        "--model", model_config,
        "--epochs", str(epochs),
        "--batch", str(batch_size),
        "--imgsz", str(image_size),
        "--run-name", run_name,
        "--project-name", project_name
    ]

    print(f"--- Starting Training ---")
    print(f"Run Name: {run_name}")
    print(f"Model: {model_config}")
    print(f"Epochs: {epochs}, Batch Size: {batch_size}")
    print(f"Logs will be saved to: {log_file_path}")
    print("-" * 25)

    # Open the log file to write to
    with open(log_file_path, 'w') as log_file:
        # Start the training script as a subprocess
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding='utf-8'
        )

        # Read the output from the subprocess line by line
        for line in process.stdout:
            sys.stdout.write(line)
            log_file.write(line)
            log_file.flush()

    # Wait for the process to complete
    process.wait()

    if process.returncode == 0:
        print("\n--- Training successfully completed! ---")
    else:
        print(f"\n--- Training failed with exit code {process.returncode} ---")

    print(f"Full log saved at: {log_file_path}")


if __name__ == "__main__":
    main()
