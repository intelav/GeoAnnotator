import os
from PIL import Image


def tile_image(image_path, output_dir, tile_size=(640, 640)):
    """
    Cuts a large image into smaller tiles.

    Args:
        image_path (str): Path to the large source image.
        output_dir (str): Directory to save the tiled images.
        tile_size (tuple): A tuple of (width, height) for the tiles.
    """
    try:
        img = Image.open(image_path)
        img_w, img_h = img.size
        tile_w, tile_h = tile_size

        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        image_name = os.path.splitext(os.path.basename(image_path))[0]

        print(f"Tiling {image_name} into {tile_w}x{tile_h} chunks...")

        # Iterate over the image and crop tiles
        for i in range(0, img_w, tile_w):
            for j in range(0, img_h, tile_h):
                # Define the box for the crop
                box = (i, j, i + tile_w, j + tile_h)

                # Crop the image
                tile = img.crop(box)

                # To avoid saving partial tiles at the edges, you can add a check
                if tile.size[0] != tile_w or tile.size[1] != tile_h:
                    # You could pad the tile to the full size or just skip it
                    print(f"  - Skipping partial tile at ({i},{j})")
                    continue

                # Save the tile
                tile_filename = f"{image_name}_tile_{i}_{j}.png"
                tile.save(os.path.join(output_dir, tile_filename))

        print(f"--- Tiling complete! Tiles saved in {output_dir} ---")

    except FileNotFoundError:
        print(f"Error: Image not found at {image_path}")
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == '__main__':
    # --- Configuration ---
    # Path to your large satellite image
    LARGE_IMAGE_PATH = '/media/avaish/aiwork/satellite-work/datasets/S2Looking/train/Image1/107.png'  # Example path

    # Directory where the smaller image tiles will be saved
    OUTPUT_TILE_DIR = 'tiled_images'

    # --- Run the tiling process ---
    tile_image(image_path=LARGE_IMAGE_PATH, output_dir=OUTPUT_TILE_DIR)

    # Now you can use the images in the OUTPUT_TILE_DIR with the annotator tool.
