import rasterio
import matplotlib.pyplot as plt

image_path = "/media/avaish/aiwork/satellite-work/datasets/sat-images/Dataset/Main_Dataset/images/tile_1.1.tif"

try:
    with rasterio.open(image_path) as src:
        # 1. Check for Coordinate Reference System (CRS)
        crs = src.crs
        if crs:
            print(f"CRS (Coordinate Reference System): {crs.to_string()}")
            print(f"Is Projected CRS: {crs.is_projected}")
            print(f"Is Geographic CRS: {crs.is_geographic}")
        else:
            print("No CRS information found (likely not a GeoTIFF).")

        # 2. Check for Transform (affine transformation for pixel-to-world coordinates)
        transform = src.transform
        # A typical non-georeferenced image will have a default identity-like transform
        # or one that just scales pixels without world coordinates.
        # A GeoTIFF will have a meaningful transform.
        if transform:
            print(f"Affine Transform: {transform}")
            # A common indicator for non-georeferenced images is a transform like (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            # or similar, often indicating pixel coordinates only.
            # Real GeoTIFFs will have non-zero or specific values for the world coordinates.
            # A simple check: if the upper-left x and y are not 0, it's a good sign.
            if transform.xoff != 0.0 or transform.yoff != 0.0 or transform.a != 1.0 or transform.e != 1.0:
                 print("Transform indicates georeferencing (xoff/yoff/scale are not default).")
            else:
                 print("Transform appears to be default/identity (may not be georeferenced).")

        # 3. Check for Bounds (geospatial extent)
        bounds = src.bounds
        if bounds.left != 0.0 or bounds.bottom != 0.0 or bounds.right != src.width or bounds.top != src.height:
            print(f"Geospatial Bounds (left, bottom, right, top): {bounds}")
        else:
            print("Bounds appear to be in pixel coordinates (may not be georeferenced).")


        # Conclusion based on checks
        if crs and (transform.xoff != 0.0 or transform.yoff != 0.0 or transform.a != 1.0 or transform.e != 1.0):
            print("\n**Conclusion: This is very likely a GeoTIFF.**")
        else:
            print("\n**Conclusion: This does not appear to be a GeoTIFF (lacks CRS or meaningful transform).**")

        # Display the image (optional, but useful for visual confirmation)
        img = src.read(1)  # First band
        plt.imshow(img, cmap='gray')
        plt.title(f"Image: {image_path.split('/')[-1]}")
        plt.colorbar()
        plt.show()

except rasterio.errors.RasterioIOError as e:
    print(f"Error opening image: {e}")
    print("Make sure the file path is correct and the file is a valid TIFF/GeoTIFF.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")