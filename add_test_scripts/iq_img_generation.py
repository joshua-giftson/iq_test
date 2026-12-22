import matplotlib.pyplot as plt
import numpy as np
import pydicom
from scipy.ndimage import gaussian_filter

# ==========================================
# USER CONFIGURATION VARIABLES
# ==========================================
DICOM_PATH = "sample chest x-ray.dcm"
OUTPUT_PATH = "filtered_noisy_chest_x-ray.dcm"

# Adjust these variables to control processing intensity
GAUSSIAN_SIGMA = 2
NOISE_MAGNITUDE = (
    0.03  # Higher = stronger Poisson noise (scales photon counts)
)


# ==========================================
# PROCESSING PIPELINE
# ==========================================
def process_dicom():
    # 1. Load the DICOM file
    ds = pydicom.dcmread(DICOM_PATH)

    # 2. Extract raw pixel array and apply intensity conversions
    original_pixel_array = ds.pixel_array
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    image_data = original_pixel_array.astype(np.float32) * slope + intercept

    # 3. Apply Gaussian filter
# 3. Apply Gaussian filter
    smoothed_image = gaussian_filter(image_data, sigma=GAUSSIAN_SIGMA)

    # 4. Apply Intensity-Dependent Poisson Noise
    clipped_img = np.clip(smoothed_image, 0, None)
    if NOISE_MAGNITUDE > 0:
        # Scale to photon domain based on magnitude
        scaled_counts = clipped_img * NOISE_MAGNITUDE
        # Draw from Poisson distribution and scale back
        noisy_counts = np.random.poisson(np.maximum(scaled_counts, 0))
        processed_image = noisy_counts / NOISE_MAGNITUDE
    else:
        processed_image = smoothed_image

    # ==========================================
    # CLAMP INTENSITY TO SAFE VALID RANGE
    # ==========================================
    # Ensures values stay within your expected X-ray detector limits (e.g., 0 to 4095)
    processed_image = np.clip(processed_image, 0.0, 4095.0)

    # ==========================================
    # SAVE MODIFIED IMAGE TO DICOM
    # ==========================================
    # Reverse scale: stored_value = (image_value - intercept) / slope
    stored_image = (processed_image - intercept) / slope

    # Clip and cast back to original DICOM data type
    stored_image = np.clip(
        stored_image,
        np.iinfo(original_pixel_array.dtype).min,
        np.iinfo(original_pixel_array.dtype).max,
    ).astype(original_pixel_array.dtype)

    # Update dataset and save
    ds.PixelData = stored_image.tobytes()
    ds.Rows, ds.Columns = stored_image.shape
    ds.save_as(OUTPUT_PATH)
    print(f"[Success] Saved processed DICOM to: {OUTPUT_PATH}")

    # ==========================================
    # VISUALIZATION (Side-by-Side)
    # ==========================================
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    im1 = axes[0].imshow(image_data, cmap="gray")
    axes[0].set_title(
        f"Original DICOM\nPatient: {getattr(ds, 'PatientName', 'Unknown')}"
    )
    axes[0].axis("off")
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04, label="Intensity")

    im2 = axes[1].imshow(processed_image, cmap="gray")
    axes[1].set_title(
        f"Processed ($\sigma$={GAUSSIAN_SIGMA}, Noise Mag={NOISE_MAGNITUDE})"
    )
    axes[1].axis("off")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04, label="Intensity")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    process_dicom()