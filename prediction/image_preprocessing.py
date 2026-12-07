"""
Image Preprocessing Pipeline for Plant Disease Inference and Training.
Performs resizing, normalization, color space checks, and visual filtering.
"""

from typing import Tuple, Union
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import io

DEFAULT_TARGET_SIZE = (224, 224)

def load_and_preprocess_image(
    image_input: Union[str, Path, bytes, io.BytesIO, Image.Image],
    target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
    normalize: bool = True
) -> Tuple[np.ndarray, Image.Image]:
    """
    Load an image from various source formats, resize, and convert to normalized CNN input.
    Returns:
        (preprocessed_batch_tensor, pil_display_image)
        preprocessed_batch_tensor has shape (1, height, width, 3)
    """
    if isinstance(image_input, Image.Image):
        img = image_input.copy()
    elif isinstance(image_input, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image_input))
    elif isinstance(image_input, io.BytesIO):
        img = Image.open(image_input)
    elif isinstance(image_input, (str, Path)):
        img = Image.open(str(image_input))
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    # Ensure RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    display_img = img.copy()

    # Resize with high quality resampling
    img_resized = img.resize(target_size, Image.Resampling.BILINEAR)

    # Convert to numpy array
    arr = np.array(img_resized, dtype=np.float32)

    # Normalize to [0, 1]
    if normalize:
        arr = arr / 255.0

    # Expand batch dimension: (1, H, W, C)
    batch_tensor = np.expand_dims(arr, axis=0)

    return batch_tensor, display_img

def extract_preprocessing_stages(pil_img: Image.Image, target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE):
    """
    Generate intermediate visual previews of the preprocessing steps
    to display in the web interface:
    1. Original Image
    2. Resized Image
    3. Contrast Adjusted / Edge Enhanced
    4. Simulated Green-Channel Leaf Mask
    """
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
        
    resized = pil_img.resize(target_size, Image.Resampling.BILINEAR)
    enhanced = ImageOps.autocontrast(resized, cutoff=2)
    edges = resized.filter(ImageFilter.FIND_EDGES)
    
    # Calculate green vegetation excess index (2*G - R - B)
    arr = np.array(resized, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    exg = 2 * g - r - b
    exg_norm = np.clip((exg - exg.min()) / (exg.max() - exg.min() + 1e-5) * 255, 0, 255).astype(np.uint8)
    mask_img = Image.fromarray(exg_norm)

    return {
        "original": pil_img,
        "resized": resized,
        "enhanced": enhanced,
        "edges": edges,
        "leaf_mask": mask_img
    }
