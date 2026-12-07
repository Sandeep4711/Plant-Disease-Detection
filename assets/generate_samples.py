"""
Generate high quality representative sample leaf images for interactive testing.
"""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BASE_DIR / "assets" / "sample_images"

def create_samples():
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(100)

    def base_leaf(color_rgb=(50, 140, 45)):
        img = Image.new("RGB", (300, 300), (245, 245, 245))
        draw = ImageDraw.Draw(img)
        # Leaf polygon / ellipse
        draw.ellipse([60, 40, 240, 260], fill=color_rgb, outline=(30, 90, 25))
        # Leaf tip
        draw.polygon([(150, 20), (130, 60), (170, 60)], fill=color_rgb)
        # Midrib vein
        draw.line([(150, 25), (150, 265)], fill=(80, 170, 60), width=3)
        # Side veins
        for y in range(70, 240, 25):
            draw.line([(150, y), (90, y - 20)], fill=(70, 160, 50), width=2)
            draw.line([(150, y), (210, y - 20)], fill=(70, 160, 50), width=2)
        return img

    # 1. Tomato Healthy
    img_th = base_leaf((55, 150, 40))
    img_th = img_th.filter(ImageFilter.SMOOTH)
    img_th.save(SAMPLE_DIR / "tomato_healthy.jpg", quality=95)

    # 2. Tomato Early Blight (Concentric rings + yellow halo)
    img_eb = base_leaf((70, 135, 45))
    draw_eb = ImageDraw.Draw(img_eb)
    # Concentric spots
    spots = [(120, 110, 30), (180, 160, 35), (130, 200, 25)]
    for sx, sy, r in spots:
        # Yellow halo
        draw_eb.ellipse([sx - r - 8, sy - r - 8, sx + r + 8, sy + r + 8], fill=(185, 175, 40))
        # Brown outer ring
        draw_eb.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(90, 55, 30))
        # Inner rings
        draw_eb.ellipse([sx - r + 6, sy - r + 6, sx + r - 6, sy + r - 6], fill=(120, 75, 40))
        draw_eb.ellipse([sx - r + 12, sy - r + 12, sx + r - 12, sy + r - 12], fill=(60, 35, 20))
    img_eb = img_eb.filter(ImageFilter.SMOOTH_MORE)
    img_eb.save(SAMPLE_DIR / "tomato_early_blight.jpg", quality=95)

    # 3. Tomato Late Blight (Water-soaked dark lesions + purplish necrotic margins)
    img_lb = base_leaf((65, 120, 50))
    draw_lb = ImageDraw.Draw(img_lb)
    # Large greasy lesions
    draw_lb.ellipse([80, 70, 170, 150], fill=(60, 50, 45))
    draw_lb.ellipse([140, 150, 230, 240], fill=(50, 45, 40))
    # Pale water-soaked halo
    draw_lb.arc([75, 65, 175, 155], 0, 360, fill=(160, 170, 130), width=4)
    img_lb = img_lb.filter(ImageFilter.SMOOTH)
    img_lb.save(SAMPLE_DIR / "tomato_late_blight.jpg", quality=95)

    # 4. Potato Late Blight
    img_plb = base_leaf((60, 115, 45))
    draw_plb = ImageDraw.Draw(img_plb)
    draw_plb.ellipse([100, 110, 200, 210], fill=(45, 40, 35))
    draw_plb.ellipse([90, 90, 140, 140], fill=(70, 60, 40))
    img_plb = img_plb.filter(ImageFilter.SMOOTH)
    img_plb.save(SAMPLE_DIR / "potato_late_blight.jpg", quality=95)

    # 5. Corn Common Rust (Orange/cinnamon brown powdery pustules)
    img_cr = base_leaf((80, 140, 50))
    draw_cr = ImageDraw.Draw(img_cr)
    for _ in range(65):
        rx = np.random.randint(90, 210)
        ry = np.random.randint(60, 240)
        rw = np.random.randint(4, 9)
        draw_cr.ellipse([rx, ry, rx + rw, ry + rw + 4], fill=(190, 85, 25), outline=(130, 50, 15))
    img_cr = img_cr.filter(ImageFilter.SMOOTH)
    img_cr.save(SAMPLE_DIR / "corn_common_rust.jpg", quality=95)

    # 6. Apple Cedar Rust (Bright orange-yellow circular lesions)
    img_ar = base_leaf((60, 145, 50))
    draw_ar = ImageDraw.Draw(img_ar)
    rust_centers = [(110, 100), (190, 130), (140, 180), (170, 210)]
    for cx, cy in rust_centers:
        draw_ar.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], fill=(230, 150, 20))
        draw_ar.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(210, 80, 15))
        draw_ar.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(120, 40, 10))
    img_ar = img_ar.filter(ImageFilter.SMOOTH)
    img_ar.save(SAMPLE_DIR / "apple_cedar_rust.jpg", quality=95)

    print(f"[SUCCESS] Sample images generated in {SAMPLE_DIR}")

if __name__ == "__main__":
    create_samples()
