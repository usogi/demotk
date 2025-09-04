"""
Demo: Smart Meme Cropping Pipeline for TikCrop

Automates screenshot/meme cropping with YOLOv8, SAM, and Real-ESRGAN.

Instructions:
1. Download YOLOv8 weights: https://github.com/ultralytics/ultralytics
2. Download SAM weights: https://github.com/facebookresearch/segment-anything
3. Download Real-ESRGAN weights: https://github.com/xinntao/Real-ESRGAN
4. Install requirements:
   pip install ultralytics opencv-python torch torchvision
   pip install git+https://github.com/facebookresearch/segment-anything.git
   pip install realesrgan

Run:
python demo_tikcrop_pipeline.py input.jpg output_folder/
"""

import cv2
import torch
import numpy as np
import sys
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
from realesrgan import RealESRGAN

# --------- CONFIG ---------
YOLO_WEIGHTS = 'yolov8m.pt'  # Use your meme YOLO weights if available
SAM_CHECKPOINT = 'sam_vit_b_01ec64.pth'
SAM_TYPE = 'vit_b'
REAL_ESRGAN_WEIGHTS = 'weights/RealESRGAN_x4.pth'  # Update to your weights path

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# --------------------------

def detect_memes(image, yolo_model):
    results = yolo_model(image)
    boxes = []
    for box in results[0].boxes:
        # Class 0 assumed meme; threshold at 0.85
        if int(box.cls[0]) == 0 and box.conf[0] >= 0.85:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            boxes.append((x1, y1, x2, y2))
    return boxes

def segment_meme(image, box, predictor):
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    predictor.set_image(crop)
    input_point = np.array([[ (x2 - x1)//2, (y2 - y1)//2 ]])
    input_label = np.array([1])
    masks, _, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=False
    )
    mask = masks[0].astype(np.uint8) * 255
    return mask, crop

def apply_mask_and_crop(crop, mask):
    masked = cv2.bitwise_and(crop, crop, mask=mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(contours[0])
        masked_cropped = masked[y:y+h, x:x+w]
        return masked_cropped
    return masked

def upscale_image(image, esrgan_model):
    upscaled = esrgan_model.predict(image)
    return upscaled

def process_screenshot(image_path, output_folder):
    print("Loading models...")
    yolo_model = YOLO(YOLO_WEIGHTS)
    sam = sam_model_registry[SAM_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(DEVICE)
    predictor = SamPredictor(sam)
    esrgan_model = RealESRGAN(DEVICE)
    esrgan_model.load_weights(REAL_ESRGAN_WEIGHTS)

    img = cv2.imread(image_path)
    boxes = detect_memes(img, yolo_model)
    print(f"Found {len(boxes)} meme(s) in image.")

    for i, box in enumerate(boxes):
        mask, crop = segment_meme(img, box, predictor)
        precise_crop = apply_mask_and_crop(crop, mask)
        enhanced_img = upscale_image(precise_crop, esrgan_model)
        output_path = f"{output_folder}/crop_{i}.png"
        cv2.imwrite(output_path, enhanced_img)
        print(f"Saved enhanced cropped meme to {output_path}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python demo_tikcrop_pipeline.py input.jpg output_folder/")
        sys.exit(1)
    image_path = sys.argv[1]
    output_folder = sys.argv[2]
    process_screenshot(image_path, output_folder)