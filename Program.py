import argparse
import os
import sys
import numpy as np
import cv2
from PIL import Image
import pytesseract
import re
import matplotlib.pyplot as plt
from typing import Optional


def configure_tesseract(tesseract_cmd: Optional[str] = None) -> None:
    """Configure pytesseract binary path if provided or via env var.

    Order of precedence:
    - Explicit --tesseract-cmd CLI option
    - TESSERACT_CMD environment variable
    - Default to system PATH (no override)
    """
    cmd = tesseract_cmd or os.environ.get("TESSERACT_CMD")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd


def visualize_image(image, title):
    """Show image with matplotlib handling both BGR and grayscale inputs."""
    if image is None:
        return
    if len(image.shape) == 2:  # grayscale
        plt.imshow(image, cmap="gray")
    else:  # BGR -> RGB
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()


def number_plate_detection_with_visualization(img, show_steps: bool = False):
    def clean2_plate(plate):
        gray_img = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray_img, 110, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if contours:
            contour_area = [cv2.contourArea(c) for c in contours]
            max_cntr_index = np.argmax(contour_area)
            max_cnt = contours[max_cntr_index]
            max_cnt_area = contour_area[max_cntr_index]
            x, y, w, h = cv2.boundingRect(max_cnt)

            if not ratioCheck(max_cnt_area, w, h):
                return plate, None

            final_img = thresh[y:y + h, x:x + w]
            return final_img, [x, y, w, h]
        else:
            return plate, None

    def ratioCheck(area, width, height):
        ratio = float(width) / float(height) if height != 0 else 0
        if ratio < 1:
            ratio = 1 / ratio if ratio != 0 else 0
        if (area < 1063.62 or area > 73862.5) or (ratio < 3 or ratio > 6):
            return False
        return True

    def isMaxWhite(plate):
        avg = np.mean(plate)
        return avg >= 115

    def ratio_and_rotation(rect):
        (x, y), (width, height), rect_angle = rect
        angle = -rect_angle if width > height else 90 + rect_angle
        if angle > 15:
            return False
        if height == 0 or width == 0:
            return False
        area = height * width
        return ratioCheck(area, width, height)

    img2 = cv2.GaussianBlur(img, (5, 5), 0)
    if show_steps:
        visualize_image(img2, "Blurred Image")

    img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    if show_steps:
        visualize_image(img2, "Grayscale Image")

    img2 = cv2.Sobel(img2, cv2.CV_8U, 1, 0, ksize=3)
    _, img2 = cv2.threshold(img2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if show_steps:
        visualize_image(img2, "Sobel + Threshold Image")

    element = cv2.getStructuringElement(shape=cv2.MORPH_RECT, ksize=(17, 3))
    morph_img_threshold = img2.copy()
    cv2.morphologyEx(src=img2, op=cv2.MORPH_CLOSE, kernel=element, dst=morph_img_threshold)
    if show_steps:
        visualize_image(morph_img_threshold, "Morphological Transformation Image")

    contours, _ = cv2.findContours(morph_img_threshold, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_NONE)
    if show_steps:
        tmp = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(tmp, contours, -1, (0, 255, 0), 1)
        visualize_image(tmp, "Contours Image")

    for cnt in contours:
        min_rect = cv2.minAreaRect(cnt)
        if ratio_and_rotation(min_rect):
            x, y, w, h = cv2.boundingRect(cnt)
            plate_img = img[y:y + h, x:x + w]
            if isMaxWhite(plate_img):
                clean_plate, rect = clean2_plate(plate_img)
                if rect is not None:
                    plate_im = Image.fromarray(clean_plate)
                    text = pytesseract.image_to_string(plate_im, lang='eng')
                    return text
    return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Automatic Number Plate Recognition (ANPR) for Indian vehicles")
    parser.add_argument("--image", "-i", required=True, help="Path to the input image")
    parser.add_argument("--visualize", "-v", action="store_true", help="Show intermediate processing steps")
    parser.add_argument("--tesseract-cmd", help="Full path to tesseract.exe if not in PATH (Windows)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_tesseract(args.tesseract_cmd)

    if not os.path.isfile(args.image):
        print(f"Error: image not found -> {args.image}")
        return 2

    img = cv2.imread(args.image)
    if img is None:
        print("Error: failed to load image. Unsupported format or corrupted file.")
        return 3

    try:
        text = number_plate_detection_with_visualization(img, show_steps=args.visualize)
    except pytesseract.TesseractNotFoundError:
        print("Error: Tesseract OCR not found. Install it and/or pass --tesseract-cmd.")
        print(r"Windows default: C:\\Program Files\\Tesseract-OCR\\tesseract.exe")
        return 4

    if text:
        cleaned = "".join(re.split("[^a-zA-Z0-9]*", text)).upper()
        if cleaned:
            print(f"Extracted Number Plate Text: {cleaned}")
            return 0
    print("No number plate detected.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
