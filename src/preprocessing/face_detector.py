"""
SAIRA — Face Detection & Preprocessing Module
=============================================
Handles Face Detection, Region of Interest (ROI) extraction, 
and lighting normalization using OpenCV Haar Cascades.
"""

import cv2
import numpy as np

class FaceDetector:
    """
    Handles Face Detection, Region of Interest (ROI) extraction, 
    and lighting normalization.
    """

    def __init__(self, min_detection_confidence=0.5, padding_ratio=0.1, clahe_clip_limit=2.0):
        """
        Args:
            min_detection_confidence: Unused for Haar but kept for API compatibility.
            padding_ratio: How much extra context to include around the face bounding box.
            clahe_clip_limit: Contrast limit for CLAHE lighting enhancement.
        """
        self.padding_ratio = padding_ratio

        # Initialize OpenCV Haar Cascade
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # Initialize CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # We use this instead of standard histogram equalization to avoid over-amplifying noise
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))

    def detect_and_crop(self, image_path, apply_enhancement=True):
        """
        Detects the face, crops it with padding, and applies lighting enhancement.
        
        Returns:
            Processed BGR numpy array, or the original image if no face is detected.
        """
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            return None

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

        if len(faces) == 0:
            return image # Fallback to original image if no face detected

        # Get largest face
        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])

        # 2. Add Padding
        pad_x = int(w * self.padding_ratio)
        pad_y = int(h * self.padding_ratio)

        h_img, w_img, _ = image.shape
        x_min = max(0, x - pad_x)
        y_min = max(0, y - pad_y)
        x_max = min(w_img, x + w + pad_x)
        y_max = min(h_img, y + h + pad_y)

        # 3. Crop
        face_crop = image[y_min:y_max, x_min:x_max]

        # 4. Enhance Lighting (CLAHE in LAB color space)
        if apply_enhancement:
            # Convert to LAB color space
            lab = cv2.cvtColor(face_crop, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            # Apply CLAHE to L-channel
            l_eq = self.clahe.apply(l)

            # Merge back and convert to BGR
            lab_eq = cv2.merge((l_eq, a, b))
            face_crop = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

        return face_crop

# ─── Testing block ───
if __name__ == "__main__":
    detector = FaceDetector()
    print("Face detector initialized using OpenCV Haar Cascades successfully.")
