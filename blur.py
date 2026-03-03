import cv2
import numpy as np

def apply_blur(frame, faces):
    for (x, y, w, h) in faces:

        # Create mask
        mask = np.zeros_like(frame)

        # Define ellipse center and axes
        center = (x + w // 2, y + h // 2)
        axes = (w // 2, h // 2)

        # Draw filled ellipse (white on mask)
        cv2.ellipse(mask, center, axes, 0, 0, 360, (255, 255, 255), -1)

        # Blur entire frame
        blurred_frame = cv2.GaussianBlur(frame, (99, 99), 30)

        # Combine blurred face region using mask
        frame = np.where(mask == 255, blurred_frame, frame)

    return frame