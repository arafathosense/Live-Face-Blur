import cv2
import os

class FaceDetector:
    def __init__(self, model_path="models/haarcascade_frontalface_default.xml"):
        if not os.path.exists(model_path):
            raise FileNotFoundError("Haarcascade model file not found.")

        self.face_cascade = cv2.CascadeClassifier(model_path)

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30)
        )

        return faces