import cv2
import os
from utils.detector import FaceDetector
from utils.blur import apply_blur

def main():

    print(" Starting Live Face Blur Tool...")
    print("Press 'q' to quit.\n")

    # Create outputs folder if not exists
    os.makedirs("outputs", exist_ok=True)

    # Initialize face detector
    detector = FaceDetector()

    # Start webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to grab frame.")
            break

        # Detect faces
        faces = detector.detect_faces(frame)

        # Apply blur
        frame = apply_blur(frame, faces)

        # Show frame
        cv2.imshow("Live Face Blur - Privacy Filter", frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()

    print("Application Closed Successfully.")

if __name__ == "__main__":
    main()