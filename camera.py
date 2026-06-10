import cv2

for index in range(6):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if cap.isOpened():
        print(True, f"-> Working Camera Index Found: {index}")
        cap.release()
    else:
        print(False, f"-> Index {index} is unavailable.")