import cv2
import time
import os
import csv
from datetime import datetime
import pyttsx3
from ultralytics import YOLO

# =====================================================================
# PATH CONFIGURATION (For flat root folder structure)
# =====================================================================
# Since occupancy.py is in the root folder, paths match directly:
MODEL_PATH = os.path.join("model", "yolo26n.pt")
LOG_DIR = "data"
LOG_FILE = os.path.join(LOG_DIR, "lab_safety_log.csv")

# Safety net: Ensure the 'data' folder actually exists before logging
os.makedirs(LOG_DIR, exist_ok=True)

# Initialize CSV log file if it doesn't exist yet
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Event Type", "Safety Level", "Person Count"])

def log_event(status, count):
    """Logs safety events securely inside data/ folder."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([timestamp, f"Occupancy Change to {count}", status, count])
    print(f"[{timestamp}] LOGGED: {status} ({count} people)")

# =====================================================================
# SUBSYSTEM 3: ALERTING MODULE (Text-To-Speech)
# =====================================================================
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 170) 

def trigger_voice_alert(text):
    """Triggers non-blocking audio voice feedback."""
    tts_engine.say(text)
    tts_engine.runAndWait()

# =====================================================================
# MAIN SYSTEM INITIALIZATION
# =====================================================================
print(f"Loading AI weights from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# Initialize Webcam
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Completely unable to access webcam hardware.")
        exit()

# Variables for performance and anti-flicker thresholding
prev_frame_time = 0
last_status = "SAFE"
status_stable_frames = 0
REQUIRED_STABLE_FRAMES = 15  
last_alert_time = 0
ALERT_COOLDOWN = 7  

print("\n=== UTP SIDP: LAB OCCUPANCY MONITORING ACTIVE ===")
print("Data writing target path:", LOG_FILE)
print("Press 'q' inside the camera view window to terminate.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab video frame.")
        break

    # 1. Performance Measurement (FPS Tracker)
    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time) if (new_frame_time - prev_frame_time) > 0 else 0
    prev_frame_time = new_frame_time

    # 2. Computer Vision Detection Subsystem
    results = model(frame, verbose=False, conf=0.45)
    
    current_frame_count = 0
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        if class_id == 0:  # COCO Class 0 = Person
            current_frame_count += 1
            
            # Draw safety bounding boxes on live feed
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 215, 0), 2)

    # 3. Decision Logic & Anti-Flicker Filtering 
    if current_frame_count <= 1:
        detected_status = "SAFE"
        status_color = (0, 255, 0)      # Green
        display_text = f"STATUS: SAFE ({current_frame_count} Pers.)"
    elif current_frame_count == 2:
        detected_status = "WARNING"
        status_color = (0, 255, 255)    # Yellow
        display_text = f"STATUS: WARNING ({current_frame_count} Pers.)"
    else:
        detected_status = "UNSAFE"
        status_color = (0, 0, 255)      # Red
        display_text = "STATUS: UNSAFE - OVERCROWDED!"

    # State machine stability check
    if detected_status != last_status:
        status_stable_frames += 1
        if status_stable_frames >= REQUIRED_STABLE_FRAMES:
            last_status = detected_status
            status_stable_frames = 0
            log_event(last_status, current_frame_count)
    else:
        status_stable_frames = 0

    # 4. Smart Triggering Engine for Real-Time Alerts
    current_time = time.time()
    if last_status == "WARNING" and (current_time - last_alert_time > ALERT_COOLDOWN):
        trigger_voice_alert("Warning. Lab capacity limit reaching threshold.")
        last_alert_time = current_time
    elif last_status == "UNSAFE" and (current_time - last_alert_time > ALERT_COOLDOWN):
        trigger_voice_alert("Critical Alert! Maximum laboratory occupancy exceeded. Please vacate immediately.")
        last_alert_time = current_time

    # =====================================================================
    # DASHBOARD HUD OVERLAY VISUALIZATION
    # =====================================================================
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 85), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Draw dashboard metrics onto the display frame
    cv2.putText(frame, display_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {int(fps)}", (frame.shape[1] - 130, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(frame, f"System Active | Log: data/lab_safety_log.csv", (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)

    cv2.imshow("UTP Lab Safety Integration Dashboard", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()