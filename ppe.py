import cv2
import time
import os
import csv
from datetime import datetime
import pyttsx3
import threading  # To speak in the background without freezing the video
from ultralytics import YOLO

# =====================================================================
# PATH CONFIGURATION
# =====================================================================
MODEL_PATH = os.path.join("model", "best.pt")
LOG_DIR = "data"
LOG_FILE = os.path.join(LOG_DIR, "ppe_safety_log.csv")

os.makedirs(LOG_DIR, exist_ok=True)

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Event Status", "Detected Items"])

def log_event(status, items_str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([timestamp, status, items_str])
    print(f"[{timestamp}] LOGGED PPE EVENT: {status} | Gear: {items_str}")

# =====================================================================
# NON-BLOCKING BACKGROUND AUDIO ENGINE
# =====================================================================
def _speak_worker(text):
    """Worker function to process speech on a separate thread."""
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 170)
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        pass

def trigger_voice_alert(text):
    """Spawns a background thread so the camera stream never freezes."""
    threading.Thread(target=_speak_worker, args=(text,), daemon=True).start()

# =====================================================================
# MAIN SYSTEM INITIALIZATION
# =====================================================================
print(f"Loading Local PPE AI weights from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Unable to access webcam.")
        exit()

# Setup Larger Window Properties 
WINDOW_NAME = "UTP Lab Safety Integration Dashboard - PPE Engine"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1024, 768)  # Adjust these dimensions if you want it even bigger!

prev_frame_time = 0
current_status = "SAFE"
violation_start_time = None  # Tracks when a breach sequence begins
last_alert_time = 0
ALERT_COOLDOWN = 6  

print("\n=== UTP SIDP: LAB PPE COMPLIANCE MONITORING ACTIVE ===")
print("Live feedback active. Observing 5-second validation tracking down to UNSAFE.")
print("Press 'q' to terminate.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time) if (new_frame_time - prev_frame_time) > 0 else 0
    prev_frame_time = new_frame_time

    # 1. Run Local Object Detection
    results = model(frame, verbose=False, conf=0.40)
    detected_items = set()
    
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])
        detected_items.add(class_name)
        
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{class_name} ({confidence:.2f})", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    # 2. Extract Missing Gear Violations
    missing_gear = []
    if 'goggles' not in detected_items:
        missing_gear.append("Goggles")
    if 'mask' not in detected_items:
        missing_gear.append("Face Mask")
    if 'vest' not in detected_items:
        missing_gear.append("Lab Coat")

    # 3. 5-Second Conditional State Machine
    if len(missing_gear) == 0:
        # Reset everything if everyone matches full compliance
        if current_status != "SAFE":
            current_status = "SAFE"
            log_event(current_status, ", ".join(detected_items))
        violation_start_time = None
        status_color = (0, 255, 0)
        display_text = "PPE STATUS: COMPLIANT"
        
    else:
        # If any gear is missing, check how long it has been missing
        current_time = time.time()
        
        if violation_start_time is None:
            # Start timing the violation right now
            violation_start_time = current_time
            current_status = "WARNING"
            log_event(current_status, ", ".join(detected_items))
            
        elapsed_violation_time = current_time - violation_start_time
        countdown_left = max(0, 5.0 - elapsed_violation_time)

        if elapsed_violation_time >= 5.0:
            # Trigger UNSAFE if breach crosses the 5 second barrier
            if current_status != "UNSAFE":
                current_status = "UNSAFE"
                log_event(current_status, ", ".join(detected_items))
            status_color = (0, 0, 255)  # Bright Red
            display_text = f"CRITICAL: BREACH! MISSING {', '.join(missing_gear).upper()}"
        else:
            # Remain in WARNING state for the first 5 seconds
            current_status = "WARNING"
            status_color = (0, 255, 255)  # Amber Yellow
            display_text = f"WARNING: Equip {', '.join(missing_gear)} in {countdown_left:.1f}s!"

    # 4. Smart Vocal Audio Warning System (Now Completely Async)
    current_time = time.time()
    if current_time - last_alert_time > ALERT_COOLDOWN:
        if current_status == "WARNING":
            trigger_voice_alert("Warning. Protective equipment violation detected.")
            last_alert_time = current_time
        elif current_status == "UNSAFE":
            trigger_voice_alert("Critical safety breach. Step away immediately.")
            last_alert_time = current_time

    # =====================================================================
    # DASHBOARD HUD OVERLAY VISUALIZATION (Always visible and streaming)
    # =====================================================================
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 85), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, display_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {int(fps)}", (frame.shape[1] - 130, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(frame, f"System Active | Log: data/ppe_safety_log.csv", (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)

    # Render window frame constantly on every iteration loop
    cv2.imshow("UTP Lab Safety Integration Dashboard - PPE Engine", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()