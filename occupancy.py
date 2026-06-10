import cv2
import time
import os
import csv
from datetime import datetime
import pyttsx3
from ultralytics import YOLO

# =====================================================================
# SUBSYSTEM 4: LOGGING SETUP
# =====================================================================
LOG_FILE = "lab_safety_log.csv"

# Initialize CSV log file if it doesn't exist
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Structured event records with timestamp, event type, and safety level
        writer.writerow(["Timestamp", "Event Type", "Safety Level", "Person Count"])

def log_event(status, count):
    """Logs safety events securely for traceability."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([timestamp, f"Occupancy Change to {count}", status, count])
    print(f"[{timestamp}] LOGGED: {status} ({count} people)")

# =====================================================================
# SUBSYSTEM 3: ALERTING MODULE (Text-To-Speech)
# =====================================================================
# Initialize Text-To-Speech Engine for Voice/Audio alerts
tts_engine = pyttsx3.init()
# Speed up the voice slightly for urgent alerts
tts_engine.setProperty('rate', 170) 

def trigger_voice_alert(text):
    """Triggers non-blocking audio voice feedback."""
    # Using say() and runAndWait() sequentially. 
    # For a simple prototype loop, this provides instant real-time audio.
    tts_engine.say(text)
    tts_engine.runAndWait()

# =====================================================================
# MAIN SYSTEM INITIALIZATION
# =====================================================================
# Subsystem 2: Load Model (Using yolo26n.pt for optimal laptop CPU performance)
model = YOLO("yolo26n.pt")

# Subsystem 1: Camera Acquisition (Using tested MSMF on Index 0)
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    print("Warning: CAP_MSMF failed. Falling back to default backend...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Completely unable to access webcam hardware.")
        exit()

# System variables for performance monitoring and anti-flicker thresholding
prev_frame_time = 0
last_status = "SAFE"
status_stable_frames = 0
REQUIRED_STABLE_FRAMES = 15  # Mitigates false alerts by forcing status to persist
last_alert_time = 0
ALERT_COOLDOWN = 7  # Seconds to wait before repeating a voice alarm

print("\n=== UTP SIDP: LAB OCCUPANCY MONITORING ACTIVE ===")
print("Logging events to:", os.path.abspath(LOG_FILE))
print("Press 'q' in the video window to safely terminate.\n")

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
            
            # Draw standard safety bounding boxes on live feed
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 215, 0), 2)

    # 3. Decision Logic & Anti-Flicker Filtering (False Alert Mitigation)
    # Classifies status strictly into safe / warning / unsafe based on rules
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

    # State machine check: Verify if status change is stable or just a temporary flicker
    if detected_status != last_status:
        status_stable_frames += 1
        if status_stable_frames >= REQUIRED_STABLE_FRAMES:
            last_status = detected_status
            status_stable_frames = 0
            # Execute physical Subsystem 4 logging event on confirmed state transition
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
    # SUBSYSTEM 4: HUD DASHBOARD VISUALIZATION
    # =====================================================================
    # Dark Semi-transparent overlay pane acting as the dashboard head-up display
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 85), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Draw Status indicator text
    cv2.putText(frame, display_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA)
    
    # Draw Telemetry data (FPS, Counts, and Output Log Reference)
    cv2.putText(frame, f"FPS: {int(fps)}", (frame.shape[1] - 130, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(frame, f"System Active | Log: {LOG_FILE}", (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)

    # Render complete frames onto display window
    cv2.imshow("UTP Lab Safety Integration Dashboard", frame)

    # Clean termination sequence via 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup system resources gracefully
cap.release()
cv2.destroyAllWindows()