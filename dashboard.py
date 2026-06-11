import cv2
import time
import os
import csv
import threading
import numpy as np
from datetime import datetime
import pyttsx3
from ultralytics import YOLO

# =====================================================================
# SYSTEM & PATH CONFIGURATIONS
# =====================================================================
LOG_DIR = "data"
os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILES = {
    "occupancy": os.path.join(LOG_DIR, "lab_safety_log.csv"),
    "phone": os.path.join(LOG_DIR, "phone_restriction_log.csv"),
    "ppe": os.path.join(LOG_DIR, "ppe_safety_log.csv")
}

# Initialize log files if missing
for engine, path in LOG_FILES.items():
    if not os.path.exists(path):
        with open(path, mode='w', newline='') as f:
            writer = csv.writer(f)
            if engine == "occupancy":
                writer.writerow(["Timestamp", "Event Type", "Safety Level", "Person Count"])
            else:
                writer.writerow(["Timestamp", "Event Status", "Details"])

# =====================================================================
# LOADING MODELS
# =====================================================================
print("Initializing UTP AI Models...")
model_base = YOLO(os.path.join("model", "yolo26n.pt"))  # Shared for Occupancy & Phone
model_ppe = YOLO(os.path.join("model", "ppe.pt"))       # Specialized PPE model

# =====================================================================
# NON-BLOCKING ASYNC VOICE ALERT ENGINE
# =====================================================================
def _speak_worker(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 170)
        engine.say(text)
        engine.runAndWait()
    except Exception:
        pass

def trigger_voice_alert(text):
    threading.Thread(target=_speak_worker, args=(text,), daemon=True).start()

# Generic logging helper
def log_event(engine, status, details_or_count):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILES[engine], mode='a', newline='') as f:
        writer = csv.writer(f)
        if engine == "occupancy":
            writer.writerow([timestamp, f"Occupancy Change to {details_or_count}", status, details_or_count])
        else:
            writer.writerow([timestamp, status, details_or_count])

# =====================================================================
# STATE VARIABLES
# =====================================================================
# Global Cooldown
last_alert_time = 0
ALERT_COOLDOWN = 6.0

# 1. Occupancy States
occ_last_status = "SAFE"
occ_stable_frames = 0
occ_required_frames = 15

# 2. Phone States
phone_status = "SAFE"
phone_violation_start = None

# 3. PPE States
ppe_status = "SAFE"
ppe_violation_start = None

# Camera Init
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Hardware Error: Camera inaccessible.")
        exit()

prev_frame_time = 0
print("\n=== UTP SIDP: MULTI-SUBSYSTEM INTEGRATED DASHBOARD ACTIVE ===")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Calculate Global Performance FPS
    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time) if (new_frame_time - prev_frame_time) > 0 else 0
    prev_frame_time = new_frame_time

    # Clone independent viewports from the source frame
    frame_occ = frame.copy()
    frame_phone = frame.copy()
    frame_ppe = frame.copy()
    
    current_time = time.time()
    voice_queue = []

    # -----------------------------------------------------------------
    # SUBSYSTEM 1: LAB OCCUPANCY ENGINE
    # -----------------------------------------------------------------
    results_base = model_base(frame, verbose=False, conf=0.45)
    
    person_count = 0
    phone_detected = False
    phone_boxes = []

    # Parse base model results (Extracts both people and phones in 1 inference sweep!)
    for box in results_base[0].boxes:
        class_id = int(box.cls[0])
        class_name = model_base.names[class_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if class_id == 0:  # Person
            person_count += 1
            cv2.rectangle(frame_occ, (x1, y1), (x2, y2), (255, 215, 0), 2)
        elif class_name == "cell phone" and conf >= 0.35:
            phone_detected = True
            phone_boxes.append((x1, y1, x2, y2, conf))

    # Occupancy Logic
    if person_count <= 1:
        occ_detected = "SAFE"
        occ_color, occ_text = (0, 255, 0), f"STATUS: SAFE ({person_count} Pers.)"
    elif person_count == 2:
        occ_detected = "WARNING"
        occ_color, occ_text = (0, 255, 255), f"STATUS: WARNING ({person_count} Pers.)"
    else:
        occ_detected = "UNSAFE"
        occ_color, occ_text = (0, 0, 255), "STATUS: UNSAFE - OVERCROWDED!"

    if occ_detected != occ_last_status:
        occ_stable_frames += 1
        if occ_stable_frames >= occ_required_frames:
            occ_last_status = occ_detected
            occ_stable_frames = 0
            log_event("occupancy", occ_last_status, person_count)
    else:
        occ_stable_frames = 0

    if occ_last_status == "WARNING":
        voice_queue.append("Warning. Lab capacity limit reaching threshold.")
    elif occ_last_status == "UNSAFE":
        voice_queue.append("Critical Alert! Maximum laboratory occupancy exceeded.")

    # -----------------------------------------------------------------
    # SUBSYSTEM 2: NO PHONE ZONE RESTRICTION
    # -----------------------------------------------------------------
    for (x1, y1, x2, y2, conf) in phone_boxes:
        cv2.rectangle(frame_phone, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame_phone, f"PHONE ({conf:.2f})", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    if not phone_detected:
        if phone_status != "SAFE":
            phone_status = "SAFE"
            log_event("phone", phone_status, "Zone secure.")
        phone_violation_start = None
        phone_color, phone_text = (0, 255, 0), "PHONE ZONE: SECURE"
    else:
        if phone_violation_start is None:
            phone_violation_start = current_time
            phone_status = "WARNING"
            log_event("phone", phone_status, "Phone detected.")
        
        elapsed = current_time - phone_violation_start
        if elapsed >= 5.0:
            if phone_status != "UNSAFE":
                phone_status = "UNSAFE"
                log_event("phone", phone_status, "Continuous breach.")
            phone_color, phone_text = (0, 0, 255), f"CRITICAL BREACH: PHONE ACTIVE {int(elapsed)}s!"
            voice_queue.append("Critical violation. Put your phone away immediately.")
        else:
            phone_status = "WARNING"
            phone_color, phone_text = (0, 255, 255), f"WARNING: Hide phone in {max(0.0, 5.0-elapsed):.1f}s"
            voice_queue.append("Warning. Mobile device detected in restricted zone.")

    # -----------------------------------------------------------------
    # SUBSYSTEM 3: PPE COMPLIANCE ENGINE
    # -----------------------------------------------------------------
    results_ppe = model_ppe(frame, verbose=False, conf=0.40)
    detected_gear = set()

    for box in results_ppe[0].boxes:
        class_id = int(box.cls[0])
        class_name = model_ppe.names[class_id]
        conf = float(box.conf[0])
        detected_gear.add(class_name)
        
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame_ppe, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame_ppe, f"{class_name}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    missing_gear = [g for g in ["goggles", "mask", "vest"] if g not in detected_gear]

    if len(missing_gear) == 0:
        if ppe_status != "SAFE":
            ppe_status = "SAFE"
            log_event("ppe", ppe_status, "Full compliance.")
        ppe_violation_start = None
        ppe_color, ppe_text = (0, 255, 0), "PPE: COMPLIANT"
    else:
        if ppe_violation_start is None:
            ppe_violation_start = current_time
            ppe_status = "WARNING"
            log_event("ppe", ppe_status, f"Missing: {missing_gear}")
        
        elapsed = current_time - ppe_violation_start
        if elapsed >= 5.0:
            if ppe_status != "UNSAFE":
                ppe_status = "UNSAFE"
                log_event("ppe", ppe_status, f"Breach missing: {missing_gear}")
            ppe_color, ppe_text = (0, 0, 255), f"PPE BREACH: MISSING {', '.join(missing_gear).upper()}"
            voice_queue.append("Critical safety breach. Step away immediately.")
        else:
            ppe_status = "WARNING"
            ppe_color, ppe_text = (0, 255, 255), f"PPE WARN: Equip gear in {max(0.0, 5.0-elapsed):.1f}s"
            voice_queue.append("Warning. Protective equipment violation detected.")

    # -----------------------------------------------------------------
    # GLOBAL ASYNC VOICE TRIGGER (Prioritized execution)
    # -----------------------------------------------------------------
    if voice_queue and (current_time - last_alert_time > ALERT_COOLDOWN):
        # Fire off the last/most critical urgent alert parsed in this loop
        trigger_voice_alert(voice_queue[-1])
        last_alert_time = current_time

    # =====================================================================
    # BUILD THE 4-QUADRANT INTEGRATED HUD MATRIX
    # =====================================================================
    # Resize viewports uniformly to form structured tiles (e.g., 480x360 each)
    h, w = 360, 480
    t_occ = cv2.resize(frame_occ, (w, h))
    t_phone = cv2.resize(frame_phone, (w, h))
    t_ppe = cv2.resize(frame_ppe, (w, h))
    
    # Quadrant 4: System Telemetry Analytics Dashboard Panel
    t_telemetry = np.zeros((h, w, 3), dtype=np.uint8) + 25  # Dark Graphite background
    
    # Render HUD Overlays on each panel canvas
    for canvas, label, color in [(t_occ, occ_text, occ_color), (t_phone, phone_text, phone_color), (t_ppe, ppe_text, ppe_color)]:
        cv2.rectangle(canvas, (0, 0), (w, 40), (15, 15, 15), -1)
        cv2.putText(canvas, label, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    # Populate Telemetry Panel
    cv2.putText(t_telemetry, "UTP SIDP ECOSYSTEM CONTROLLER", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.line(t_telemetry, (15, 45), (w-15, 45), (70, 70, 70), 1)
    cv2.putText(t_telemetry, f"GLOBAL RUNTIME FPS: {int(fps)}", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(t_telemetry, f"OCCUPANCY LOG: {os.path.basename(LOG_FILES['occupancy'])}", (15, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1)
    cv2.putText(t_telemetry, f"PHONE RESTR. LOG: {os.path.basename(LOG_FILES['phone'])}", (15, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1)
    cv2.putText(t_telemetry, f"PPE SAFETY LOG:   {os.path.basename(LOG_FILES['ppe'])}", (15, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1)
    
    # Status Ticker Lights
    cv2.putText(t_telemetry, f"SYS STATUS:", (15, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
    cv2.putText(t_telemetry, "ONLINE", (130, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.putText(t_telemetry, "Press 'q' to terminate application safely.", (15, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

    # Stitch the tiles together using NumPy horizontal/vertical stacking arrays
    top_row = np.hstack((t_occ, t_phone))
    bottom_row = np.hstack((t_ppe, t_telemetry))
    dashboard_grid = np.vstack((top_row, bottom_row))

    # Display Combined Dashboard
    cv2.imshow("UTP Laboratory Safety Monitoring System - Consolidated Control Panel", dashboard_grid)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()