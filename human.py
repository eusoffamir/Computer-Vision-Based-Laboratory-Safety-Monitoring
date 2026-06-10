import cv2
import time
from ultralytics import YOLO

# 1. Load the YOLO model (Using yolo26n.pt for optimal laptop CPU performance)
model = YOLO("yolo26n.pt")

# 2. Initialize the webcam using the working Index 0 and modern Windows backend
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    print("Error: Could not open webcam with MSMF. Trying default fallback...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Completely unable to open webcam.")
        exit()

# Variables to calculate FPS
prev_frame_time = 0
new_frame_time = 0

print("Occupancy Monitoring Active. Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # 3. Calculate FPS
    new_frame_time = time.time()
    # formula: fps = 1 / (current_frame_time - previous_frame_time)
    fps = 1 / (new_frame_time - prev_frame_time)
    prev_frame_time = new_frame_time
    fps_text = f"FPS: {int(fps)}"

    # 4. Run YOLO inference
    results = model(frame, verbose=False, conf=0.5)
    
    # 5. Count the number of people detected
    person_count = 0
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        if class_id == 0:  # Class 0 is 'person'
            person_count += 1
            
            # Draw bounding box around detected people
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

    # 6. Classify occupancy state and define alert styling
    if person_count <= 1:
        status_text = f"SAFE ({person_count} Person)"
        status_color = (0, 255, 0)     # Green
    elif person_count == 2:
        status_text = f"WARNING ({person_count} People)"
        status_color = (0, 255, 255)   # Yellow
    else:
        status_text = f"UNSAFE - ALARM! ({person_count} People)"
        status_color = (0, 0, 255)     # Red

    # 7. Display the Occupancy Status (Top Left)
    cv2.putText(
        frame, 
        status_text, 
        (30, 50), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        1.0, 
        status_color, 
        3, 
        cv2.LINE_AA
    )

    # 8. Display the FPS Counter (Top Right - adjusted for standard 640x480 or 1280x720 window widths)
    # Splitting position so text doesn't overlap
    cv2.putText(
        frame, 
        fps_text, 
        (int(frame.shape[1] - 150), 50), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.8, 
        (255, 255, 255),               # White text for FPS
        2, 
        cv2.LINE_AA
    )

    # 9. Show the frame
    cv2.imshow("Lab Occupancy Monitor", frame)

    # Break loop if 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()