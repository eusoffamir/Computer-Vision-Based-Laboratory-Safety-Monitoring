# Autonomous Laboratory Occupancy Monitoring System

An end-to-end Computer Vision edge application designed as a proof-of-concept for the **System Integration Design Project (SIDP)** at Universiti Teknologi Petronas (UTP). 

This system uses a lightweight, highly optimized modern object detection model (`YOLO26-Nano`) running via a standard laptop webcam to automate real-time occupancy monitoring in laboratory spaces, ensuring compliance with maximum structural capacity limits.

## 🚀 System Architecture & Subsystems
Per SIDP specifications, this architecture integrates 4 vital engineering subsystems into a single execution plane:
1. **Camera Acquisition Subsystem:** Connects locally via Microsoft Media Foundation (`CAP_MSMF`) to isolate video capture pipelines smoothly on Windows machines.
2. **Computer Vision Inference Subsystem:** Leverages an edge-first NMS-free `YOLO26-Nano` network to filter bounding boxes around humans (COCO Class 0) at up to 30+ FPS directly on laptop CPUs.
3. **Safety Decision & Audio Alert Subsystem:** Classifies human counts dynamically into structural danger zones:
   - **SAFE (≤ 1 Person):** Normal operational state.
   - **WARNING (2 People):** Visual warning overlay + pre-emptive voice advisory.
   - **UNSAFE (≥ 3 People):** Flashing alert HUD dashboard + continuous loud text-to-speech sirens.
4. **Data Logging & Visual Dashboard Subsystem:** Houses an interactive high-contrast head-up display layout overlaying video matrix streams while exporting permanent records to a structured local `.csv` timeline log.

---

## 📁 Repository Structure
```text
SIDP-Lab-Safety-System/
│
├── data/
│   └── lab_safety_log.csv       # Local event stream timeline
│
├── src/
│   ├── occupancy_monitor.py     # Primary edge pipeline loop
│   └── __init__.py
│
├── .gitignore                   # Excludes huge weights (.pt) and virtual environments
├── README.md                    # Core project documentation
└── requirements.txt             # Mandatory pip dependencies
