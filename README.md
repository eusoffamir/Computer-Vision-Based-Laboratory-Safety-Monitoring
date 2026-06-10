# Computer-Vision-Based Laboratory Safety Monitoring System

An edge-AI automated safety monitoring ecosystem engineered using the YOLO architecture and OpenCV to enforce smart laboratory compliance rules in real-time. Designed specifically to run fully offline with zero external API dependencies to eliminate network latency and data exposure.

---

## 🚀 Core Subsystem Architecture

The framework consists of three independent AI tracking loops running alongside a multi-threaded native Windows text-to-speech engine to issue direct vocal corrective commands without micro-stuttering the video viewport:

### 1. Lab Occupancy Tracking Engine (`occupancy.py`)
* **Objective:** Monitors active personnel count within the laboratory floor space.
* **Weights Model:** `model/yolo26n.pt` / `model/yolov8s.pt`
* **Log Database:** `data/lab_safety_log.csv`

### 2. Lab PPE Compliance Engine (`ppe.py`)
* **Objective:** Verifies presence of safety gear (Masks, Goggles, Lab Coats/Vests).
* **Validation Filter:** Features a strict 5.0-second time-delay warning countdown state machine to mitigate flickering errors and false alarms.
* **Weights Model:** `model/ppe.pt`
* **Log Database:** `data/ppe_safety_log.csv`

### 3. No Phone Zone Restriction Engine (`phone.py`)
* **Objective:** Scans the designated laboratory station for prohibited electronic devices.
* **Validation Filter:** Triggers an active warning phase upon device detection, upgrading to a critical breach profile if the device remains unpocketed for more than 5.0 seconds.
* **Weights Model:** `model/yolo26n.pt`
* **Log Database:** `data/phone_restriction_log.csv`

---

## 📁 Repository Structure
```text
SIDP-Lab-Safety-System/
│
├── data/
│   ├── lab_safety_log.csv       
│   ├── phone_restriction_log.csv       
│   └── ppe_safety_log.csv       
│
├── model/
│   ├── ppe.pt
│   ├── yolo26n.pt
│   └── yolov8s.pt
│
├── occupancy.py
├── phone.py
├── ppe.py
├── README.md                    # Core project documentation
└── requirements.txt             # Mandatory pip dependencies
