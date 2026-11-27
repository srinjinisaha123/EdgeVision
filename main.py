import os
import cv2
import mediapipe as mp
import math
import threading
import time
import pyttsx3
import sqlite3
import numpy as np
from collections import deque
from datetime import datetime
from ultralytics import YOLO

# 1. Shared Global Variables & Config
INCIDENTS_DIR = "incidents"
latest_frames = {"dms": None, "adas": None}
safety_status = {
    "drowsy": False,
    "yawning": False,
    "distracted": False,
    "distraction_type": "FORWARD",
    "collision_warning": False,
    "collision_reason": ""
}
running = True

# --- MODULE 0: EDGE DATABASE & SNAPSHOT ENGINE (PHASE 4) ---
def init_db():
    """Creates the incidents folder and SQLite telematics black box."""
    os.makedirs(INCIDENTS_DIR, exist_ok=True)
    conn = sqlite3.connect("edgevision_telematics.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS safety_logs 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  timestamp TEXT, 
                  event_type TEXT, 
                  details TEXT,
                  snapshot_path TEXT)''')
    # Auto-migrate existing databases created before Phase 4
    try:
        c.execute("ALTER TABLE safety_logs ADD COLUMN snapshot_path TEXT DEFAULT ''")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()

def save_snapshot(feed_key, event_type):
    """Saves the latest annotated frame from DMS or ADAS as a .jpg evidence file."""
    frame = latest_frames.get(feed_key)
    if frame is None:
        return ""
    try:
        os.makedirs(INCIDENTS_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"{event_type.lower()}_{ts}.jpg"
        filepath = os.path.join(INCIDENTS_DIR, filename)
        cv2.imwrite(filepath, frame.copy())
        return filepath
    except Exception:
        return ""

def log_alert(event_type, details, snapshot_path=""):
    """Saves a safety violation timestamp and evidence path into SQLite."""
    try:
        conn = sqlite3.connect("edgevision_telematics.db")
        c = conn.cursor()
        c.execute(
            "INSERT INTO safety_logs (timestamp, event_type, details, snapshot_path) VALUES (?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), event_type, details, snapshot_path)
        )
        conn.commit()
        conn.close()
    except Exception:
        pass

# --- MODULE 1: DRIVER MONITORING THREAD (PHASE 2) ---
def dms_worker():
    global latest_frames, safety_status, running

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    def calc_ear(eye, landmarks):
        v1 = math.dist([landmarks[eye[1]].x, landmarks[eye[1]].y], [landmarks[eye[5]].x, landmarks[eye[5]].y])
        v2 = math.dist([landmarks[eye[2]].x, landmarks[eye[2]].y], [landmarks[eye[4]].x, landmarks[eye[4]].y])
        h = math.dist([landmarks[eye[0]].x, landmarks[eye[0]].y], [landmarks[eye[3]].x, landmarks[eye[3]].y])
        return (v1 + v2) / (2.0 * h + 1e-6)

    def calc_mar(landmarks, img_w, img_h):
        """Calculates Mouth Aspect Ratio (MAR) using inner lip landmarks."""
        top_lip = landmarks[13]
        bottom_lip = landmarks[14]
        left_corner = landmarks[78]
        right_corner = landmarks[308]

        vertical = math.hypot(
            (top_lip.x - bottom_lip.x) * img_w,
            (top_lip.y - bottom_lip.y) * img_h
        )
        horizontal = math.hypot(
            (left_corner.x - right_corner.x) * img_w,
            (left_corner.y - right_corner.y) * img_h
        )
        return vertical / (horizontal + 1e-6)

    def get_head_status(landmarks):
        """Detects whether the driver is looking forward, sideways, or down."""
        nose = landmarks[1]
        left_edge = landmarks[234]
        right_edge = landmarks[454]
        forehead = landmarks[10]
        chin = landmarks[152]

        face_width = abs(right_edge.x - left_edge.x) + 1e-6
        yaw_ratio = (nose.x - left_edge.x) / face_width

        face_height = abs(chin.y - forehead.y) + 1e-6
        pitch_ratio = (nose.y - forehead.y) / face_height

        if yaw_ratio < 0.28 or yaw_ratio > 0.72:
            return "LOOKING_AWAY"
        if pitch_ratio > 0.72:
            return "LOOKING_DOWN"
        return "FORWARD"

    cap = cv2.VideoCapture(0)
    closed_frames = 0
    yawn_frames = 0
    distracted_frames = 0

    MAR_THRESHOLD = 0.60
    YAWN_CONSEC_FRAMES = 15
    DISTRACTION_CONSEC_FRAMES = 25

    while running and cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            face = results.multi_face_landmarks[0]
            landmarks = face.landmark

            # 1. Drowsiness Check (EAR)
            ear = (calc_ear(LEFT_EYE, landmarks) + calc_ear(RIGHT_EYE, landmarks)) / 2.0
            if ear < 0.22:
                closed_frames += 1
            else:
                closed_frames = 0
            safety_status["drowsy"] = closed_frames >= 15

            # 2. Yawn Check (MAR)
            mar = calc_mar(landmarks, w, h)
            if mar > MAR_THRESHOLD:
                yawn_frames += 1
            else:
                yawn_frames = 0
            safety_status["yawning"] = yawn_frames >= YAWN_CONSEC_FRAMES

            # 3. Distraction Check (Head Pose)
            head_status = get_head_status(landmarks)
            safety_status["distraction_type"] = head_status
            if head_status != "FORWARD":
                distracted_frames += 1
            else:
                distracted_frames = 0
            safety_status["distracted"] = distracted_frames >= DISTRACTION_CONSEC_FRAMES

            # Live HUD Metrics
            cv2.putText(frame, f"EAR: {ear:.2f}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
            head_color = (0, 255, 0) if head_status == "FORWARD" else (0, 0, 255)
            cv2.putText(frame, f"Head: {head_status}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.75, head_color, 2)

            # Stacked Active Warnings
            alert_y = 140
            if safety_status["drowsy"]:
                cv2.putText(frame, "DROWSY!", (20, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                alert_y += 40
            if safety_status["yawning"]:
                cv2.putText(frame, "YAWN DETECTED!", (20, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 3)
                alert_y += 40
            if safety_status["distracted"]:
                cv2.putText(frame, f"DISTRACTED ({head_status})!", (20, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
        else:
            closed_frames = 0
            yawn_frames = 0
            distracted_frames = 0
            safety_status["drowsy"] = False
            safety_status["yawning"] = False
            safety_status["distracted"] = False

        latest_frames["dms"] = frame
        time.sleep(0.01)

    cap.release()

# --- MODULE 2: ROAD AWARENESS THREAD (PHASE 3) ---
def adas_worker():
    global latest_frames, safety_status, running

    model = YOLO('yolo11n.pt')
    cap = cv2.VideoCapture('test_video.mp4')

    # Trapezoidal Ego-Lane Danger Zone for 640x480 frame
    roi_polygon = np.array([
        [80, 480],   # Bottom-left
        [240, 260],  # Top-left
        [400, 260],  # Top-right
        [560, 480]   # Bottom-right
    ], np.int32)

    PROXIMITY_AREA_THRESHOLD = 18000
    MIN_TRACK_AREA = 7000
    CLOSURE_RATE_THRESHOLD = 0.25
    area_history = deque(maxlen=6)

    while running and cap.isOpened():
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            area_history.clear()
            continue

        frame = cv2.resize(frame, (640, 480))
        results = model(frame, classes=[0, 2, 3, 5, 7], conf=0.5, verbose=False)
        annotated_frame = results[0].plot()

        max_in_lane_area = 0

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = y2
            box_area = (x2 - x1) * (y2 - y1)

            in_lane = cv2.pointPolygonTest(roi_polygon, (cx, cy), False) >= 0

            if in_lane:
                cv2.circle(annotated_frame, (cx, cy), 6, (0, 0, 255), -1)
                if box_area > max_in_lane_area:
                    max_in_lane_area = box_area
            else:
                cv2.circle(annotated_frame, (cx, cy), 4, (180, 180, 180), -1)

        hazard = False
        reason = ""
        closure_rate = 0.0

        if max_in_lane_area > 0:
            area_history.append(max_in_lane_area)
            if len(area_history) >= 4 and area_history[0] >= MIN_TRACK_AREA:
                closure_rate = (max_in_lane_area - area_history[0]) / float(area_history[0])

            if max_in_lane_area > PROXIMITY_AREA_THRESHOLD:
                hazard = True
                reason = f"Vehicle too close in ego-lane (area: {max_in_lane_area})"
            elif max_in_lane_area >= MIN_TRACK_AREA and closure_rate >= CLOSURE_RATE_THRESHOLD:
                hazard = True
                reason = f"Rapid approach detected in ego-lane (+{int(closure_rate * 100)}% closure)"
        else:
            area_history.clear()

        zone_color = (0, 0, 255) if hazard else (0, 255, 0)
        overlay = annotated_frame.copy()
        cv2.fillPoly(overlay, [roi_polygon], zone_color)
        cv2.addWeighted(overlay, 0.2, annotated_frame, 0.8, 0, annotated_frame)
        cv2.polylines(annotated_frame, [roi_polygon], isClosed=True, color=zone_color, thickness=2)

        lane_label = "Ego-Lane: HAZARD" if hazard else "Ego-Lane: CLEAR"
        cv2.putText(annotated_frame, lane_label, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, zone_color, 2)
        cv2.putText(annotated_frame, f"Closure Rate: {closure_rate * 100:+.0f}%", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

        if hazard:
            alert_banner = "RAPID APPROACH!" if "Rapid" in reason else "COLLISION WARNING!"
            cv2.putText(annotated_frame, alert_banner, (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 255), 3)

        safety_status["collision_warning"] = hazard
        safety_status["collision_reason"] = reason
        latest_frames["adas"] = annotated_frame
        time.sleep(0.01)

    cap.release()

# --- MODULE 3: AUDIO, SNAPSHOT & TELEMATICS LOGGING THREAD ---
def speak_utterance(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 180)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception:
        pass

def audio_worker():
    global safety_status, running

    last_alert_time = {"drowsy": 0, "collision": 0, "distracted": 0, "yawning": 0}
    COOLDOWN_SECONDS = 3.5

    while running:
        current_time = time.time()

        if safety_status["drowsy"] and (current_time - last_alert_time["drowsy"] > COOLDOWN_SECONDS):
            last_alert_time["drowsy"] = current_time
            snap = save_snapshot("dms", "DRIVER_DROWSINESS")
            print("[ALERT] Driver Drowsy! Snapshot saved & logging to database...")
            log_alert("DRIVER_DROWSINESS", "Critical fatigue detected (EAR < 0.22)", snap)
            threading.Thread(target=speak_utterance, args=("Warning! Driver Drowsy!",), daemon=True).start()

        elif safety_status["collision_warning"] and (current_time - last_alert_time["collision"] > COOLDOWN_SECONDS):
            last_alert_time["collision"] = current_time
            reason = safety_status["collision_reason"] or "Vehicle in immediate forward trajectory"
            snap = save_snapshot("adas", "FORWARD_COLLISION_HAZARD")
            print(f"[ALERT] Forward Hazard ({reason})! Snapshot saved & logging...")
            log_alert("FORWARD_COLLISION_HAZARD", reason, snap)
            threading.Thread(target=speak_utterance, args=("Warning! Forward Hazard!",), daemon=True).start()

        elif safety_status["distracted"] and (current_time - last_alert_time["distracted"] > COOLDOWN_SECONDS):
            last_alert_time["distracted"] = current_time
            reason = safety_status["distraction_type"].lower().replace("_", " ")
            snap = save_snapshot("dms", "DRIVER_DISTRACTION")
            print(f"[ALERT] Driver Distracted ({reason})! Snapshot saved & logging...")
            log_alert("DRIVER_DISTRACTION", f"Driver {reason} from road", snap)
            threading.Thread(target=speak_utterance, args=("Alert! Keep your eyes on the road!",), daemon=True).start()

        elif safety_status["yawning"] and (current_time - last_alert_time["yawning"] > COOLDOWN_SECONDS):
            last_alert_time["yawning"] = current_time
            snap = save_snapshot("dms", "DRIVER_YAWN")
            print("[ALERT] Driver Yawning! Snapshot saved & logging...")
            log_alert("DRIVER_YAWN", "Repeated yawning detected (MAR > 0.60)", snap)
            threading.Thread(target=speak_utterance, args=("Warning! Fatigue signs detected. Consider a break.",), daemon=True).start()

        time.sleep(0.1)

# --- MAIN THREAD: DISPLAY & MASTER CONTROL ---
print("Initializing EdgeVision Master Engine & Telematics Database...")
init_db()

cv2.namedWindow("EdgeVision - Driver Monitoring (In-Cabin)", cv2.WINDOW_NORMAL)
cv2.moveWindow("EdgeVision - Driver Monitoring (In-Cabin)", 50, 100)

cv2.namedWindow("EdgeVision - Road Awareness (Out-Cabin)", cv2.WINDOW_NORMAL)
cv2.moveWindow("EdgeVision - Road Awareness (Out-Cabin)", 700, 100)

t1 = threading.Thread(target=dms_worker, daemon=True)
t2 = threading.Thread(target=adas_worker, daemon=True)
t3 = threading.Thread(target=audio_worker, daemon=True)

t1.start()
t2.start()
t3.start()

while True:
    if latest_frames["dms"] is not None:
        cv2.imshow("EdgeVision - Driver Monitoring (In-Cabin)", latest_frames["dms"])

    if latest_frames["adas"] is not None:
        cv2.imshow("EdgeVision - Road Awareness (Out-Cabin)", latest_frames["adas"])

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Shutting down EdgeVision...")
        running = False
        break

time.sleep(0.5)
cv2.destroyAllWindows()
print("System powered off safely.")