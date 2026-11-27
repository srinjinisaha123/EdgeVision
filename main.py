import cv2
import mediapipe as mp
import math
import threading
import time
import pyttsx3
import sqlite3
from datetime import datetime
from ultralytics import YOLO

# 1. Shared Global Variables
latest_frames = {"dms": None, "adas": None}
safety_status = {
    "drowsy": False,
    "yawning": False,
    "distracted": False,
    "distraction_type": "FORWARD",
    "collision_warning": False
}
running = True

# --- MODULE 0: EDGE DATABASE ENGINE ---
def init_db():
    """Creates a local SQLite database file to act as the vehicle's black box."""
    conn = sqlite3.connect("edgevision_telematics.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS safety_logs 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  timestamp TEXT, 
                  event_type TEXT, 
                  details TEXT)''')
    conn.commit()
    conn.close()

def log_alert(event_type, details):
    """Saves a safety violation timestamp into the database cleanly."""
    try:
        conn = sqlite3.connect("edgevision_telematics.db")
        c = conn.cursor()
        c.execute(
            "INSERT INTO safety_logs (timestamp, event_type, details) VALUES (?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), event_type, details)
        )
        conn.commit()
        conn.close()
    except Exception:
        pass

# --- MODULE 1: DRIVER MONITORING THREAD ---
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

            # Stacked Active Warnings (prevents text overlap)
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
            # Reset alerts cleanly if no face is visible
            closed_frames = 0
            yawn_frames = 0
            distracted_frames = 0
            safety_status["drowsy"] = False
            safety_status["yawning"] = False
            safety_status["distracted"] = False

        latest_frames["dms"] = frame
        time.sleep(0.01)

    cap.release()

# --- MODULE 2: ROAD AWARENESS THREAD ---
def adas_worker():
    global latest_frames, safety_status, running

    model = YOLO('yolo11n.pt')
    cap = cv2.VideoCapture('test_video.mp4')

    while running and cap.isOpened():
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame = cv2.resize(frame, (640, 480))
        results = model(frame, classes=[0, 2, 3, 5, 7], conf=0.5, verbose=False)
        annotated_frame = results[0].plot()

        hazard = False
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            box_area = (x2 - x1) * (y2 - y1)
            if box_area > 15000:
                hazard = True
                cv2.putText(annotated_frame, "COLLISION WARNING!", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                break

        safety_status["collision_warning"] = hazard
        latest_frames["adas"] = annotated_frame
        time.sleep(0.01)

    cap.release()

# --- MODULE 3: AUDIO & TELEMATICS LOGGING THREAD ---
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
            print("[ALERT] Driver Drowsy! Logging to database...")
            log_alert("DRIVER_DROWSINESS", "Critical fatigue detected (EAR < 0.22)")
            threading.Thread(target=speak_utterance, args=("Warning! Driver Drowsy!",), daemon=True).start()

        elif safety_status["collision_warning"] and (current_time - last_alert_time["collision"] > COOLDOWN_SECONDS):
            last_alert_time["collision"] = current_time
            print("[ALERT] Forward Hazard! Logging to database...")
            log_alert("FORWARD_COLLISION_HAZARD", "Vehicle in immediate forward trajectory")
            threading.Thread(target=speak_utterance, args=("Warning! Forward Hazard!",), daemon=True).start()

        elif safety_status["distracted"] and (current_time - last_alert_time["distracted"] > COOLDOWN_SECONDS):
            last_alert_time["distracted"] = current_time
            reason = safety_status["distraction_type"].lower().replace("_", " ")
            print(f"[ALERT] Driver Distracted ({reason})! Logging to database...")
            log_alert("DRIVER_DISTRACTION", f"Driver {reason} from road")
            threading.Thread(target=speak_utterance, args=("Alert! Keep your eyes on the road!",), daemon=True).start()

        elif safety_status["yawning"] and (current_time - last_alert_time["yawning"] > COOLDOWN_SECONDS):
            last_alert_time["yawning"] = current_time
            print("[ALERT] Driver Yawning! Logging to database...")
            log_alert("DRIVER_YAWN", "Repeated yawning detected (MAR > 0.60)")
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