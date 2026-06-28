import cv2
import argparse
import time
import math
import sys
from collections import defaultdict
from ultralytics import YOLO

KP_NOSE        = 0
KP_L_SHOULDER  = 5
KP_R_SHOULDER  = 6
KP_L_HIP       = 11
KP_R_HIP       = 12
KP_L_KNEE      = 13
KP_R_KNEE      = 14
KP_L_ANKLE     = 15
KP_R_ANKLE     = 16

CONF_THRESHOLD        = 0.40   
KP_CONF_THRESHOLD     = 0.30  
FALL_CONFIRM_FRAMES   = 8      
RECOVERY_FRAMES       = 30     

W_ASPECT       = 0.35   
W_HIP_HEIGHT   = 0.35   
W_VELOCITY     = 0.30   

def get_keypoint(keypoints, idx):
    if keypoints is None:
        return None
    kp = keypoints.data[0]          # shape: [17, 3]
    if idx >= len(kp):
        return None
    x, y, conf = float(kp[idx][0]), float(kp[idx][1]), float(kp[idx][2])
    if conf < KP_CONF_THRESHOLD:
        return None
    return (x, y, conf)


def midpoint(p1, p2):
    return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)


def compute_risk_score(keypoints, box, frame_h, prev_hip_y):
    x1, y1, x2, y2 = box
    bw = max(x2 - x1, 1)
    bh = max(y2 - y1, 1)

    ratio = bw / bh                        
    aspect_score = min(ratio / 1.5, 1.0)
    l_hip = get_keypoint(keypoints, KP_L_HIP)
    r_hip = get_keypoint(keypoints, KP_R_HIP)
    current_hip_y = None
    hip_score = 0.0

    if l_hip and r_hip:
        hip_y = midpoint(l_hip, r_hip)[1]
        current_hip_y = hip_y
        hip_score = min(hip_y / (frame_h * 0.7), 1.0)
    elif l_hip:
        current_hip_y = l_hip[1]
        hip_score = min(l_hip[1] / (frame_h * 0.7), 1.0)
    elif r_hip:
        current_hip_y = r_hip[1]
        hip_score = min(r_hip[1] / (frame_h * 0.7), 1.0)
    vel_score = 0.0
    if current_hip_y is not None and prev_hip_y is not None:
        delta = current_hip_y - prev_hip_y   
        vel_score = min(max(delta / 30.0, 0.0), 1.0)

    total = (W_ASPECT * aspect_score
             + W_HIP_HEIGHT * hip_score
             + W_VELOCITY * vel_score)

    return total, aspect_score, hip_score, vel_score, current_hip_y

def draw_risk_bar(frame, x, y, score, label="Risk"):
    bar_w, bar_h = 100, 12
    filled = int(bar_w * score)
    color = (0, 255, 0) if score < 0.4 else (0, 165, 255) if score < 0.7 else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y), (x + filled, y + bar_h), color, -1)
    cv2.putText(frame, f"{label}: {score:.2f}",
                (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)


def draw_overlay(frame, total_detections, fall_count):
    h, w = frame.shape[:2]
    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (260, 70), (20, 20, 20), -1)
    frame[:] = cv2.addWeighted(panel, 0.6, frame, 0.4, 0)
    cv2.putText(frame, "FALL DETECTION SYSTEM", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, f"Persons detected : {total_detections}", (8, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1)
    cv2.putText(frame, f"Fall alerts      : {fall_count}", (8, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 100, 255), 1)


def draw_fall_alert_banner(frame):
    h, w = frame.shape[:2]
    banner = frame.copy()
    cv2.rectangle(banner, (0, 0), (w, 40), (0, 0, 200), -1)
    frame[:] = cv2.addWeighted(banner, 0.75, frame, 0.25, 0)
    cv2.putText(frame, "⚠  FALL DETECTED — ALERT TRIGGERED  ⚠",
                (w // 2 - 240, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (255, 255, 255), 2)


def run(source):
    print("\n[INFO] Loading yolo11n-pose.pt  (downloads ~6 MB on first run)...")
    model = YOLO("yolo11n-pose.pt")
    if source == "0" or source == 0:
        source = 0
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        sys.exit(1)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in  = cap.get(cv2.CAP_PROP_FPS) or 25

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter("fall_detection_output.mp4", fourcc, fps_in,
                          (frame_w, frame_h))

    fall_frame_counter  = defaultdict(int)   
    ok_frame_counter    = defaultdict(int)   
    alerted_tracks      = set()              
    prev_hip_y          = defaultdict(lambda: None)

    total_falls  = 0
    frame_idx    = 0

    print(f"[INFO] Source  : {source}")
    print(f"[INFO] Resolution: {frame_w}×{frame_h}  FPS: {fps_in:.1f}")
    print("[INFO] Press  Q  to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Video ended.")
            break

        frame_idx += 1
        t0 = time.time()

        results = model.track(frame, persist=True, conf=CONF_THRESHOLD,
                              verbose=False)

        any_fall_this_frame = False
        n_persons = 0

        if results and results[0].boxes is not None:
            boxes    = results[0].boxes
            kps_list = results[0].keypoints  

            n_persons = len(boxes)

            for i, box in enumerate(boxes):
                tid = int(box.id[0]) if box.id is not None else -(i + 1)

                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                person_conf = float(box.conf[0])

                kps = kps_list[i] if (kps_list is not None and i < len(kps_list)) else None

                score, asp, hip, vel, cur_hip = compute_risk_score(
                    kps, (x1, y1, x2, y2), frame_h, prev_hip_y[tid]
                )
                prev_hip_y[tid] = cur_hip

                if score >= 0.60:
                    fall_frame_counter[tid] += 1
                    ok_frame_counter[tid]    = 0
                elif score < 0.40:
                    ok_frame_counter[tid]   += 1
                    fall_frame_counter[tid]  = 0
                    if ok_frame_counter[tid] >= RECOVERY_FRAMES:
                        alerted_tracks.discard(tid)

                is_fall = fall_frame_counter[tid] >= FALL_CONFIRM_FRAMES

                if is_fall and tid not in alerted_tracks:
                    alerted_tracks.add(tid)
                    total_falls += 1
                    print(f"[ALERT] Frame {frame_idx:>5} — FALL detected "
                          f"(Person #{tid}, score={score:.2f})")

                color = (0, 0, 255) if is_fall else (0, 220, 80)
                label_text = f"FALL #{tid}" if is_fall else f"OK  #{tid}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.rectangle(frame, (x1, y1 - 22), (x1 + 110, y1), color, -1)
                cv2.putText(frame, label_text, (x1 + 3, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

                draw_risk_bar(frame, x1, y2 + 6, score)

                cv2.putText(frame,
                            f"asp={asp:.2f} hip={hip:.2f} vel={vel:.2f}",
                            (x1, y2 + 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

                if is_fall:
                    any_fall_this_frame = True

        if any_fall_this_frame:
            draw_fall_alert_banner(frame)

        draw_overlay(frame, n_persons, total_falls)
        elapsed = time.time() - t0
        fps_live = 1.0 / elapsed if elapsed > 0 else 0
        cv2.putText(frame, f"FPS: {fps_live:.1f}",
                    (frame_w - 95, frame_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        out.write(frame)
        cv2.imshow("Fall Detection System — Press Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Quit by user.")
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Total fall alerts : {total_falls}")
    print("[DONE] Output saved      : fall_detection_output.mp4")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fall Detection — YOLO Pose")
    parser.add_argument("--source", default="test_fall.mp4",
                        help="Video file path or '0' for webcam")
    args = parser.parse_args()
    run(args.source)
