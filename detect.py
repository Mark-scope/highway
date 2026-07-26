


from ultralytics import YOLO
import cv2
from collections import defaultdict

VEHICLES = {2, 3, 5, 7}   # car, motorcycle, bus, truck

model    = YOLO('yolov8n.pt')

# track_history stores the centroid trail for each vehicle ID
# e.g. track_history[4] = [(x1,y1), (x2,y2), (x3,y3), ...]
track_history = defaultdict(list)
current_speeds = {}   # stores latest speed per track_id

cap = cv2.VideoCapture('C:\\Users\\ivan asimenu\\Desktop\\mark\\new\\tirial.MOV')  # 0 = webcam, or 'videos/test.mp4'

while cap.isOpened():
    ret, frame = cap.read()
    frame = cv2.resize(frame, (1280, 720))
    if not ret:
        break

    # .track() instead of model() — this is the only core change
    results = model.track(frame, conf=0.4, tracker="bytetrack.yaml",
                          persist=True, verbose=False)

    if results[0].boxes.id is None:
        # no vehicles tracked this frame — show frame and continue
        cv2.imshow('Highway Detection', frame)
        if cv2.waitKey(1) == ord('q'):
            break
        continue

    for box in results[0].boxes:
        cls_id  = int(box.cls)
        if cls_id not in VEHICLES:
            continue

        track_id        = int(box.id)          # the persistent ID
        x1,y1,x2,y2    = [int(v) for v in box.xyxy[0]]
        cx, cy          = (x1+x2)//2, (y1+y2)//2   # centroid
        conf            = float(box.conf)
        label           = f"{model.names[cls_id]} #{track_id} {conf:.2f}"

        # store centroid in this vehicle's trail
        track_history[track_id].append((cx, cy))
        if len(track_history[track_id]) > 30:   # keep last 30 points only
            track_history[track_id].pop(0)

        # draw bounding box
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,200,100), 2)
        cv2.putText(frame, label, (x1, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,100), 1)

        # draw the trail — a line connecting the last 30 centroid positions
        trail = track_history[track_id]
        for i in range(1, len(trail)):
            cv2.line(frame, trail[i-1], trail[i], (0, 150, 255), 2)

        # draw centroid dot
        cv2.circle(frame, (cx,cy), 4, (0,150,255), -1)

    cv2.imshow('Highway Detection', frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()