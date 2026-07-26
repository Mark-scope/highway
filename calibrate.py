# run this once to find your pixel measurements
# save it as calibrate.py in your project folder
import cv2

VIDEO = 'C:\\Users\\ivan asimenu\\Desktop\\mark\\new\\tirial.MOV'

points = []

def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Point {len(points)}: ({x}, {y})")
        if len(points) == 2:
            dx = points[1][0] - points[0][0]
            dy = points[1][1] - points[0][1]
            dist = (dx**2 + dy**2) ** 0.5
            print(f"\nPixel distance between your two points: {dist:.1f} px")
            print(f"Now measure the real-world distance of what you clicked")
            print(f"Then set REAL_WORLD_METRES in speed.py to that value")

cap = cv2.VideoCapture(VIDEO)
ret, frame = cap.read()
frame = cv2.resize(frame, (1280, 720))
cap.release()

cv2.namedWindow('Calibrate — click two points')
cv2.setMouseCallback('Calibrate — click two points', click)
cv2.imshow('Calibrate — click two points', frame)

print("Click two points on the road whose real distance you know")
print("  e.g. both edges of one lane = 3.3 metres")
print("  e.g. front to back of a parked car = 4.5 metres")
print("  e.g. start to end of a dashed line = 3 metres")
cv2.waitKey(0)
cv2.destroyAllWindows()