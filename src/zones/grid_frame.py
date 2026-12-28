"""Save a full-resolution frame with a labelled pixel grid, used to read off
coordinates when drawing zone polygons by hand."""
import sys

import cv2

video, t, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
cap = cv2.VideoCapture(video)
cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
ok, f = cap.read()
assert ok, "could not read frame"
H, W = f.shape[:2]
for x in range(0, W, 40):
    cv2.line(f, (x, 0), (x, H), (0, 255, 255) if x % 200 == 0 else (90, 90, 90), 1)
    if x % 80 == 0:
        cv2.putText(f, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 255), 1)
for y in range(0, H, 40):
    cv2.line(f, (0, y), (W, y), (0, 255, 255) if y % 200 == 0 else (90, 90, 90), 1)
    if y % 80 == 0:
        cv2.putText(f, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 255), 1)
cv2.imwrite(out, f)
