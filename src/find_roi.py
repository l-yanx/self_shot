import cv2
import numpy as np
from mss import mss

sct = mss()
monitor = sct.monitors[1]  # 主屏

while True:
    img = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # 在画面上显示鼠标位置
    x, y = cv2.getWindowImageRect("find_roi")[:2] if False else (0, 0)

    cv2.imshow("find_roi", frame)

    # 用鼠标点一下，终端打印坐标
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Mouse click at: x={x}, y={y}")

    cv2.setMouseCallback("find_roi", on_mouse)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
