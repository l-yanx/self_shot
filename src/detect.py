import time
import math
import numpy as np
import cv2
from mss import mss
from ultralytics import YOLO
from pynput.mouse import Controller
import win32api
import ctypes

# ====================================
MODEL_PATH = r"E:\prjt\self_shoot\model\sixaim.pt"   
#MODEL_PATH = r"E:\prjt\self_shoot\model\best.pt"   
CONF_THRES = 0.4                             
IOU_THRES = 0.7                              
DEVICE = 0                                  
SHOW_WINDOW = False                           
PRINT_EVERY_N_FRAMES = 1 
RECORD_VIDEO = True
OUT_VIDEO = r"E:\prjt\self_shoot\out\debug.mp4"
RECORD_FPS = 4
USE_FULL_SCREEN =True

# ====================================

user32 = ctypes.windll.user32

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP   = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP   = 0x0010

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))
    ]

class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("mi", MOUSEINPUT)
    ]

def move_mouse_relative(dx, dy):
    extra = ctypes.c_ulong(0)
    mi = MOUSEINPUT(
        int(dx),
        int(dy),
        0,
        MOUSEEVENTF_MOVE,
        0,
        ctypes.pointer(extra)
    )
    inp = INPUT(INPUT_MOUSE, mi)
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

def _send_mouse(flags):
    extra = ctypes.c_ulong(0)
    mi = MOUSEINPUT(
        0, 0,               # dx, dy（点击不需要移动）
        0,                  # mouseData
        flags,              # 关键：事件类型
        0,
        ctypes.pointer(extra)
    )
    inp = INPUT(INPUT_MOUSE, mi)
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

def left_click(delay=0.1):
    _send_mouse(MOUSEEVENTF_LEFTDOWN)
    time.sleep(delay)
    _send_mouse(MOUSEEVENTF_LEFTUP)

# =====================================================================================

def quintic_s(t, T):
    tau = t / T
    return 10*tau**3 - 15*tau**4 + 6*tau**5

def quintic_posi(t,T,dx,dy,dx_p,dy_p):
    tau=quintic_s(t,T)
    new_x=dx*tau
    new_y=dy*tau
    dx_diff=new_x-dx_p
    dy_diff=new_y-dy_p
    return dx_diff,dy_diff,new_x,new_y

def quintic_posi_bezier(k,t,T,dx,dy,dx_p,dy_p):
    s=quintic_s(t,T)

    #控制点
    x1=dx/2-k*dy
    y1=dy/2+k*dx

    #二阶bezier
    new_x=2*(1-s)*x1+s**2*dx
    new_y=2*(1-s)*y1+s**2*dy

    dx_diff=new_x-dx_p
    dy_diff=new_y-dy_p
    return dx_diff,dy_diff,new_x,new_y


def main():
    model = YOLO(MODEL_PATH)

    sct = mss()
    monitor = sct.monitors[1]  # 1通常是主屏
    grab_region = monitor if USE_FULL_SCREEN else ROI

    W = grab_region["width"]
    H = grab_region["height"]
    cx0, cy0 = W / 2.0, H / 2.0

    print(f"[INFO] Grab region: {W}x{H}, center=({cx0:.1f},{cy0:.1f})")
    print(f"[INFO] Model: {MODEL_PATH}")
    print("[INFO] Press 'q' in the window to quit (if SHOW_WINDOW=True).")

    frame_id = 0
    t_last = time.time()

    writer = None
    if RECORD_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(OUT_VIDEO, fourcc, RECORD_FPS, (W, H))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter: {OUT_VIDEO}")

    while True:
        frame_id += 1

        # 1) 截屏（BGRA）
        img = np.array(sct.grab(grab_region), dtype=np.uint8)
        frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        # 2) 推理
        r = model.predict(
            source=frame,
            conf=CONF_THRES,
            iou=IOU_THRES,
            device=DEVICE,
            verbose=False
        )[0]

        dets = []
        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy()   # (N,4)
            confs = r.boxes.conf.cpu().numpy()   # (N,)
            clss  = r.boxes.cls.cpu().numpy()    # (N,)  (单类也会有)

            for (x1, y1, x2, y2), conf, cls_id in zip(boxes, confs, clss):
                cx = (float(x1) + float(x2)) / 2.0
                cy = (float(y1) + float(y2)) / 2.0
                dx = cx - cx0
                dy = cy - cy0
                dist = math.hypot(dx, dy)

                dets.append({
                    "cls": int(cls_id),
                    "conf": float(conf),
                    "bbox": (float(x1), float(y1), float(x2), float(y2)),
                    "center": (cx, cy),
                    "dx": dx,
                    "dy": dy,
                    "dist": dist
                })

            # 可选：按距离从近到远排序（方便你取最近的目标）
            dets.sort(key=lambda d: d["dist"])

        # 3) 打印（每 N 帧打印一次）
        if frame_id % PRINT_EVERY_N_FRAMES == 0:
            if len(dets) == 0:
                print(f"[{frame_id}] No detections")
            else:
                msg = [f"[{frame_id}] {len(dets)} balls:"]
                for i, d in enumerate(dets):
                    msg.append(
                        f"  #{i} conf={d['conf']:.3f} "
                        f"center=({d['center'][0]:.1f},{d['center'][1]:.1f}) "
                        f"dx={d['dx']:.1f}px dy={d['dy']:.1f}px dist={d['dist']:.1f}px"
                    )
                print("\n".join(msg))

        # 4) 可视化窗口
        if SHOW_WINDOW:
            vis = frame.copy()

            # 画屏幕中心
            cv2.drawMarker(vis, (int(cx0), int(cy0)), (0, 255, 255),
                           markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2)

            # 画每个检测框与中心、距离
            for i, d in enumerate(dets):
                x1, y1, x2, y2 = d["bbox"]
                cx, cy = d["center"]

                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.circle(vis, (int(cx), int(cy)), 4, (0, 0, 255), -1)

                text = f"#{i} {d['conf']:.2f} dist={d['dist']:.0f}px"
                cv2.putText(vis, text, (int(x1), max(0, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # FPS
            t_now = time.time()
            fps = 1.0 / max(1e-6, (t_now - t_last))
            t_last = t_now
            cv2.putText(vis, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

            if RECORD_VIDEO and writer is not None:
                writer.write(vis)

            #cv2.imshow("YOLO Ball Distance", vis)
            #if cv2.waitKey(1) & 0xFF == ord("q"):
                #break

        dx,dy,dist=0,0,0
        if dets:
            nearest = dets[0]
            dx = nearest["dx"]
            dy = nearest["dy"]
            dist=nearest["dist"]
            print(f"dx={dx:.1f}, dy={dy:.1f},dist={dist:.1f}")

        x_last,y_last=0,0
        x_move,y_move=0,0

        for i in range(1,11):
            x_move,y_move,x_last,y_last=quintic_posi(0.01*i,0.1,dx,dy,x_last,y_last)
            #x_move,y_move,x_last,y_last=quintic_posi_bezier(0.05,0.01*i,0.1,dx,dy,x_last,y_last)
            move_mouse_relative(4*x_move, 4*y_move)
            #time.sleep(0.001)
        left_click()

        if frame_id>500:
            break

    if SHOW_WINDOW:
        cv2.destroyAllWindows()
    if writer is not None:
        writer.release()


         

if __name__ == "__main__":
    main()
