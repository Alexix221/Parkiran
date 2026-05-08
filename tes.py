from ultralytics import YOLO
import cv2
import numpy as np
import time

# =============================
# TAMBAHAN UNTUK PDF
# =============================
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from datetime import datetime
import os

# =============================
# LOAD MODEL
# =============================
MODEL_PATH = "dataset/weights/best.pt"
model = YOLO(MODEL_PATH)
        
# =============================
# OPEN CAMERA
# =============================
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Kamera tidak bisa dibuka.")
    exit()

print("Tekan ESC untuk keluar")

# =============================
# PREPROCESS FUNCTION
# =============================
def enhance_frame(frame):
    frame = cv2.resize(frame, None, fx=1.2, fy=1.2)

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)

    lab = cv2.merge((l,a,b))
    frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    kernel = np.array([[0,-1,0],
                       [-1,5,-1],
                       [0,-1,0]])
    frame = cv2.filter2D(frame, -1, kernel)

    return frame

# =============================
# FUNGSI GENERATE PDF
# =============================
def generate_pdf(total, mobil, motor, fps_avg, image_path):

    folder = "laporan_pdf"
    os.makedirs(folder, exist_ok=True)

    filename = os.path.join(
        folder,
        f"laporan_deteksi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    )

    doc = SimpleDocTemplate(filename)
    elements = []
    styles = getSampleStyleSheet()

    elements.append(Paragraph("<b>LAPORAN HASIL DETEKSI KENDARAAN</b>", styles['Title']))
    elements.append(Spacer(1, 0.5 * inch))

    data = [
        ["Tanggal", datetime.now().strftime("%d-%m-%Y %H:%M:%S")],
        ["Total Kendaraan", str(total)],
        ["Jumlah Mobil", str(mobil)],
        ["Jumlah Motor", str(motor)],
        ["Rata-rata FPS", str(fps_avg)]
    ]

    table = Table(data, colWidths=[2.5*inch, 3*inch])
    table.setStyle(TableStyle([
        ('GRID',(0,0),(-1,-1),1,colors.black),
        ('BACKGROUND',(0,0),(-1,0),colors.lightgrey),
    ]))

    elements.append(table)
    elements.append(Spacer(1, 0.5 * inch))

    if os.path.exists(image_path):
        elements.append(Paragraph("<b>Screenshot Hasil Deteksi:</b>", styles['Heading2']))
        elements.append(Spacer(1, 0.3 * inch))
        elements.append(Image(image_path, width=5*inch, height=3*inch))

    doc.build(elements)

    print("PDF berhasil dibuat:", filename)

# =============================
# TOMBOL PDF
# =============================
button_x1, button_y1 = 750, 20
button_x2, button_y2 = 930, 60

fps_list = []
mobil_count = 0
motor_count = 0
frame = None

def mouse_callback(event, x, y, flags, param):
    global frame, mobil_count, motor_count, fps_list

    if event == cv2.EVENT_LBUTTONDOWN:
        if button_x1 <= x <= button_x2 and button_y1 <= y <= button_y2:

            os.makedirs("laporan_pdf", exist_ok=True)
            screenshot_path = "laporan_pdf/screenshot.jpg"
            cv2.imwrite(screenshot_path, frame)

            avg_fps = int(sum(fps_list)/len(fps_list)) if fps_list else 0
            total_kendaraan = mobil_count + motor_count

            generate_pdf(total_kendaraan, mobil_count, motor_count, avg_fps, screenshot_path)

cv2.namedWindow("Test Deteksi YOLO - Enhanced")
cv2.setMouseCallback("Test Deteksi YOLO - Enhanced", mouse_callback)

# =============================
# LOOP
# =============================
while True:
    start_time = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (960, 540))
    frame = enhance_frame(frame)

    results = model(frame, imgsz=960, conf=0.30)

    detections = 0
    mobil_count = 0
    motor_count = 0

    for r in results:
        names = r.names
        if r.boxes is None:
            continue

        for box, cls, conf in zip(
            r.boxes.xyxy.cpu().numpy(),
            r.boxes.cls.cpu().numpy(),
            r.boxes.conf.cpu().numpy()
        ):
            label = names[int(cls)]

            if label.lower() not in ["mobil", "motor"]:
                continue

            x1, y1, x2, y2 = map(int, box)
            confidence = round(conf * 100)

            detections += 1

            if label.lower() == "mobil":
                mobil_count += 1
                color = (255,0,0)
            else:
                motor_count += 1
                color = (0,255,0)

            cv2.rectangle(frame, (x1,y1),(x2,y2), color,2)
            cv2.putText(frame,
                        f"{label} {confidence}%",
                        (x1,y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2)

    fps = int(1/(time.time()-start_time))
    fps_list.append(fps)

    cv2.putText(frame, f"Total Kendaraan: {detections}", (20,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255),2)

    cv2.putText(frame, f"FPS: {fps}", (20,60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255),2)

    # =============================
    # DRAW BUTTON SIMPAN PDF
    # =============================
    cv2.rectangle(frame, (button_x1, button_y1),
                  (button_x2, button_y2),
                  (0, 140, 255), -1)

    cv2.putText(frame, "SIMPAN PDF",
                (button_x1 + 15, button_y1 + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255,255,255),
                2)

    cv2.imshow("Test Deteksi YOLO - Enhanced", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()