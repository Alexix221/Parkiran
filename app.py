import cv2
import numpy as np
import json
import time
from collections import deque
from threading import Thread
from ultralytics import YOLO
import tkinter as tk
from tkinter import messagebox
from tkinter import ttk

# =============================
# TAMBAHAN PDF
# =============================
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from datetime import datetime
import os

# =============================
# CONFIG MODEL & SLOT
# =============================
MODEL_PATH = "dataset/weights/best.pt"
SLOT_FILE = "slot_config.json"

slots = []
current_polygon = []
slot_memory = {}
history_length = 5

running = False
current_row_letter = "A"

# =============================
# FUNGSIONAL SLOT
# =============================
def save_slots():
    if slots:
        with open(SLOT_FILE, "w") as f:
            json.dump(slots, f)
        messagebox.showinfo("Info", "Slot parkir tersimpan.")
    else:
        messagebox.showwarning("Peringatan", "Tidak ada slot untuk disimpan.")

def load_slots():
    global slots, slot_memory
    try:
        with open(SLOT_FILE, "r") as f:
            slots = json.load(f)
        for i in range(len(slots)):
            slot_memory[i] = deque(maxlen=history_length)
        messagebox.showinfo("Info", "Slot parkir dimuat.")
    except:
        messagebox.showwarning("Peringatan", "Belum ada slot tersimpan.")

# =============================
# CALLBACK MOUSE
# =============================
def draw_polygon(event, x, y, flags, param):
    global current_polygon
    if event == cv2.EVENT_LBUTTONDOWN:
        current_polygon.append((x, y))

def undo_point():
    if current_polygon:
        current_polygon.pop()

def set_row_letter(letter):
    global current_row_letter
    current_row_letter = letter.upper()
    messagebox.showinfo("Info", f"Baris slot diubah ke {current_row_letter}")

def slot_label(index, per_row=5):
    row = ord(current_row_letter) - 65
    col = index % per_row
    return f"{chr(65+row)}{col+1}"

# =============================
# HELPER: Check overlap polygon-box
# =============================
def box_polygon_overlap(box, polygon):
    x1,y1,x2,y2 = box
    box_poly = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], np.int32)
    poly_mask = np.zeros((720,1280), np.uint8)
    cv2.fillPoly(poly_mask, [np.array(polygon, np.int32)], 1)
    box_mask = np.zeros((720,1280), np.uint8)
    cv2.fillPoly(box_mask, [box_poly], 1)
    intersection = np.logical_and(poly_mask, box_mask).sum()
    box_area = box_mask.sum()
    return intersection / box_area

# =============================
# PREPROCESS KAMERA (SAMA PERSIS TEST)
# =============================
def enhance_frame(frame):

    frame = cv2.resize(frame, (960, 540))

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
def generate_pdf(total_vehicle, occupied, empty, empty_slots, fps, image_path):
    try:
        folder = "laporan_pdf"
        os.makedirs(folder, exist_ok=True)

        filename = os.path.join(
            folder,
            f"laporan_parkir_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        )

        if os.path.exists(filename):
            os.remove(filename)

        doc = SimpleDocTemplate(filename)
        elements = []
        styles = getSampleStyleSheet()

        elements.append(Paragraph("<b>LAPORAN SISTEM PARKIR REAL-TIME</b>", styles['Title']))
        elements.append(Spacer(1, 0.5 * inch))

        data = [
            ["Tanggal", datetime.now().strftime("%d-%m-%Y %H:%M:%S")],
            ["Total Kendaraan Terdeteksi", str(total_vehicle)],
            ["Slot Terisi", str(occupied)],
            ["Slot Kosong", str(empty)],
            ["Daftar Slot Kosong", ", ".join(empty_slots) if empty_slots else "-"],
            ["FPS", str(fps)]
        ]

        table = Table(data, colWidths=[3*inch, 3*inch])
        table.setStyle(TableStyle([
            ('GRID',(0,0),(-1,-1),1,colors.black),
            ('BACKGROUND',(0,0),(-1,0),colors.lightgrey),
        ]))

        elements.append(table)
        elements.append(Spacer(1, 0.5 * inch))

        if os.path.exists(image_path):
            elements.append(Paragraph("<b>Screenshot Sistem:</b>", styles['Heading2']))
            elements.append(Spacer(1, 0.3 * inch))
            elements.append(Image(image_path, width=5*inch, height=3*inch))
        doc.build(elements)

        print("PDF berhasil dibuat:", filename)
        messagebox.showinfo("SUKSES", f"PDF berhasil disimpan di:\n{filename}")

    except Exception as e:
        print("ERROR PDF:", e)
        messagebox.showerror("ERROR PDF", str(e))

# =============================
# THREAD DETEKSI VIDEO
# =============================
def video_loop():
    global running, current_polygon, slot_memory
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    cv2.namedWindow("Sistem Parkir Real-Time")
    cv2.setMouseCallback("Sistem Parkir Real-Time", draw_polygon)

    while running:
        start_time = time.time()

        ret, frame = cap.read()
        if not ret:
            continue

        frame = enhance_frame(frame)

        results = model(frame, imgsz=960, conf=0.30)

        detections = []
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

                x1,y1,x2,y2 = map(int, box)
                confidence = round(conf * 100)

                detections.append((x1,y1,x2,y2,label))

                color = (0,255,0) if label.lower()=="motor" else (255,0,0)

                cv2.rectangle(frame, (x1,y1),(x2,y2), color,2)
                cv2.putText(frame,
                            f"{label} {confidence}%",
                            (x1,y1-8),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2)

        total_vehicle = len(detections)

        occupied = 0
        empty_slots = []

        for i, slot in enumerate(slots):
            polygon = np.array(slot, np.int32)
            detected_in_slot = 0

            for x1,y1,x2,y2,label in detections:
                if box_polygon_overlap([x1,y1,x2,y2], polygon) > 0.2:
                    detected_in_slot = 1
                    break

            if i not in slot_memory:
                slot_memory[i] = deque(maxlen=history_length)

            slot_memory[i].append(detected_in_slot)

            if sum(slot_memory[i]) >= 3:
                color = (0,0,255)
                occupied += 1
            else:
                color = (0,255,0)
                empty_slots.append(slot_label(i))

            cv2.polylines(frame, [polygon], True, color, 3)
            cv2.putText(frame, slot_label(i), tuple(polygon[0]),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,0),2)

        empty = len(slots) - occupied

        for point in current_polygon:
            cv2.circle(frame, point,5,(255,0,0),-1)

        if len(current_polygon)>1:
            cv2.polylines(frame, [np.array(current_polygon)], False, (255,0,0),2)

        fps = int(1/(time.time()-start_time))

        cv2.putText(frame,f"Total Kendaraan (di slot): {total_vehicle}",
                    (20,30), cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)

        cv2.putText(frame,f"Slot Terisi: {occupied}",
                    (20,70), cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)

        cv2.putText(frame,f"Slot Kosong: {empty}",
                    (20,110), cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

        cv2.putText(frame,f"FPS: {fps}",
                    (20,150), cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,0),2)

        if empty_slots:
            cv2.putText(frame,f"Kosong: {', '.join(empty_slots)}",
                        (20,190), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

        cv2.imshow("Sistem Parkir Real-Time", frame)

        key = cv2.waitKey(1)
        if key == 27:
            running=False
            break
        elif key==ord('s') and len(current_polygon)>=3:
            slots.append(current_polygon.copy())
            slot_memory[len(slots)-1] = deque(maxlen=history_length)
            current_polygon.clear()
            save_slots()
        elif key==ord('c'):
            slots.clear()
            slot_memory.clear()
            current_polygon.clear()
            messagebox.showinfo("Info","Semua slot dihapus.")
        elif key==ord('u'):
            undo_point()

        elif key==ord('p'):
            try:
                folder = "laporan_pdf"
                os.makedirs(folder, exist_ok=True)

                screenshot_path = os.path.join(
                    folder,
                    f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                )

                saved = cv2.imwrite(screenshot_path, frame)

                if not saved:
                    messagebox.showerror("Error", "Screenshot gagal disimpan!")
                    continue

                generate_pdf(
                    total_vehicle,
                    occupied,
                    empty,
                    empty_slots,
                    fps,
                    screenshot_path
                )

            except Exception as e:
                messagebox.showerror("ERROR", str(e))


    cap.release()
    cv2.destroyAllWindows()

# =============================
# GUI Tkinter (TIDAK DIUBAH)
# =============================
def start_system():
    global running
    if not running:
        running=True
        t=Thread(target=video_loop, daemon=True)
        t.start()

def stop_system():
    global running
    running=False

root = tk.Tk()
root.title("Sistem Parkir Real-Time")
root.geometry("450x400")
root.resizable(False, False)

style=ttk.Style(root)
style.configure("TButton", font=("Helvetica",12), padding=6)

btn_load = ttk.Button(root, text="Muat Slot Parkir", command=load_slots)
btn_load.pack(pady=5, fill='x', padx=10)

btn_start = ttk.Button(root, text="Mulai Sistem Parkir", command=start_system)
btn_start.pack(pady=5, fill='x', padx=10)

btn_stop = ttk.Button(root, text="Hentikan Sistem", command=stop_system)
btn_stop.pack(pady=5, fill='x', padx=10)

btn_save = ttk.Button(root, text="Simpan Slot Parkir Saat Ini", command=save_slots)
btn_save.pack(pady=5, fill='x', padx=10)

btn_undo = ttk.Button(root, text="Hapus Titik Terakhir", command=undo_point)
btn_undo.pack(pady=5, fill='x', padx=10)

frame_row=tk.Frame(root)
frame_row.pack(pady=5)
tk.Label(frame_row, text="Pilih Baris: ").pack(side='left')
for letter in ["A","B","C","D"]:
    ttk.Button(frame_row, text=letter, width=4,
               command=lambda l=letter: set_row_letter(l)).pack(side='left', padx=2)

btn_exit = ttk.Button(root, text="Keluar", command=root.destroy)
btn_exit.pack(pady=5, fill='x', padx=10)

root.mainloop()