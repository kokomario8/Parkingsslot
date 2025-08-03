import cv2
import csv
import os
from ultralytics import YOLO
from datetime import datetime

# Load model
model = YOLO("runs/train_slot/yolov8s_parking/weights/best.pt")

# Buka webcam
cap = cv2.VideoCapture(0)  # ganti ke file video jika perlu

# Inisialisasi CSV
csv_file = 'results.csv'
header = ['Tanggal', 'Jam', 'Jumlah Slot Kosong', 'Jumlah Slot Terisi', 'Total Slot']

file_exists = os.path.isfile(csv_file)
if not file_exists:
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)

print("[INFO] Tekan 'q' untuk keluar...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membuka kamera.")
        break

    # Deteksi menggunakan YOLO
    results = model.predict(source=frame, save=False, conf=0.3)[0]
    detected_classes = results.boxes.cls.cpu().numpy()

    # Hitung jumlah
    slot_kosong = sum(detected_classes == 0)
    slot_terisi = sum(detected_classes == 1)
    total_slot = slot_kosong + slot_terisi

    # Waktu deteksi
    now = datetime.now()
    tanggal = now.strftime("%Y-%m-%d")
    jam = now.strftime("%H:%M:%S")

    # Tampilkan hasil deteksi di frame
    annotated_frame = results.plot()
    cv2.putText(annotated_frame, f"Slot Kosong: {slot_kosong} | Slot Terisi: {slot_terisi}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Deteksi Slot Parkir", annotated_frame)

    # Simpan ke CSV (1x per detik atau sesekali saja, bisa ditambah kondisi)
    with open(csv_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([tanggal, jam, slot_kosong, slot_terisi, total_slot])

    # Tombol keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Bersihkan
cap.release()
cv2.destroyAllWindows()
