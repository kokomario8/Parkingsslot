import os
import glob
import cv2
from ultralytics import YOLO
import yaml  # untuk membaca file YAML

DATASET_DIR = "parkingyv8"
DATA_YAML_PATH = os.path.join(DATASET_DIR, "data.yaml")

# mencari model terbaru
def find_latest_model():
    folders = sorted(glob.glob("runs/train_slot/yolov8s_parking*", recursive=True), key=os.path.getmtime)
    if folders:
        latest = folders[-1]
        print(f"[INFO] Menggunakan model: {latest}")
        return os.path.join(latest, "weights", "best.pt")
    else:
        return None

MODEL_PATH = find_latest_model()

# training model
def train_model():
    print("[INFO] Mulai training model...")
    model = YOLO("yolov8s.pt")
    model.train(
        data=DATA_YAML_PATH,
        epochs=5,
        imgsz=640,
        batch=16,
        project="runs/train_slot",
        name="yolov8_parking"
    )

# prediksi dengan gambar
def predict_image(image_path):
    if not MODEL_PATH or not os.path.exists(MODEL_PATH):
        print("[ERROR] Model belum dilatih. Jalankan training dulu.")
        return
    model = YOLO(MODEL_PATH)
    results = model.predict(source=image_path, conf=0.5, save=True)
    print("✅ Deteksi selesai. Hasil disimpan di:", results[0].save_dir)

# integrasi ke webcam
def predict_webcam():
    if not MODEL_PATH or not os.path.exists(MODEL_PATH):
        print("[ERROR] Model belum dilatih. Jalankan training dulu.")
        return
    model = YOLO(MODEL_PATH)
    model.predict(source=1, show=True, conf=0.5)

# cek isi data.yaml
def check_data_yaml():
    if not os.path.exists(DATA_YAML_PATH):
        print(f"[ERROR] File data.yaml tidak ditemukan di: {DATA_YAML_PATH}")
        return
    print(f"[INFO] Membaca isi {DATA_YAML_PATH}")
    with open(DATA_YAML_PATH, "r") as f:
        data = yaml.safe_load(f)
        print("\n=== ISI data.yaml ===")
        for key, value in data.items():
            print(f"{key}: {value}")

if __name__ == "__main__":
    print("=== DETEKSI SLOT PARKIR - YOLOv8 ===")
    print("1. Train Model")
    print("2. Prediksi Gambar")
    print("3. Prediksi Webcam")
    print("4. Cek data.yaml")
    choice = input("Pilih menu (1/2/3/4): ")

    if choice == "1":
        train_model()
    elif choice == "2":
        image_path = input("Masukkan path gambar (misal: test.jpg): ")
        predict_image(image_path)
    elif choice == "3":
        predict_webcam()
    elif choice == "4":
        check_data_yaml()
    else:
        print("[INFO] Pilihan tidak valid.")
