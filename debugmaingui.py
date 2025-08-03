import os
import glob
import threading
import yaml
import subprocess
from tkinter import *
from tkinter import filedialog, messagebox, scrolledtext, ttk
from ultralytics import YOLO

# Konfigurasi File
DATASET_DIR = "parkingyv8"
DATA_YAML_PATH = os.path.join(DATASET_DIR, "data.yaml")

# Cari model terbaru
def find_latest_model():
    folders = sorted(glob.glob("runs/train_slot/yolov8*_parking*", recursive=True), key=os.path.getmtime)
    if folders:
        latest = folders[-1]
        return os.path.join(latest, "weights", "best.pt")
    return None

# Training Model dengan parameter
def start_training(model_name, num_epochs, popup):
    btn_train.config(state=DISABLED)
    threading.Thread(target=train_model, args=(model_name, num_epochs, popup), daemon=True).start()

def train_model(model_name, num_epochs, popup):
    try:
        model = YOLO(f"{model_name}.pt")
        model.train(
            data=DATA_YAML_PATH,
            epochs=int(num_epochs),
            imgsz=640,
            batch=16,
            project="runs/train_slot",
            name=f"{model_name}_parking"
        )
        messagebox.showinfo("Selesai", f"Training model {model_name} selesai!")
    except Exception as e:
        messagebox.showerror("Error", str(e))
    finally:
        btn_train.config(state=NORMAL)
        popup.destroy()

# Popup untuk memilih jenis model & epoch
def show_train_options():
    popup = Toplevel(root)
    popup.title("Konfigurasi Training")
    popup.geometry("350x260")
    popup.configure(bg="white")

    Label(popup, text="Pilih Model YOLOv8:", font=("Helvetica", 11), bg="white").pack(pady=(10, 2))
    model_var = StringVar(value="yolov8s")
    model_dropdown = ttk.Combobox(popup, textvariable=model_var, state="readonly", width=20)
    model_dropdown['values'] = ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"]
    model_dropdown.pack(pady=5)

    Label(popup, text="Jumlah Epoch:", font=("Helvetica", 11), bg="white").pack(pady=(15, 2))
    epoch_var = StringVar(value="5")
    Entry(popup, textvariable=epoch_var, width=10).pack(pady=5)

    def validate_and_train():
        if not epoch_var.get().isdigit():
            messagebox.showerror("Error", "Jumlah epoch harus berupa angka.")
            return
        start_training(model_var.get(), int(epoch_var.get()), popup)

    Button(popup, text="Mulai Training", command=validate_and_train, width=30, bg="#FFA500", fg="black").pack(pady=10)

# Prediksi Gambar
def predict_image():
    model_files = glob.glob("runs/train_slot/**/*.pt", recursive=True)
    if not model_files:
        messagebox.showerror("Error", "Tidak ada model ditemukan.")
        return

    popup = Toplevel(root)
    popup.title("Pilih Model untuk Prediksi Gambar")
    popup.geometry("500x250")
    popup.configure(bg="white")

    Label(popup, text="Pilih Model YOLOv8 (.pt):", font=("Helvetica", 12, "bold"), bg="white").pack(pady=10)
    model_var = StringVar()
    model_combobox = ttk.Combobox(popup, textvariable=model_var, width=65, state="readonly")
    model_combobox['values'] = model_files
    model_combobox.current(0)
    model_combobox.pack(pady=5)

    def start_prediction():
        selected_model = model_var.get()
        if not selected_model or not os.path.exists(selected_model):
            messagebox.showerror("Error", "Model tidak valid atau tidak ditemukan.")
            return

        img_path = filedialog.askopenfilename(title="Pilih Gambar", filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if not img_path:
            return

        try:
            model = YOLO(selected_model)
            results = model.predict(source=img_path, conf=0.5, save=True)
            messagebox.showinfo("Selesai", f"Hasil disimpan di: {results[0].save_dir}")
        except Exception as e:
            messagebox.showerror("Error", str(e))
        finally:
            popup.destroy()

    Button(popup, text="Pilih Gambar & Prediksi", command=start_prediction, width=35, bg="#4CAF50", fg="white").pack(pady=15)

# Prediksi Webcam
def predict_webcam():
    model_files = glob.glob("runs/train_slot/**/*.pt", recursive=True)
    if not model_files:
        messagebox.showerror("Error", "Tidak ada model ditemukan.")
        return

    popup = Toplevel(root)
    popup.title("Pilih Model untuk Webcam")
    popup.geometry("500x200")
    popup.configure(bg="white")

    Label(popup, text="Pilih Model YOLOv8 (.pt):", font=("Helvetica", 12, "bold"), bg="white").pack(pady=10)
    model_var = StringVar()
    model_combobox = ttk.Combobox(popup, textvariable=model_var, width=65, state="readonly")
    model_combobox['values'] = model_files
    model_combobox.current(0)
    model_combobox.pack(pady=5)

    def start_webcam_prediction():
        selected_model = model_var.get()
        if not selected_model or not os.path.exists(selected_model):
            messagebox.showerror("Error", "Model tidak valid atau tidak ditemukan.")
            return

        try:
            model = YOLO(selected_model)
            model.predict(source=1, show=True, conf=0.5)
        except Exception as e:
            messagebox.showerror("Error", str(e))
        finally:
            popup.destroy()

    Button(popup, text="Mulai Prediksi Webcam", command=start_webcam_prediction, width=35, bg="#2196F3", fg="white").pack(pady=15)

# Tampilkan isi data.yaml
def check_data_yaml():
    if not os.path.exists(DATA_YAML_PATH):
        messagebox.showerror("Error", f"Tidak ditemukan: {DATA_YAML_PATH}")
        return

    with open(DATA_YAML_PATH, "r") as f:
        data = yaml.safe_load(f)

    popup = Toplevel(root)
    popup.title("Isi data.yaml")
    popup.geometry("500x400")
    popup.configure(bg="white")

    Label(popup, text=f"File: {DATA_YAML_PATH}", font=("Helvetica", 12, "bold"), bg="white").pack(pady=5)
    scroll = scrolledtext.ScrolledText(popup, wrap=WORD, width=60, height=20)
    scroll.pack(padx=10, pady=10, fill=BOTH, expand=True)

    for key, val in data.items():
        scroll.insert(END, f"{key}: {val}\n")
    scroll.config(state=DISABLED)

def buka_dashboard_training():
    try:
        subprocess.Popen(["python", "guitraining.py"])
    except Exception as e:
        messagebox.showerror("Gagal Membuka", f"Gagal membuka dashboard: {e}")

# GUI Utama
root = Tk()
root.title("YOLOv8 Deteksi Slot Parkir")
root.geometry("400x370")
root.configure(bg="#f9f9f9")

Label(root, text="DETEKSI SLOT PARKIR", font=("Helvetica", 16, "bold"), bg="#f9f9f9").pack(pady=10)

btn_train = Button(root, text="Train Model", width=30, command=show_train_options, bg="#FFA500", fg="black")
btn_train.pack(pady=5)

Button(root, text="Prediksi Gambar", width=30, command=predict_image, bg="#4CAF50", fg="white").pack(pady=5)
Button(root, text="Prediksi Webcam", width=30, command=predict_webcam, bg="#2196F3", fg="white").pack(pady=5)
Button(root, text="Cek Isi data.yaml", width=30, command=check_data_yaml, bg="#9C27B0", fg="white").pack(pady=5)
Button(root, text="Lihat Dashboard Training", width=30, command=buka_dashboard_training, bg="#607D8B", fg="white").pack(pady=5)

root.mainloop()