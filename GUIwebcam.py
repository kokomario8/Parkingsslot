import os
import glob
import cv2
from datetime import datetime
from tkinter import *
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO

# Cari model terbaru
def find_latest_model():
    folders = sorted(
        glob.glob("runs/train_slot/yolov8n_parking", recursive=True),
        key=os.path.getmtime
    )
    if folders:
        latest = folders[-1]
        return os.path.join(latest, "weights", "best.pt")
    return None

MODEL_PATH = find_latest_model()

class ParkingGUI:
    def __init__(self, window):
        self.window = window
        self.window.title("Deteksi Slot Parkir - YOLOv8")
        self.window.geometry("665x800")
        self.window.configure(bg="#f9f9f9")

        style = ttk.Style()
        style.configure("TFrame", background="#f9f9f9")
        style.configure("TLabel", background="#f9f9f9", font=("Helvetica", 12))
        style.configure("Title.TLabel", font=("Helvetica", 20, "bold"), background="#333", foreground="white")
        style.configure("Slot.TLabel", font=("Helvetica", 14, "bold"))
        style.configure("TButton", padding=6, font=("Helvetica", 10))

        self.model_path = MODEL_PATH
        if not self.model_path or not os.path.exists(self.model_path):
            messagebox.showerror("Model Tidak Ditemukan", "Model belum dilatih.")
            return

        self.model = YOLO(self.model_path)

        self.video = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        if not self.video.isOpened():
            messagebox.showerror("Kamera Error", "Kamera tidak dapat dibuka. Pastikan webcam terhubung dan tidak sedang dipakai aplikasi lain.")
            self.running = False
            return

        self.running = True
        self.current_frame = None

        self.build_layout()
        self.update_clock()
        self.update_frame()
        self.window.protocol("WM_DELETE_WINDOW", self.close)

    def build_layout(self):
        # Header
        header = ttk.Frame(self.window)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")

        self.title_label = ttk.Label(header, text="🅿️ DETEKSI SLOT PARKIR", style="Title.TLabel")
        self.title_label.pack(side=LEFT, padx=10, pady=10)

        self.clock_label = ttk.Label(header, style="Title.TLabel")
        self.clock_label.pack(side=RIGHT, padx=20)

        # Kamera
        self.label = Label(self.window, bg="#ddd")
        self.label.grid(row=1, column=0, columnspan=2, pady=10)

        # Slot info
        slot_frame = ttk.Frame(self.window)
        slot_frame.grid(row=2, column=0, columnspan=2, pady=5)

        self.kosong_label = ttk.Label(slot_frame, text="Slot Kosong: 0", style="Slot.TLabel", foreground="green")
        self.kosong_label.pack(side=LEFT, padx=20)

        self.terisi_label = ttk.Label(slot_frame, text="Slot Terisi: 0", style="Slot.TLabel", foreground="red")
        self.terisi_label.pack(side=LEFT, padx=20)

        # Tombol baris 1
        button_frame1 = ttk.Frame(self.window)
        button_frame1.grid(row=3, column=0, pady=10)

        ttk.Button(button_frame1, text="Capture Gambar", command=self.capture_image).pack(side=LEFT, padx=10)
        ttk.Button(button_frame1, text="Stop", command=self.close).pack(side=LEFT, padx=10)
        ttk.Button(button_frame1, text="Buka Folder", command=self.open_folder).pack(side=LEFT, padx=10)

        # Tombol baris 2
        button_frame2 = ttk.Frame(self.window)
        button_frame2.grid(row=3, column=1, pady=10)

        ttk.Button(button_frame2, text="Reload Model", command=self.reload_model).pack(side=LEFT, padx=10)
        ttk.Button(button_frame2, text="Clear Log", command=self.clear_log).pack(side=LEFT, padx=10)

        # Log area
        log_frame = ttk.Frame(self.window)
        log_frame.grid(row=4, column=0, columnspan=2, sticky="nsew", padx=10, pady=10)
        Label(log_frame, text="📝 Log Deteksi Real-Time", font=("Arial", 12, "bold"), bg="#f9f9f9").pack()

        self.log_text = Text(log_frame, height=10, wrap=WORD, bg="#fff", state=DISABLED)
        self.log_text.pack(fill=BOTH, expand=True)

    def update_clock(self):
        now = datetime.now().strftime("%H:%M:%S")
        self.clock_label.config(text=now)
        self.window.after(1000, self.update_clock)

    def update_frame(self):
        if not self.running:
            return
        ret, frame = self.video.read()
        if not ret:
            return
        self.current_frame = frame.copy()

        results = self.model.predict(frame, conf=0.5, verbose=False)
        annotated_frame = results[0].plot()

        kosong, terisi = 0, 0
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            class_name = self.model.names[cls_id].lower()
            if class_name == "kosong":
                kosong += 1
            elif class_name == "terisi":
                terisi += 1

        self.kosong_label.config(text=f"Slot Kosong: {kosong}")
        self.terisi_label.config(text=f"Slot Terisi: {terisi}")

        now = datetime.now()
        tanggal = now.strftime("%Y-%m-%d")
        jam = now.strftime("%H:%M:%S")
        total = kosong + terisi

        log_path = "logs/history.csv"
        os.makedirs("logs", exist_ok=True)

        if not os.path.isfile(log_path) or os.path.getsize(log_path) == 0:
            with open(log_path, "w") as f:
                f.write("Tanggal,Jam,Slot Kosong,Slot Terisi,Total Slot\n")

        with open(log_path, "a") as f:
            f.write(f"{tanggal},{jam},{kosong},{terisi},{total}\n")

        self.append_log(f"{tanggal} {jam}", kosong, terisi)

        rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.label.imgtk = imgtk
        self.label.configure(image=imgtk)

        self.window.after(10, self.update_frame)

    def append_log(self, timestamp, kosong, terisi):
        entry = f"{timestamp} | Kosong: {kosong} | Terisi: {terisi}\n"
        self.log_text.configure(state=NORMAL)
        self.log_text.insert(END, entry)
        self.log_text.see(END)
        self.log_text.configure(state=DISABLED)

    def clear_log(self):
        self.log_text.configure(state=NORMAL)
        self.log_text.delete(1.0, END)
        self.log_text.configure(state=DISABLED)

    def capture_image(self):
        if self.current_frame is not None:
            os.makedirs("captures", exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            filename = os.path.join("captures", f"capture_{timestamp}.jpg")
            cv2.imwrite(filename, self.current_frame)
            messagebox.showinfo("Berhasil", f"Gambar disimpan:\n{filename}")

    def open_folder(self):
        folder = os.path.abspath("captures")
        os.makedirs(folder, exist_ok=True)
        try:
            os.startfile(folder)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def reload_model(self):
        new_model = find_latest_model()
        if new_model:
            self.model = YOLO(new_model)
            messagebox.showinfo("Model Diperbarui", "Model berhasil dimuat ulang.")
        else:
            messagebox.showwarning("Gagal", "Model tidak ditemukan.")

    def close(self):
        self.running = False
        self.video.release()
        self.window.destroy()

if __name__ == "__main__":
    root = Tk()
    app = ParkingGUI(root)
    root.mainloop()
