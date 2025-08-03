import tkinter as tk
from tkinter import ttk, filedialog
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk
import os
import re

class DashboardApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Model Training Dashboard")
        self.geometry("1400x900")

        self.df_data = {}
        self.selected_run = tk.StringVar(self)
        self.plot_config = {
            'box_loss': {'title': 'Train vs Validation Box Loss', 'ylabel': 'Loss'},
            'cls_loss': {'title': 'Train vs Validation Class Loss', 'ylabel': 'Loss'},
            'dfl_loss': {'title': 'Train vs Validation DFL Loss', 'ylabel': 'Loss'},
            'map_metrics': {'title': 'Metrik Akurasi (mAP)', 'ylabel': 'mAP'}
        }

        # Removed image_display_path as it will now be derived from selected_run
        self.current_image_widgets = []

        self.create_widgets()

    def create_widgets(self):
        control_frame = ttk.Frame(self)
        control_frame.pack(pady=5, padx=10, fill="x")

        ttk.Label(control_frame, text="Pilih Folder Utama (runs/train_slot/):").pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Muat Data Training", command=self.load_training_data).pack(side=tk.LEFT, padx=5)

        ttk.Label(control_frame, text="Pilih Training Run:").pack(side=tk.LEFT, padx=10)
        self.run_selector = ttk.Combobox(control_frame, textvariable=self.selected_run, state="readonly")
        self.run_selector.pack(side=tk.LEFT, padx=5)
        self.run_selector.bind("<<ComboboxSelected>>", self.on_run_selected) # This will now also trigger image load

        # Removed the "Muat Gambar Deteksi" button here as it's now tied to run selection


        notebook = ttk.Notebook(self)
        notebook.pack(pady=10, padx=10, fill="both", expand=True)

        self.data_tab = ttk.Frame(notebook)
        self.dashboard_tab = ttk.Frame(notebook)
        self.comparison_tab = ttk.Frame(notebook)
        self.image_viewer_tab = ttk.Frame(notebook)

        notebook.add(self.data_tab, text='Tabel Data Lengkap')
        notebook.add(self.dashboard_tab, text='📊 Dasbor Visualisasi')
        notebook.add(self.comparison_tab, text='📈 Perbandingan Runs')
        notebook.add(self.image_viewer_tab, text='🖼️ Hasil Deteksi Gambar')

        self.create_data_tab(self.data_tab, None)
        self.create_dashboard_tab(self.dashboard_tab, None)
        self.create_comparison_tab(self.comparison_tab)
        self.create_image_viewer_tab(self.image_viewer_tab)

    def load_training_data(self):
        initial_dir = 'D:/parkingyolov8web/runs/train_slot/'
        folder_path = filedialog.askdirectory(initialdir=initial_dir, title="Pilih Folder Utama (misal runs/train_slot/)")
        
        if not folder_path:
            return

        # Store the base directory for later use when loading images
        self.base_training_data_dir = folder_path 

        self.df_data = {}
        self.run_selector['values'] = []
        
        for subfolder_name in os.listdir(folder_path):
            full_subfolder_path = os.path.join(folder_path, subfolder_name)
            results_csv_path = os.path.join(full_subfolder_path, 'results.csv')
            
            if os.path.isdir(full_subfolder_path) and os.path.exists(results_csv_path):
                try:
                    df = pd.read_csv(results_csv_path)
                    self.df_data[subfolder_name] = df
                    print(f"Data dari {subfolder_name} berhasil dimuat.")
                except Exception as e:
                    print(f"Gagal memuat data dari {results_csv_path}: {e}")

        if not self.df_data:
            tk.messagebox.showwarning("Tidak Ada Data", "Tidak ada file results.csv yang ditemukan di folder yang dipilih.")
            return

        run_names = sorted(list(self.df_data.keys()))
        self.run_selector['values'] = run_names
        if run_names:
            self.selected_run.set(run_names[0])
            self.on_run_selected(None) # Call to update dashboard and images for the first run

        self.update_comparison_tab()

    def on_run_selected(self, event):
        selected_key = self.selected_run.get()
        if selected_key in self.df_data:
            current_df = self.df_data[selected_key]
            for widget in self.data_tab.winfo_children():
                widget.destroy()
            for widget in self.dashboard_tab.winfo_children():
                widget.destroy()
            
            self.create_data_tab(self.data_tab, current_df)
            self.create_dashboard_tab(self.dashboard_tab, current_df)
            
            # --- Perubahan di sini: Panggil update_image_viewer dengan jalur yang sesuai ---
            # Construct the path to the images within the selected run's folder
            if hasattr(self, 'base_training_data_dir') and self.base_training_data_dir:
                image_folder_for_run = os.path.join(self.base_training_data_dir, selected_key)
                self.update_image_viewer(image_folder_for_run)
            else:
                self.update_image_viewer(None) # Clear images if base dir not set
            # --- Akhir perubahan ---

        else:
            tk.messagebox.showwarning("Pilihan Invalid", "Silakan pilih training run yang valid dari dropdown.")

    def create_data_tab(self, parent_frame, df_to_display):
        for widget in parent_frame.winfo_children():
            widget.destroy()
            
        if df_to_display is None:
            ttk.Label(parent_frame, text="Pilih 'Muat Data Training' dan Training Run untuk melihat tabel.").pack(pady=20)
            return

        tree_frame = ttk.Frame(parent_frame)
        tree_frame.pack(pady=10, padx=10, fill='both', expand=True)
        
        yscroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL)
        xscroll = ttk.Scrollbar(tree_frame, orient=tk.HORIZONTAL)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        xscroll.pack(side=tk.BOTTOM, fill=tk.X)

        tree = ttk.Treeview(tree_frame, yscrollcommand=yscroll.set, xscrollcommand=xscroll.set, selectmode="extended")
        tree.pack(fill='both', expand=True)
        
        yscroll.config(command=tree.yview)
        xscroll.config(command=tree.xview)

        tree["columns"] = list(df_to_display.columns)
        tree["show"] = "headings"

        for column in tree["columns"]:
            tree.heading(column, text=column)
            tree.column(column, width=120, anchor='center')

        for index, row in df_to_display.iterrows():
            tree.insert("", "end", values=list(row))

    def create_dashboard_tab(self, parent_frame, df_to_display):
        for widget in parent_frame.winfo_children():
            widget.destroy()

        if df_to_display is None:
            ttk.Label(parent_frame, text="Pilih 'Muat Data Training' dan Training Run untuk melihat dasbor.").pack(pady=20)
            return

        parent_frame.columnconfigure(0, weight=1)
        parent_frame.columnconfigure(1, weight=1)
        parent_frame.rowconfigure(0, weight=1)
        parent_frame.rowconfigure(1, weight=1)

        metrics = [
            ('box_loss', 'train/box_loss', 'val/box_loss'),
            ('cls_loss', 'train/cls_loss', 'val/cls_loss'),
            ('dfl_loss', 'train/dfl_loss', 'val/dfl_loss'),
            ('map_metrics', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)')
        ]

        plot_idx = 0
        for metric_key, train_col, val_col in metrics:
            row_idx = plot_idx // 2
            col_idx = plot_idx % 2

            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(df_to_display['epoch'], df_to_display[train_col], label=f'Train {metric_key.replace("_loss", " Loss").upper()}', marker='o')
            if val_col in df_to_display.columns:
                ax.plot(df_to_display['epoch'], df_to_display[val_col], label=f'Val {metric_key.replace("_loss", " Loss").upper()}', marker='o')
            
            config = self.plot_config.get(metric_key, {})
            ax.set_title(config.get('title', metric_key))
            ax.set_xlabel('Epoch'); ax.set_ylabel(config.get('ylabel', 'Value')); ax.legend(); ax.grid(True)
            
            canvas = FigureCanvasTkAgg(fig, master=parent_frame)
            canvas.draw()
            canvas.get_tk_widget().grid(row=row_idx, column=col_idx, padx=5, pady=5, sticky="nsew")
            plot_idx += 1

    def create_comparison_tab(self, parent_frame):
        for widget in parent_frame.winfo_children():
            widget.destroy()

        parent_frame.columnconfigure(0, weight=1)
        parent_frame.columnconfigure(1, weight=1)
        parent_frame.rowconfigure(0, weight=1)
        parent_frame.rowconfigure(1, weight=1)
        
        ttk.Label(parent_frame, text="Tekan 'Muat Data Training' untuk menampilkan perbandingan di sini.").grid(row=0, column=0, columnspan=2, pady=50)

    def update_comparison_tab(self):
        for widget in self.comparison_tab.winfo_children():
            widget.destroy()

        if not self.df_data:
            ttk.Label(self.comparison_tab, text="Tidak ada data untuk dibandingkan. Muat data training terlebih dahulu.").grid(row=0, column=0, columnspan=2, pady=50)
            return

        self.comparison_tab.columnconfigure(0, weight=1)
        self.comparison_tab.columnconfigure(1, weight=1)
        self.comparison_tab.rowconfigure(0, weight=1)
        self.comparison_tab.rowconfigure(1, weight=1)

        metrics_to_compare = [
            ('train_box_loss', 'train/box_loss'),
            ('train_cls_loss', 'train/cls_loss'),
            ('train_dfl_loss', 'train/dfl_loss'),
            ('val_box_loss', 'val/box_loss'),
            ('val_cls_loss', 'val/cls_loss'),
            ('val_dfl_loss', 'val/dfl_loss'),
            ('precision', 'metrics/precision(B)'),
            ('recall', 'metrics/recall(B)'),
            ('map50', 'metrics/mAP50(B)'),
            ('map5095', 'metrics/mAP50-95(B)')
        ]
        self.plot_config = {
            'train_box_loss': {'title': 'Train Box Loss', 'ylabel': 'Loss'},
            'train_cls_loss': {'title': 'Train Class Loss', 'ylabel': 'Loss'},
            'train_dfl_loss': {'title': 'Train DFL Loss', 'ylabel': 'Loss'},
            'val_box_loss': {'title': 'Validation Box Loss', 'ylabel': 'Loss'},
            'val_cls_loss': {'title': 'Validation Class Loss', 'ylabel': 'Loss'},
            'val_dfl_loss': {'title': 'Validation DFL Loss', 'ylabel': 'Loss'},
            'precision': {'title': 'Precision (B)', 'ylabel': 'Precision'},
            'recall': {'title': 'Recall (B)', 'ylabel': 'Recall'},
            'map50': {'title': 'mAP@50 (B)', 'ylabel': 'mAP@50'},
            'map5095': {'title': 'mAP@50-95 (B)', 'ylabel': 'mAP@50-95'}
        }

        plot_idx = 0
        for metric_key, column_name in metrics_to_compare:
            row_idx = plot_idx // 2
            col_idx = plot_idx % 2

            fig, ax = plt.subplots(figsize=(5, 4))
            
            for run_name, df_run in self.df_data.items():
                if column_name in df_run.columns:
                    ax.plot(df_run['epoch'], df_run[column_name], label=f'{run_name}', marker='o', markersize=4)
                else:
                    print(f"Kolom {column_name} tidak ditemukan di {run_name}")

            config = self.plot_config.get(metric_key, {})
            ax.set_title(f'Perbandingan {config.get("title", metric_key)}' if metric_key.endswith('_loss') else f'Perbandingan {config.get("title", metric_key)}')
            ax.set_xlabel('Epoch'); ax.set_ylabel(config.get('ylabel', 'Value')); 
            ax.legend(loc='best', fontsize='small')
            ax.grid(True)
            
            canvas = FigureCanvasTkAgg(fig, master=self.comparison_tab)
            canvas.draw()
            canvas.get_tk_widget().grid(row=row_idx, column=col_idx, padx=5, pady=5, sticky="nsew")
            plot_idx += 1


    def create_image_viewer_tab(self, parent_frame):
        # Frame untuk kontrol (tidak ada tombol "Pilih Folder Gambar" lagi di sini, karena otomatis)
        control_frame = ttk.Frame(parent_frame)
        control_frame.pack(pady=10, padx=10, fill='x')

        ttk.Label(control_frame, text="Gambar Batch Training dari Run Terpilih:").pack(side=tk.LEFT, padx=5)
        self.image_path_label = ttk.Label(control_frame, text="Pilih 'Muat Data Training' dan Training Run.")
        self.image_path_label.pack(side=tk.LEFT, padx=5, expand=True, fill='x')
        # ttk.Button(control_frame, text="Pilih Folder Gambar", command=self.load_detection_images).pack(side=tk.LEFT, padx=5) # Removed

        main_image_frame = ttk.Frame(parent_frame)
        main_image_frame.pack(pady=10, padx=10, fill='both', expand=True)
        main_image_frame.columnconfigure(0, weight=0)
        main_image_frame.columnconfigure(1, weight=1)
        main_image_frame.rowconfigure(0, weight=1)

        thumbnail_frame = ttk.Frame(main_image_frame)
        thumbnail_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        
        self.canvas_thumbnail = tk.Canvas(thumbnail_frame, borderwidth=0, background="#F0F0F0")
        self.thumbnail_scrollbar = ttk.Scrollbar(thumbnail_frame, orient="vertical", command=self.canvas_thumbnail.yview)
        self.scrollable_frame = ttk.Frame(self.canvas_thumbnail)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas_thumbnail.configure(
                scrollregion=self.canvas_thumbnail.bbox("all")
            )
        )

        self.canvas_thumbnail.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas_thumbnail.configure(yscrollcommand=self.thumbnail_scrollbar.set)

        self.canvas_thumbnail.pack(side="left", fill="both", expand=True)
        self.thumbnail_scrollbar.pack(side="right", fill="y")

        self.image_display_frame = ttk.Frame(main_image_frame, relief=tk.RIDGE, borderwidth=2)
        self.image_display_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        self.image_display_frame.pack_propagate(False)

        self.main_image_label = ttk.Label(self.image_display_frame)
        self.main_image_label.pack(expand=True)
        self.main_image_label.bind("<Configure>", self.resize_main_image)

        ttk.Label(self.image_display_frame, text="Pilih 'Muat Data Training' dan Training Run untuk melihat gambar batch.").pack(expand=True, pady=50)


    # Removed load_detection_images as it's now handled by on_run_selected
    # def load_detection_images(self):
    #     initial_dir = 'D:/parkingyolov8web/runs/detect/'
    #     folder_path = filedialog.askdirectory(initialdir=initial_dir, title="Pilih Folder Gambar Hasil Deteksi")
    #     
    #     if not folder_path:
    #         return
    #     self.image_display_path = folder_path
    #     self.image_path_label.config(text=f"Folder: {os.path.basename(folder_path)}")
    #     self.update_image_viewer()


    def update_image_viewer(self, folder_path_for_images=None): # Now accepts a folder path
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        for widget in self.image_display_frame.winfo_children():
            widget.destroy()
        self.current_image_widgets = []

        if folder_path_for_images is None or not os.path.exists(folder_path_for_images):
            ttk.Label(self.image_display_frame, text="Folder gambar batch tidak ditemukan atau tidak dipilih.").pack(expand=True, pady=50)
            self.image_path_label.config(text="Tidak ada gambar batch")
            return

        self.image_path_label.config(text=f"Folder: {os.path.basename(folder_path_for_images)}")

        pattern = re.compile(r'^train_batch\d+\.(jpg|jpeg|png|gif|bmp)$', re.IGNORECASE)

        image_files = [
            f for f in os.listdir(folder_path_for_images) # Use the passed folder_path_for_images
            if pattern.match(f)
        ]
        image_files.sort(key=lambda f: int(re.search(r'\d+', f).group()))

        if not image_files:
            ttk.Label(self.image_display_frame, text="Tidak ada gambar 'train_batchX.jpg' ditemukan di folder ini.").pack(expand=True, pady=50)
            return

        for i, filename in enumerate(image_files):
            filepath = os.path.join(folder_path_for_images, filename) # Use the passed folder_path_for_images
            try:
                img = Image.open(filepath)
                img.thumbnail((100, 100))
                img_tk = ImageTk.PhotoImage(img)

                label = ttk.Label(self.scrollable_frame, image=img_tk)
                label.image = img_tk
                label.pack(pady=2, padx=2)
                
                label.bind("<Button-1>", lambda e, path=filepath: self.display_main_image(path))
            except Exception as e:
                print(f"Gagal memuat thumbnail {filename}: {e}")

        if image_files:
            first_image_path = os.path.join(folder_path_for_images, image_files[0]) # Use the passed folder_path_for_images
            self.display_main_image(first_image_path)
    
    def display_main_image(self, image_path):
        for widget in self.current_image_widgets:
            widget.destroy()
        self.current_image_widgets = []

        try:
            original_img = Image.open(image_path)
            self.current_display_image = original_img
            
            self.main_image_label = ttk.Label(self.image_display_frame)
            self.main_image_label.pack(expand=True)
            self.main_image_label.bind("<Configure>", self.resize_main_image)
            self.current_image_widgets.append(self.main_image_label)

            self.resize_main_image(None)
            
        except Exception as e:
            ttk.Label(self.image_display_frame, text=f"Gagal memuat gambar: {e}").pack()
            print(f"Error displaying main image: {e}")

    def resize_main_image(self, event):
        if hasattr(self, 'current_display_image') and self.current_display_image:
            frame_width = self.image_display_frame.winfo_width()
            frame_height = self.image_display_frame.winfo_height()

            if frame_width == 0 or frame_height == 0:
                return

            original_width, original_height = self.current_display_image.size

            ratio_w = frame_width / original_width
            ratio_h = frame_height / original_height
            
            if ratio_w < ratio_h:
                new_width = int(original_width * ratio_w)
                new_height = int(original_height * ratio_w)
            else:
                new_width = int(original_width * ratio_h)
                new_height = int(original_height * ratio_h)
            
            if new_width == 0: new_width = 1
            if new_height == 0: new_height = 1

            resized_img = self.current_display_image.resize((new_width, new_height), Image.LANCZOS)
            img_tk = ImageTk.PhotoImage(resized_img)
            
            self.main_image_label.config(image=img_tk)
            self.main_image_label.image = img_tk


if __name__ == "__main__":
    app = DashboardApp()
    app.mainloop()