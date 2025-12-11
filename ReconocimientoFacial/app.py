import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import face_recognition
import os
import numpy as np
import threading
import time

# --- CONFIGURACIÓN DE IA ---
MODELO_YOLO = "yolov8n.pt"  # Modelo rápido
UMBRAL_CONFIANZA = 0.50     # 50% de certeza

# --- DICCIONARIO DE TRADUCCIÓN (INGLÉS -> ESPAÑOL) ---
# YOLO devuelve los nombres en inglés. Aquí los convertimos.
TRADUCCIONES = {
    "bird": "AVE",
    "cat": "GATO",
    "dog": "PERRO",
    "horse": "CABALLO",
    "sheep": "OVEJA",
    "cow": "VACA",
    "elephant": "ELEFANTE",
    "bear": "OSO",
    "zebra": "CEBRA",
    "giraffe": "JIRAFA",
    # Otros objetos comunes por si acaso:
    "person": "PERSONA" 
}

# Intentamos importar YOLO
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("AVISO: Instala ultralytics: pip install ultralytics")

# --- COLORES ---
COLOR_BG = "#121212"
COLOR_PANEL = "#1E1E1E"
COLOR_ACCENT = "#2979FF"
COLOR_SUCCESS = "#00E676"
COLOR_WARNING = "#FFEA00" 
COLOR_TEXT = "#FFFFFF"

class FaceRecognitionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        
        # --- Variables de Estado ---
        self.known_face_encodings = []
        self.known_face_names = []
        self.current_frame = None
        self.running = True
        self.processing_lock = False 
        
        # Resultados compartidos
        self.face_locations = []
        self.face_names = []
        self.animal_detections = [] 
        self.frame_count = 0
        
        # --- Configuración Ventana ---
        self.title("BioSecure ID - Español")
        self.geometry("800x680")
        self.resizable(False, False)
        self.configure(bg=COLOR_BG)
        
        # --- Rutas ---
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        self.RutaRostros = os.path.join(BASE_DIR, "data", "rostros_registrados")
        os.makedirs(self.RutaRostros, exist_ok=True)

        # --- Carga de IA ---
        self.animal_model = None
        
        # IDs COCO de animales:
        # 14:Ave, 15:Gato, 16:Perro, 17:Caballo, 18:Oveja, 19:Vaca, 
        # 20:Elefante, 21:Oso, 22:Cebra, 23:Jirafa
        self.target_animals = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23] 

        if YOLO_AVAILABLE:
            print(f"Cargando modelo ({MODELO_YOLO})...")
            try:
                self.animal_model = YOLO(MODELO_YOLO) 
            except Exception as e:
                print(f"Error cargando YOLO: {e}")
        else:
            try:
                cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalcatface.xml')
                self.animal_cascade = cv2.CascadeClassifier(cascade_path)
            except: pass

        # --- Interfaz e Inicio ---
        self.setup_ui()
        self.after(200, self.start_system)

    def setup_ui(self):
        # Header
        tk.Label(self, text="SISTEMA DE MONITOREO UNIVERSAL", font=("Segoe UI", 12, "bold"), bg=COLOR_BG, fg="#888").pack(pady=10)

        # Video
        self.video_container = tk.Frame(self, bg="black", width=640, height=480)
        self.video_container.pack_propagate(False)
        self.video_container.pack(pady=5)
        self.video_label = tk.Label(self.video_container, bg="black")
        self.video_label.place(x=0, y=0, relwidth=1, relheight=1)

        # Panel de Control
        control = tk.Frame(self, bg=COLOR_PANEL, height=120)
        control.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)
        
        # Estado
        f_status = tk.Frame(control, bg=COLOR_PANEL)
        f_status.pack(side=tk.LEFT, padx=20, pady=20)
        self.lbl_detect = tk.Label(f_status, text="INICIANDO...", font=("Segoe UI", 14, "bold"), bg=COLOR_PANEL, fg="#555")
        self.lbl_detect.pack(anchor="w")
        self.lbl_fps = tk.Label(f_status, text="FPS: --", font=("Consolas", 9), bg=COLOR_PANEL, fg="#555")
        self.lbl_fps.pack(anchor="w")

        # Botones
        f_btns = tk.Frame(control, bg=COLOR_PANEL)
        f_btns.pack(side=tk.RIGHT, padx=20, pady=20)
        
        tk.Label(f_btns, text="Nombre:", bg=COLOR_PANEL, fg="#aaa").pack(anchor="w")
        self.name_entry = tk.Entry(f_btns, bg="#333", fg="white", width=20)
        self.name_entry.pack(pady=2)
        
        b_row = tk.Frame(f_btns, bg=COLOR_PANEL)
        b_row.pack()
        tk.Button(b_row, text="REGISTRAR (CAM)", bg=COLOR_ACCENT, fg="white", command=self.register_face_cam).pack(side=tk.LEFT, padx=2)
        tk.Button(b_row, text="ANALIZAR FOTO", bg="#424242", fg="white", command=self.upload_and_analyze).pack(side=tk.LEFT, padx=2)

    def start_system(self):
        threading.Thread(target=self.load_known_faces, daemon=True).start()
        
        # Priorizar velocidad (DSHOW)
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened(): self.cap = cv2.VideoCapture(0)
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        threading.Thread(target=self.video_loop, daemon=True).start()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def video_loop(self):
        prev_time = 0
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            self.current_frame = frame
            self.frame_count += 1
            
            # IA en hilo separado
            if self.frame_count % 3 == 0 and not self.processing_lock:
                self.processing_lock = True
                threading.Thread(target=self.process_ai_live, args=(frame.copy(),), daemon=True).start()

            # Dibujado
            if self.face_locations:
                for (top, right, bottom, left), name in zip(self.face_locations, self.face_names):
                    top *= 4; right *= 4; bottom *= 4; left *= 4
                    color = (0, 255, 100) if name != "Desconocido" else (0, 0, 255)
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    cv2.putText(frame, name, (left, bottom-10), cv2.FONT_HERSHEY_DUPLEX, 0.6, color, 1)

            if self.animal_detections:
                for (x, y, w, h, label) in self.animal_detections:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 165, 255), 2)
                    cv2.putText(frame, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)

            try:
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                imgtk = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
                self.video_label.configure(image=imgtk)
                self.video_label.image = imgtk
            except: pass
            
            # FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if curr_time - prev_time > 0 else 30
            prev_time = curr_time
            if self.frame_count % 30 == 0:
                self.lbl_fps.config(text=f"FPS: {int(fps)}")

    def process_ai_live(self, frame):
        try:
            # 1. Rostros
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            face_locs = face_recognition.face_locations(rgb_small)
            face_names = []
            
            if face_locs:
                encodings = face_recognition.face_encodings(rgb_small, face_locs)
                for encoding in encodings:
                    matches = face_recognition.compare_faces(self.known_face_encodings, encoding, tolerance=0.5)
                    name = "Desconocido"
                    if True in matches:
                        idx = matches.index(True)
                        name = self.known_face_names[idx]
                    face_names.append(name)

            # 2. Animales (TODOS)
            final_animals = []
            if YOLO_AVAILABLE and self.animal_model:
                results = self.animal_model(frame, verbose=False, conf=UMBRAL_CONFIANZA, iou=0.5)
                
                for r in results:
                    for box in r.boxes:
                        cls = int(box.cls[0])
                        if cls in self.target_animals:
                            x, y, x2, y2 = box.xyxy[0]
                            w, h = int(x2-x), int(y2-y)
                            
                            # --- TRADUCCIÓN A ESPAÑOL ---
                            # Obtenemos el nombre en inglés original (ej. 'bird', 'horse')
                            english_name = self.animal_model.names[cls].lower()
                            # Buscamos en nuestro diccionario. Si no existe, usa el inglés en mayúsculas.
                            display_name = TRADUCCIONES.get(english_name, english_name.upper())
                            
                            label = f"{display_name} {int(box.conf[0]*100)}%"
                            final_animals.append((int(x), int(y), w, h, label))
            
            # Fallback antiguo
            elif hasattr(self, 'animal_cascade'):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                candidates = self.animal_cascade.detectMultiScale(gray, 1.2, 6, minSize=(80, 80))
                for (x, y, w, h) in candidates: 
                    final_animals.append((x, y, w, h, "GATO?"))

            self.face_locations = face_locs
            self.face_names = face_names
            self.animal_detections = final_animals
            
            txt, col = "ESPERANDO...", "#555"
            if face_names:
                txt, col = f"ID: {face_names[0]}", COLOR_SUCCESS
            elif final_animals:
                txt, col = f"{final_animals[0][4]}", COLOR_WARNING
            
            self.after(0, lambda: self.lbl_detect.config(text=txt, fg=col))

        except Exception as e: print(f"Error IA: {e}")
        finally:
            self.processing_lock = False

    # --- FUNCIONES DE SUBIDA Y ANÁLISIS ---
    def upload_and_analyze(self):
        file_path = filedialog.askopenfilename(title="Seleccionar Foto", filetypes=[("Imágenes", "*.jpg *.png *.jpeg")])
        if not file_path: return
        
        try:
            img_cv = cv2.imread(file_path)
            self.show_popup(img_cv, "Análisis Estático")
            
            report = "--- REPORTE DE IA ---\n"
            
            # Rostros
            rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            if face_recognition.face_locations(rgb):
                report += "✅ ROSTRO HUMANO DETECTADO\n"
            
            # Animales
            if YOLO_AVAILABLE:
                # Bajamos confianza para fotos estáticas (0.30)
                results = self.animal_model(img_cv, conf=0.30)
                found_animal = False
                for r in results:
                    for box in r.boxes:
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        if cls in self.target_animals:
                            found_animal = True
                            
                            # Traducción
                            english_name = self.animal_model.names[cls].lower()
                            display_name = TRADUCCIONES.get(english_name, english_name.upper())
                            
                            estado = "CONFIRMADO" if conf > 0.6 else "POSIBLE"
                            report += f"🐾 {estado}: {display_name} ({int(conf*100)}%)\n"
                
                if not found_animal: report += "No se detectaron animales de la lista.\n"
            
            messagebox.showinfo("Resultado", report)
            
            name = self.name_entry.get().strip()
            if name and "ROSTRO" in report:
                if messagebox.askyesno("Guardar", f"¿Guardar rostro como '{name}'?"):
                    cv2.imwrite(os.path.join(self.RutaRostros, f"{name}.jpg"), img_cv)
                    self.load_known_faces()

        except Exception as e: messagebox.showerror("Error", str(e))

    def show_popup(self, img, title):
        top = tk.Toplevel(self)
        top.title(title)
        h, w = img.shape[:2]
        factor = 500 / h if h > w else 500 / w
        img_res = cv2.resize(img, (int(w*factor), int(h*factor)))
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(img_res, cv2.COLOR_BGR2RGB)))
        lbl = tk.Label(top, image=imgtk)
        lbl.image = imgtk
        lbl.pack()

    def register_face_cam(self):
        name = self.name_entry.get().strip()
        if not name or self.current_frame is None: return
        rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
        if face_recognition.face_locations(rgb):
            cv2.imwrite(os.path.join(self.RutaRostros, f"{name}.jpg"), self.current_frame)
            self.load_known_faces()
            messagebox.showinfo("Guardado", f"{name} registrado.")
        else: messagebox.showwarning("Error", "No veo ningún rostro.")

    def load_known_faces(self):
        self.known_face_encodings = []
        self.known_face_names = []
        if os.path.exists(self.RutaRostros):
            for f in os.listdir(self.RutaRostros):
                if f.endswith('.jpg'):
                    try:
                        img = face_recognition.load_image_file(os.path.join(self.RutaRostros, f))
                        enc = face_recognition.face_encodings(img)
                        if enc:
                            self.known_face_encodings.append(enc[0])
                            self.known_face_names.append(f.split('.')[0])
                    except: pass
        print("BD Cargada")

    def on_closing(self):
        self.running = False
        if hasattr(self, 'cap'): self.cap.release()
        self.destroy()

if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.mainloop()