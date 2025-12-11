import tkinter as tk
from tkinter import ttk
import time
import re
import cv2 
from PIL import Image, ImageTk 
import numpy as np

try:
    import easyocr
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("[ERROR] Instale EasyOCR: pip install easyocr")

class PlateRecognitionApp:
    """
    Sistema de Reconocimiento de Placas con Detección por Color
    Ahora compatible con placas naranjas (públicas) y blancas (privadas) de Ecuador.
    """
    def _init_(self, root):
        self.root = root
        self.root.title("Reconocimiento de Placas - Doble Color (Ecuador)")
        self.root.geometry("900x750")

        # Variables
        self.running = False
        self.cap = None
        self.ocr_reader = None
        self.current_photo = None 
        self._last_log_time = 0
        self._last_detected_plate = ""
        
        # Base de datos de placas autorizadas (inicia vacía)
        self.authorized_plates = {}
        
        self.crear_widgets() 
        self.cargar_ocr()

    def agregar_historial(self, mensaje, tipo="info"):
        """Agrega mensaje al historial con color"""
        try:
            self.text_historial.tag_config("info", foreground="#3498DB")
            self.text_historial.tag_config("error", foreground="#E74C3C")
            self.text_historial.tag_config("success", foreground="#2ECC71")
            self.text_historial.tag_config("warning", foreground="#F39C12")
            self.text_historial.tag_config("permitido", foreground="#27AE60", font=('Helvetica', 10, 'bold'))
            self.text_historial.tag_config("denegado", foreground="#C0392B", font=('Helvetica', 10, 'bold'))

            timestamp = time.strftime("[%H:%M:%S] ")
            self.text_historial.insert(tk.END, timestamp + mensaje + "\n", tipo)
            self.text_historial.see(tk.END)
        except:
            print(f"Log: {mensaje}")
    
    def crear_widgets(self):
        """Crea la interfaz de usuario"""
        # Estilo
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('TFrame', background='#ecf0f1')
        style.configure('TLabelFrame', background='#ecf0f1', foreground='#2c3e50')
        style.configure('TLabel', background='#ecf0f1', foreground='#2c3e50')
        style.configure('TButton', font=('Helvetica', 10, 'bold'))
        
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)

        # 1. VISOR DE CÁMARA
        camera_frame = ttk.LabelFrame(main_frame, text="Feed de Cámara y Detección (Soporte Naranja y Blanco)", padding="10")
        camera_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=10)
        
        self.lbl_camera = ttk.Label(camera_frame, 
                                     text="Presione INICIAR para comenzar", 
                                     background="#2C3E50", foreground="#ECF0F1", 
                                     anchor="center", 
                                     font=('Helvetica', 14, 'bold'))
        self.lbl_camera.pack(padx=10, pady=10, fill='both', expand=True) 
        
        # ETIQUETA DE ESTADO DE ACCESO
        self.access_status_label = ttk.Label(camera_frame, 
                                             text="ESPERANDO PLACA...", 
                                             font=('Helvetica', 16, 'bold'),
                                             background="#2C3E50", foreground="white",
                                             anchor="center", padding=5)
        self.access_status_label.pack(fill='x', padx=10, pady=(0, 10))
        
        camera_frame.config(width=700, height=400)
        camera_frame.pack_propagate(False) 

        # 2. PANEL DE PLACA DETECTADA (GRANDE)
        placa_frame = ttk.LabelFrame(main_frame, text="PLACA RECONOCIDA", padding="10")
        placa_frame.grid(row=1, column=0, sticky="ew", pady=10)
        
        self.lbl_placa = tk.Label(placa_frame, 
                                     text="---", 
                                     font=('Courier New', 40, 'bold'),
                                     bg="#34495E",
                                     fg="#ECF0F1",
                                     pady=15)
        self.lbl_placa.pack(fill='both', expand=True)

        # 3. PANEL DE REGISTRO
        register_frame = ttk.LabelFrame(main_frame, text="Registro de Placas Autorizadas", padding="10")
        register_frame.grid(row=2, column=0, sticky="ew", pady=10)
        register_frame.columnconfigure(1, weight=1)
        
        ttk.Label(register_frame, text="Placa (Ej: ABC1234):").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.plate_entry = ttk.Entry(register_frame, width=15, font=('Courier', 12))
        self.plate_entry.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
        self.plate_entry.bind('<KeyRelease>', lambda e: self.plate_entry.delete(8, tk.END))

        ttk.Button(register_frame, text="✓ Registrar", command=self.registrar_placa).grid(row=0, column=2, padx=5, pady=5)
        
        # 4. BOTONES DE CONTROL 
        btn_frame = ttk.Frame(main_frame)
        btn_frame.grid(row=3, column=0, pady=10, sticky="ew")
        
        self.btn_iniciar = ttk.Button(btn_frame, text="▶ INICIAR", command=self.iniciar_reconocimiento)
        self.btn_iniciar.pack(side=tk.LEFT, padx=5, fill='x', expand=True)
        
        self.btn_detener = ttk.Button(btn_frame, text="⏹ DETENER", command=self.detener_reconocimiento, state='disabled')
        self.btn_detener.pack(side=tk.LEFT, padx=5, fill='x', expand=True)
        
        # 5. HISTORIAL
        historial_label = ttk.Label(main_frame, text="Historial de Eventos:")
        historial_label.grid(row=4, column=0, sticky=tk.W, pady=(10, 0))

        self.text_historial = tk.Text(main_frame, height=8, wrap=tk.WORD, bg="#ECF0F1", state=tk.NORMAL, font=('Consolas', 9))
        self.text_historial.grid(row=5, column=0, sticky=(tk.W, tk.E), pady=(5, 10))
        
        scroll_historial = ttk.Scrollbar(main_frame, command=self.text_historial.yview)
        scroll_historial.grid(row=5, column=1, sticky='ns')
        self.text_historial['yscrollcommand'] = scroll_historial.set

    def registrar_placa(self):
        """Registra una nueva placa"""
        plate = self.plate_entry.get().strip().upper()
        
        # Limpiar la placa
        plate = re.sub(r'[^A-Z0-9]', '', plate)
        
        if len(plate) < 4:
            self.agregar_historial("[ERROR] La placa debe tener al menos 4 caracteres", "error")
            return
            
        if plate in self.authorized_plates:
            self.agregar_historial(f"[WARNING] {plate} ya está registrada", "warning")
            return

        self.authorized_plates[plate] = "AUTORIZADO" 
        self.agregar_historial(f"[✓] Placa {plate} registrada exitosamente", "success")
        self.plate_entry.delete(0, tk.END)

    def cargar_ocr(self):
        """Carga el motor OCR"""
        if not OCR_AVAILABLE:
            self.agregar_historial("[ERROR] EasyOCR no instalado. Use: pip install easyocr", "error")
            return
            
        try:
            self.agregar_historial("[INFO] Cargando motor OCR...", "info")
            self.root.update()
            
            # Cargar EasyOCR (sin GPU para máxima compatibilidad)
            self.ocr_reader = easyocr.Reader(['es', 'en'], gpu=False, verbose=False)
            self.agregar_historial("[✓] OCR cargado correctamente", "success")
            
        except Exception as e:
            self.agregar_historial(f"[ERROR] Fallo al cargar OCR: {e}", "error")

    def iniciar_reconocimiento(self):
        """Inicia la cámara"""
        if self.running:
            return

        self.cap = cv2.VideoCapture(0) 

        if not self.cap.isOpened():
            self.agregar_historial("[ERROR] No se pudo abrir la cámara", "error")
            return

        self.running = True
        self.btn_iniciar.config(state='disabled')
        self.btn_detener.config(state='normal')
        self.agregar_historial("[INFO] ▶ Sistema iniciado - Detectando placas...", "info")
        self.procesar_frame()

    def detener_reconocimiento(self):
        """Detiene el sistema"""
        if self.running:
            self.running = False
            if self.cap:
                self.cap.release()
                self.cap = None
            
            self.btn_iniciar.config(state='normal')
            self.btn_detener.config(state='disabled')
            self.lbl_camera.config(image='', text="Sistema detenido", background="#555")
            self.lbl_placa.config(text="---", bg="#34495E")
            self.access_status_label.config(text="ESPERANDO PLACA...", background="#2C3E50")
            self.agregar_historial("[INFO] ⏹ Sistema detenido", "info")

    def detectar_placa(self, frame):
        """
        Detecta placas basándose en la combinación de rangos de color naranja y blanco.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # --- 1. Rango de color NARANJA (Placas Públicas/Comerciales) ---
        lower_orange = (5, 80, 80)
        upper_orange = (25, 255, 255)
        mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)
        
        # --- 2. Rango de color BLANCO (Placas Privadas/Reflectivas) ---
        # Blanco = Baja Saturación (S) y Alto Brillo/Valor (V)
        # S < 30 y V > 180 (Ajuste típico para detectar superficies blancas y brillantes)
        lower_white = (0, 0, 180) 
        upper_white = (180, 30, 255)
        mask_white = cv2.inRange(hsv, lower_white, upper_white)

        # --- 3. COMBINAR MÁSCARAS ---
        # Unimos las detecciones de naranja O blanco
        combined_mask = cv2.bitwise_or(mask_orange, mask_white)
        
        # Limpieza morfológica para refinar la forma y eliminar ruido
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        placas = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            if area > 1500:  # Área mínima (ajustar según la distancia de la cámara)
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = w / float(h)
                
                # Proporción típica de placas (1.3 a 6.5)
                if 1.3 < aspect_ratio < 6.5:
                    placas.append((x, y, w, h, area))
        
        # Ordenar por área (la más grande primero)
        placas.sort(key=lambda x: x[4], reverse=True)
        return placas

    def limpiar_texto_ocr(self, texto):
        """
        Limpia y valida el texto del OCR para que coincida con el formato de placa (ABC1234 o similar).
        """
        texto = texto.upper()
        # Elimina caracteres que no sean letras o números
        texto = re.sub(r'[^A-Z0-9]', '', texto)
        
        # Requerimiento de longitud mínima y máxima
        if len(texto) < 5 or len(texto) > 8:
            return None
            
        # Para ser una placa, debe tener letras y números.
        if not re.search(r'[A-Z]', texto) or not re.search(r'\d', texto):
            return None
            
        return texto

    def realizar_ocr(self, plate_image):
        """Realiza OCR en la imagen de la placa"""
        if self.ocr_reader is None:
            return None
        
        try:
            # Preprocesamiento general para mejorar el OCR
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
            
            # Aumentar contraste
            gray = cv2.convertScaleAbs(gray, alpha=1.8, beta=20)
            
            # Aplicar OCR
            resultados = self.ocr_reader.readtext(gray, detail=0, paragraph=False, 
                                                     allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
            
            # Procesar resultados y buscar la placa válida
            for texto in resultados:
                placa_limpia = self.limpiar_texto_ocr(texto)
                if placa_limpia:
                    return placa_limpia
            
            return None
            
        except Exception as e:
            # self.agregar_historial(f"Error OCR: {e}", "warning")
            return None

    def actualizar_estado_acceso(self, plate):
        """Actualiza el estado de acceso"""
        plate_clean = re.sub(r'[^A-Z0-9]', '', plate.upper())
        
        # Evitar spam de logs
        if plate_clean == self._last_detected_plate:
            if time.time() - self._last_log_time < 3:
                return
        
        self._last_detected_plate = plate_clean
        self._last_log_time = time.time()
        
        # Verificar autorización
        if plate_clean in self.authorized_plates:
            role = self.authorized_plates[plate_clean]
            status_text = f"✓ ACCESO PERMITIDO - {role}"
            bg_color = "#27AE60" # Verde
            placa_bg = "#27AE60"
            log_type = "permitido"
        else:
            status_text = f"✗ ACCESO DENEGADO"
            bg_color = "#C0392B" # Rojo
            placa_bg = "#E74C3C"
            log_type = "denegado"

        # Actualizar interfaz
        self.access_status_label.config(text=status_text, background=bg_color)
        self.lbl_placa.config(text=plate_clean, bg=placa_bg, fg="white")
        self.agregar_historial(f"[{plate_clean}] {status_text}", log_type)

    def procesar_frame(self):
        """Bucle principal de procesamiento"""
        if not self.running or not self.cap:
            return

        ret, frame = self.cap.read()
        
        if not ret:
            self.agregar_historial("[ERROR] No se pudo leer el frame", "error")
            self.detener_reconocimiento()
            return
        
        frame_display = frame.copy()
        
        # LLAMADA A LA FUNCIÓN DE DETECCIÓN ACTUALIZADA (Soporta Naranja y Blanco)
        try:
            placas = self.detectar_placa(frame)
            
            placa_reconocida_en_frame = False
            
            if placas:
                # Procesar la placa más grande
                x, y, w, h, area = placas[0]
                
                # Dibujar rectángulo de detección (Color AZUL CLARO)
                cv2.rectangle(frame_display, (x, y), (x+w, y+h), (255, 200, 0), 3)
                
                # Extraer ROI con un pequeño margen
                margin = 5
                y1 = max(0, y - margin)
                y2 = min(frame.shape[0], y + h + margin)
                x1 = max(0, x - margin)
                x2 = min(frame.shape[1], x + w + margin)
                
                plate_roi = frame[y1:y2, x1:x2]
                
                # OCR cada 1.5 segundos
                current_time = time.time()
                if current_time - self._last_log_time > 1.5:
                    if plate_roi.size > 500:
                        texto_placa = self.realizar_ocr(plate_roi)
                        
                        if texto_placa:
                            placa_reconocida_en_frame = True
                            self.actualizar_estado_acceso(texto_placa)
                            
                            # Mostrar en video
                            cv2.putText(frame_display, texto_placa, 
                                        (x, y + h + 35), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 
                                        1.2, (255, 200, 0), 3)
            
            # Resetear el estado de la placa visual si no hay detección por 4 segundos
            if time.time() - self._last_log_time > 4:
                self.lbl_placa.config(text="---", bg="#34495E", fg="#ECF0F1")
                self.access_status_label.config(text="ESPERANDO PLACA...", background="#2C3E50")
                self._last_detected_plate = ""

        except Exception as e:
            self.agregar_historial(f"[ERROR] Error crítico en detección: {e}", "error")
        
        # Actualizar display
        try:
            cv2image = cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(cv2image)
            
            lbl_width = self.lbl_camera.winfo_width()
            lbl_height = self.lbl_camera.winfo_height()
            
            if lbl_width < 100:
                lbl_width, lbl_height = 700, 400
            
            img_pil = img_pil.resize((lbl_width, lbl_height), Image.Resampling.LANCZOS)
            
            self.current_photo = ImageTk.PhotoImage(image=img_pil)
            self.lbl_camera.config(image=self.current_photo, text="")
            
        except Exception as e:
            print(f"Error actualizando imagen: {e}")

        # Continuar bucle
        self.root.after(30, self.procesar_frame)


if _name_ == "_main_":
    root = tk.Tk()
    app = PlateRecognitionApp(root)
    root.mainloop()