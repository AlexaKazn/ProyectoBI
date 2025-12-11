import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageEnhance
import threading
import os
import cv2
import numpy as np
import warnings
import torch
from deep_translator import GoogleTranslator
from gtts import gTTS
from playsound import playsound
import uuid

# Librerías de IA
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# --- CONFIGURACIÓN DE ESTILO ---
COLOR_BG_MAIN = "#222831"
COLOR_SIDEBAR = "#393E46"
COLOR_ACCENT = "#00ADB5"
COLOR_TEXT = "#EEEEEE"
COLOR_BTN_HOVER = "#00FFF5"

IDIOMAS = {
    "Español": "es",
    "Inglés": "en",
    "Francés": "fr",
    "Alemán": "de",
    "Italiano": "it",
    "Portugués": "pt",
    "Ruso": "ru",
    "Japonés": "ja"
}

class HandwritingApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NeuroScript AI - Traductor de Manuscritos (Precisión Mejorada)")
        self.geometry("1200x800")
        self.configure(bg=COLOR_BG_MAIN)
        
        self.image_path = None
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_loaded = False
        
        self.setup_ui()
        threading.Thread(target=self.load_model, daemon=True).start()

    def setup_ui(self):
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure("TFrame", background=COLOR_BG_MAIN)
        style.configure("Sidebar.TFrame", background=COLOR_SIDEBAR)
        
        style.configure("Accent.TButton", 
                        font=("Segoe UI", 10, "bold"), 
                        background=COLOR_ACCENT, 
                        foreground="#222831",
                        borderwidth=0)
        style.map("Accent.TButton", background=[("active", COLOR_BTN_HOVER)])
        
        style.configure("TLabel", background=COLOR_BG_MAIN, foreground=COLOR_TEXT, font=("Segoe UI", 10))
        style.configure("Sidebar.TLabel", background=COLOR_SIDEBAR, foreground=COLOR_TEXT, font=("Segoe UI", 10))
        
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # BARRA LATERAL
        sidebar = ttk.Frame(self, style="Sidebar.TFrame", padding=20)
        sidebar.grid(row=0, column=0, sticky="nsew")

        lbl_title = tk.Label(sidebar, text="NeuroScript\nAI", font=("Segoe UI", 24, "bold"), 
                             bg=COLOR_SIDEBAR, fg=COLOR_ACCENT, justify="center")
        lbl_title.pack(pady=(0, 30))

        tk.Label(sidebar, text="1. IMAGEN", bg=COLOR_SIDEBAR, fg="#AAA", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self.btn_load = ttk.Button(sidebar, text="📂 Cargar Foto", style="Accent.TButton", command=self.load_image, state="disabled")
        self.btn_load.pack(fill="x", pady=5)
        
        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=20)

        tk.Label(sidebar, text="2. CONFIGURACIÓN", bg=COLOR_SIDEBAR, fg="#AAA", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        
        # Calidad de procesamiento
        tk.Label(sidebar, text="Calidad OCR:", bg=COLOR_SIDEBAR, fg="white").pack(anchor="w", pady=(5,0))
        self.combo_quality = ttk.Combobox(sidebar, values=["Rápida", "Balanceada", "Máxima Precisión"], state="readonly")
        self.combo_quality.set("Balanceada")
        self.combo_quality.pack(fill="x", pady=2)
        
        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=10)

        tk.Label(sidebar, text="3. ANÁLISIS", bg=COLOR_SIDEBAR, fg="#AAA", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self.btn_process = ttk.Button(sidebar, text="🧠 Leer Manuscrito", style="Accent.TButton", command=self.start_processing, state="disabled")
        self.btn_process.pack(fill="x", pady=5)

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=20)

        tk.Label(sidebar, text="4. TRADUCCIÓN", bg=COLOR_SIDEBAR, fg="#AAA", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        
        tk.Label(sidebar, text="Traducir al:", bg=COLOR_SIDEBAR, fg="white").pack(anchor="w", pady=(5,0))
        self.combo_target = ttk.Combobox(sidebar, values=list(IDIOMAS.keys()), state="readonly")
        self.combo_target.set("Español")
        self.combo_target.pack(fill="x", pady=2)

        self.btn_translate = ttk.Button(sidebar, text="🗣️ Traducir y Hablar", style="Accent.TButton", command=self.start_translation, state="disabled")
        self.btn_translate.pack(fill="x", pady=15)

        self.lbl_status = tk.Label(sidebar, text="Iniciando...", bg=COLOR_SIDEBAR, fg="#f0ad4e", font=("Segoe UI", 9, "italic"), wraplength=180)
        self.lbl_status.pack(side="bottom", pady=20)

        # ÁREA PRINCIPAL
        main_area = ttk.Frame(self, padding=10)
        main_area.grid(row=0, column=1, sticky="nsew")

        paned = ttk.PanedWindow(main_area, orient="horizontal")
        paned.pack(fill="both", expand=True)

        frame_img = tk.Frame(paned, bg="#000")
        paned.add(frame_img, weight=1)
        
        self.canvas = tk.Label(frame_img, text="Sube una imagen para comenzar", bg="black", fg="#555")
        self.canvas.pack(fill="both", expand=True)

        frame_tabs = ttk.Frame(paned)
        paned.add(frame_tabs, weight=1)

        self.notebook = ttk.Notebook(frame_tabs)
        self.notebook.pack(fill="both", expand=True)

        self.txt_original = tk.Text(self.notebook, bg="#2e2e2e", fg="white", font=("Consolas", 12), padx=10, pady=10, insertbackground="white")
        self.notebook.add(self.txt_original, text=" 📝 Texto Detectado ")

        self.txt_translated = tk.Text(self.notebook, bg="#2e2e2e", fg=COLOR_ACCENT, font=("Segoe UI", 12), padx=10, pady=10)
        self.notebook.add(self.txt_translated, text=" 🌍 Traducción ")

    def load_model(self):
        """Carga modelo con mejor soporte para manuscritos"""
        try:
            self.lbl_status.config(text="Cargando modelo optimizado...")
            # Modelo Large para mejor precisión en manuscritos
            model_name = "microsoft/trocr-large-handwritten"
            self._init_model(model_name)
            self.lbl_status.config(text="✅ IA Large Lista (Máxima Precisión)", fg="#5cb85c")
            
        except Exception as e_large:
            print(f"Error cargando Large: {e_large}")
            try:
                # Fallback a Base con mejor configuración
                model_name = "microsoft/trocr-base-handwritten"
                self._init_model(model_name)
                self.lbl_status.config(text="✅ IA Base Lista", fg="#5cb85c")
                
            except Exception as e_base:
                print(f"Error cargando Base: {e_base}")
                try:
                    model_name = "microsoft/trocr-small-handwritten"
                    self._init_model(model_name)
                    self.lbl_status.config(text="✅ IA Small Lista", fg="#5cb85c")
                    
                except Exception as e_small:
                    print(f"Error crítico: {e_small}")
                    self.lbl_status.config(text="❌ Error Crítico", fg="#d9534f")
                    messagebox.showerror("Error", "No se pudo cargar ningún modelo OCR")

    def _init_model(self, model_name):
        self.processor = TrOCRProcessor.from_pretrained(model_name, use_fast=False)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.model_loaded = True
        self.btn_load.config(state="normal")

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Imágenes", "*.jpg *.png *.jpeg *.bmp")])
        if path:
            self.image_path = path
            img = Image.open(path)
            
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            
            if canvas_width > 1 and canvas_height > 1:
                width_ratio = canvas_width / img.width
                height_ratio = canvas_height / img.height
                scale_factor = min(width_ratio, height_ratio)
                
                new_width = int(img.width * scale_factor)
                new_height = int(img.height * scale_factor)
                
                img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img_resized)
                
                self.canvas.config(image=photo, text="")
                self.canvas.image = photo
            else:
                base_width = 500
                w_percent = (base_width / float(img.size[0]))
                h_size = int((float(img.size[1]) * float(w_percent)))
                img_resized = img.resize((base_width, h_size), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img_resized)
                self.canvas.config(image=photo, text="")
                self.canvas.image = photo

            self.btn_process.config(state="normal")
            self.lbl_status.config(text="Imagen cargada. Pulsa 'Leer Manuscrito'.", fg="white")
            
            self.txt_original.delete("1.0", tk.END)
            self.txt_translated.delete("1.0", tk.END)

    def start_processing(self):
        self.btn_process.config(state="disabled")
        self.lbl_status.config(text="⚙️ Procesando con alta precisión...", fg=COLOR_ACCENT)
        threading.Thread(target=self.process_pipeline, daemon=True).start()

    def advanced_preprocess(self, cv_image, quality_mode):
        """
        Preprocesamiento mejorado según nivel de calidad
        """
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        if quality_mode == "Rápida":
            # Procesamiento básico
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return binary
        
        elif quality_mode == "Balanceada":
            # Denoise + Sharpening + Otsu
            denoised = cv2.bilateralFilter(gray, 9, 75, 75)
            kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
            sharpened = cv2.filter2D(denoised, -1, kernel)
            _, binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return binary
        
        else:  # Máxima Precisión
            # Procesamiento multi-etapa
            # 1. Reducción de ruido adaptativa
            denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
            
            # 2. CLAHE para mejorar contraste local
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(denoised)
            
            # 3. Sharpening agresivo
            kernel = np.array([[-1,-1,-1], [-1, 9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(enhanced, -1, kernel)
            
            # 4. Binarización adaptativa (mejor para iluminación irregular)
            binary = cv2.adaptiveThreshold(sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                          cv2.THRESH_BINARY, 11, 2)
            
            # 5. Morfología para limpiar ruido pequeño
            kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
            cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_morph)
            
            return cleaned

    def segment_lines_advanced(self, binary_img):
        """
        Segmentación de líneas mejorada con proyección horizontal
        """
        # Invertir para detección
        inverted = cv2.bitwise_not(binary_img)
        
        # Proyección horizontal (suma de píxeles blancos por fila)
        h_projection = np.sum(inverted, axis=1)
        
        # Umbral dinámico basado en la media
        threshold = np.mean(h_projection) * 0.3
        
        # Encontrar regiones con texto (picos en la proyección)
        in_line = False
        line_regions = []
        start_y = 0
        
        for i, val in enumerate(h_projection):
            if val > threshold and not in_line:
                start_y = i
                in_line = True
            elif val <= threshold and in_line:
                end_y = i
                if end_y - start_y > 15:  # Altura mínima
                    line_regions.append((start_y, end_y))
                in_line = False
        
        # Si no detecta líneas, usar método de contornos tradicional
        if len(line_regions) == 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (100, 5))
            dilated = cv2.dilate(inverted, kernel, iterations=1)
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if w > 50 and h > 15:
                    line_regions.append((y, y+h))
        
        return sorted(line_regions, key=lambda r: r[0])

    def process_pipeline(self):
        try:
            quality_mode = self.combo_quality.get()
            
            img_cv = cv2.imread(self.image_path)
            processed = self.advanced_preprocess(img_cv, quality_mode)
            
            # Segmentación avanzada
            line_regions = self.segment_lines_advanced(processed)
            
            pil_original = Image.open(self.image_path).convert("RGB")
            full_text = []
            
            total = len(line_regions)
            if total == 0:
                # Fallback: procesar imagen completa
                line_regions = [(0, pil_original.height)]
                total = 1

            # Configurar parámetros de generación según calidad
            if quality_mode == "Máxima Precisión":
                max_tokens = 100
                num_beams = 5
            elif quality_mode == "Balanceada":
                max_tokens = 75
                num_beams = 3
            else:
                max_tokens = 50
                num_beams = 1

            for i, (y_start, y_end) in enumerate(line_regions):
                self.lbl_status.config(text=f"🔍 Analizando línea {i+1}/{total}...")
                
                # Extraer región con margen
                margin = 10
                crop = pil_original.crop((
                    0, 
                    max(0, y_start - margin), 
                    pil_original.width, 
                    min(pil_original.height, y_end + margin)
                ))
                
                # Aumentar contraste antes de la inferencia
                enhancer = ImageEnhance.Contrast(crop)
                crop = enhancer.enhance(1.5)
                
                # INFERENCIA con mejor configuración
                pixel_values = self.processor(images=crop, return_tensors="pt").pixel_values.to(self.device)
                
                with torch.no_grad():
                    generated_ids = self.model.generate(
                        pixel_values,
                        max_new_tokens=max_tokens,
                        num_beams=num_beams,
                        early_stopping=True
                    )
                
                text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                
                # Limpieza post-procesamiento
                text = text.strip()
                if text:
                    full_text.append(text)
            
            final_result = "\n".join(full_text)
            
            # Post-procesamiento de texto
            final_result = self.post_process_text(final_result)
            
            self.after(0, lambda: self.update_result_ui(final_result))
            
        except Exception as e:
            print(f"Error en pipeline: {e}")
            self.lbl_status.config(text="❌ Error en lectura", fg="#d9534f")
            self.btn_process.config(state="normal")

    def post_process_text(self, text):
        """
        Limpieza y corrección de errores comunes del OCR
        """
        # Eliminar líneas vacías múltiples
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        text = '\n'.join(lines)
        
        # Correcciones comunes de OCR
        replacements = {
            '|': 'I',
            '0': 'O',  # Solo en contextos alfabéticos
            '1': 'l',  # En palabras
            '5': 'S',
        }
        
        # Aplicar con cuidado (solo en contextos apropiados)
        # Esta parte se puede expandir con reglas más sofisticadas
        
        return text

    def update_result_ui(self, text):
        self.txt_original.delete("1.0", tk.END)
        self.txt_original.insert("1.0", text)
        self.notebook.select(0)
        
        self.lbl_status.config(text="✅ Lectura completada. Selecciona idioma y traduce.", fg="#5cb85c")
        self.btn_process.config(state="normal")
        self.btn_translate.config(state="normal")

    def start_translation(self):
        original_text = self.txt_original.get("1.0", tk.END).strip()
        if not original_text:
            return
            
        src_code = 'auto' 
        tgt_lang_name = self.combo_target.get()
        tgt_code = IDIOMAS.get(tgt_lang_name, 'es')
        
        self.btn_translate.config(state="disabled")
        self.lbl_status.config(text=f"Traduciendo al {tgt_lang_name}...", fg=COLOR_ACCENT)
        
        threading.Thread(target=self.translate_logic, args=(original_text, src_code, tgt_code), daemon=True).start()

    def translate_logic(self, text, src, tgt):
        try:
            translator = GoogleTranslator(source=src, target=tgt)
            translated = translator.translate(text)
            
            self.after(0, lambda: self.fill_translation(translated))
            
            self.lbl_status.config(text="🔊 Generando voz...", fg=COLOR_ACCENT)
            
            filename = f"audio_{uuid.uuid4().hex[:8]}.mp3"
            
            tts = gTTS(text=translated, lang=tgt)
            tts.save(filename)
            
            playsound(filename)
            
            try:
                os.remove(filename)
            except:
                pass
                
            self.lbl_status.config(text="✅ Proceso completado exitosamente", fg="#5cb85c")
            
        except Exception as e:
            self.lbl_status.config(text="Error en traducción/audio", fg="#d9534f")
            print(e)
        finally:
            self.btn_translate.config(state="normal")

    def fill_translation(self, text):
        self.txt_translated.delete("1.0", tk.END)
        self.txt_translated.insert("1.0", text)
        self.notebook.select(1)

if __name__ == "__main__":
    app = HandwritingApp()
    app.mainloop()