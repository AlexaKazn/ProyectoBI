import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageOps
import cv2
import threading
import os
import time
import queue
import sys
import mediapipe as mp
import math

# --- Configuración Visual (Tema Oscuro Moderno) ---
COLOR_BG_MAIN = "#121212"       # Fondo general
COLOR_BG_PANEL = "#1E1E1E"      # Paneles laterales/Header
COLOR_TEXT_PRIMARY = "#FFFFFF"  # Texto blanco
COLOR_TEXT_SECONDARY = "#B0B0B0" # Texto gris claro
COLOR_ACCENT = "#BB86FC"        # Púrpura suave (Resultados)
COLOR_ACCENT_2 = "#03DAC6"      # Turquesa (Estados)
COLOR_BORDER = "#333333"

FONT_HEADER = ("Segoe UI", 22, "bold")
FONT_SUBHEADER = ("Segoe UI", 12, "bold")
FONT_BODY = ("Segoe UI", 10)
FONT_BIG_LETTER = ("Segoe UI", 48, "bold") 

# --- LÓGICA DE DETECCIÓN MEJORADA (Integrada) ---
class DetectorSenas:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

    def procesar(self, frame, dibujar=True):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        
        letra = "..." 
        frame_procesado = frame
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                if dibujar:
                    self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                letra = self.clasificar_letra(hand_landmarks)
        
        return letra, frame

    def calcular_distancia(self, p1, p2):
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    def obtener_dedos_levantados(self, lm):
        """
        Devuelve una lista [Indice, Medio, Anular, Meñique] con booleanos.
        True si el dedo está levantado.
        """
        dedos = []
        # Tips (puntas) e ids de articulaciones inferiores (PIPs)
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]

        # Verificar si la punta está por encima de la articulación media
        # Nota: En coordenadas de imagen, "arriba" es menor valor Y.
        for tip, pip in zip(tips, pips):
            dedos.append(lm[tip].y < lm[pip].y)
        
        return dedos

    def clasificar_letra(self, landmarks):
        lm = landmarks.landmark
        
        # 1. Obtener estado de los dedos (Indice, Medio, Anular, Meñique)
        dedos = self.obtener_dedos_levantados(lm)
        indice, medio, anular, menique = dedos
        
        # 2. Lógica del Pulgar
        # Pulgar extendido (hacia un lado): Punta(4) lejos del nudillo índice(5) en X o Y
        # Nota: Ajustado para mano derecha principalmente, pero funcional general.
        dist_pulgar_indice = self.calcular_distancia(lm[4], lm[5])
        pulgar_fuera = dist_pulgar_indice > 0.05
        
        # --- REGLAS DE CLASIFICACIÓN ---

        # 1. PUÑO CERRADO (A, E, M, N, S, T)
        if not any(dedos): 
            # S: Pulgar cruza sobre los dedos (delante de los nudillos)
            if lm[4].x > lm[6].x and lm[4].x < lm[18].x: 
                 return "S"
            
            # A: Pulgar pegado al costado, no cruza.
            # Verificamos si el pulgar está vertical (y punta < y base)
            if lm[4].y < lm[2].y: 
                return "A"
            
            # E: Pulgar doblado (punta abajo o muy cerca de la palma)
            # Comparar punta pulgar(4) con nudillo indice(5) en eje Y
            if lm[4].y > lm[5].y:
                return "E"

            # M: Pulgar asoma entre Anular y Meñique
            if lm[13].y < lm[4].y < lm[17].y: # Simplificado
                return "M"
            
            # N: Pulgar asoma entre Medio y Anular
            if lm[9].y < lm[4].y < lm[13].y:
                return "N"

            return "A" # Default puño

        # 2. MANO ABIERTA
        if all(dedos) and pulgar_fuera:
            return "HOLA"
        
        if all(dedos) and not pulgar_fuera:
            return "B" # Palma abierta con pulgar metido suele ser B

        # 3. UN DEDO (D, I, L, X)
        # D: Solo Índice
        if indice and not medio and not anular and not menique:
            # Si el pulgar toca el dedo medio, es D más clara
            if self.calcular_distancia(lm[4], lm[11]) < 0.05:
                return "D"
            # L: Índice y Pulgar (L shape)
            if pulgar_fuera:
                return "L"
            return "D"
        
        # I: Solo Meñique
        if not indice and not medio and not anular and menique:
            if pulgar_fuera:
                return "Y" # Meñique + Pulgar = Y
            return "I"

        # 4. DOS DEDOS (U, V, R, W, K)
        if indice and medio and not anular and not menique:
            # Distancia entre indice y medio
            dist_uv = self.calcular_distancia(lm[8], lm[12])
            
            # R: Dedos cruzados (difícil de ver en 2D plano, usamos distancia muy corta)
            if lm[8].x > lm[12].x: # Cruce simple (mano derecha)
                 return "R"

            if dist_uv < 0.04:
                return "U"
            
            # K: Pulgar metido entre los dedos (visto de frente parece V con pulgar en medio)
            if self.calcular_distancia(lm[4], lm[6]) < 0.05:
                return "K"

            return "V"

        # 5. TRES DEDOS (W, F)
        if indice and medio and anular and not menique:
            return "W"
        
        # F: Indice y pulgar se tocan (círculo), resto arriba
        if not indice and medio and anular and menique:
             dist_ok = self.calcular_distancia(lm[4], lm[8])
             if dist_ok < 0.05:
                 return "F"

        # 6. OTRAS (C, O) - Curvas
        # Detectar C requiere ver la curvatura de todos los dedos, simplificamos con distancia puntas
        if not anular and not menique: # A veces el sistema detecta dedos 'abajo' aunque hagan C
            dist_apertura = self.calcular_distancia(lm[4], lm[8])
            if 0.04 < dist_apertura < 0.14:
                if dist_apertura < 0.065:
                    return "O"
                return "C"

        return "..."

# --- CONTROLADOR DE LA APP ---
class GestureController:
    """
    Controlador robusto: Carga todo en segundo plano para no congelar la ventana.
    Ahora usa la clase DetectorSenas definida en este mismo archivo.
    """
    def __init__(self, app_queue):
        self.app_queue = app_queue
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._background_process, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)

    def _background_process(self):
        try:
            self.app_queue.put(("status", "Cargando IA..."))
            # Instanciamos la clase local
            detector = DetectorSenas()
        except Exception as e:
            self.app_queue.put(("error", f"Error IA: {e}"))
            return

        self.app_queue.put(("status", "Conectando cámara..."))
        cap = None
        
        # Intentar backend rápido primero
        try:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        except:
            pass

        if not cap or not cap.isOpened():
            cap = cv2.VideoCapture(0)
        
        if not cap or not cap.isOpened():
            self.app_queue.put(("error", "No se detectó cámara."))
            return

        self.app_queue.put(("ready", "Listo"))

        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            
            try:
                letra, frame_procesado = detector.procesar(frame, dibujar=True)
                self.app_queue.put(("gesture", letra))
                self.app_queue.put(("video_frame", frame_procesado))
            except Exception as e:
                print(f"Error procesando: {e}")
            
            time.sleep(0.01)

        cap.release()

class SignRecognitionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Intérprete de Señas IA")
        self.geometry("1100x700")
        self.config(bg=COLOR_BG_MAIN)
        self.minsize(900, 600)

        self.app_queue = queue.Queue()
        self.gesture_control = GestureController(self.app_queue)
        
        self._setup_styles()
        self._setup_ui()
        
        self.gesture_control.start()
        self.process_queue()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def _setup_styles(self):
        self.style = ttk.Style(self)
        self.style.theme_use("clam")
        
        # Configurar colores base
        self.style.configure(".", background=COLOR_BG_MAIN, foreground=COLOR_TEXT_PRIMARY, borderwidth=0)
        
        # Estilos específicos
        self.style.configure("Panel.TFrame", background=COLOR_BG_PANEL)
        self.style.configure("Header.TLabel", font=FONT_HEADER, background=COLOR_BG_PANEL, foreground=COLOR_TEXT_PRIMARY)
        self.style.configure("SubHeader.TLabel", font=FONT_SUBHEADER, background=COLOR_BG_PANEL, foreground=COLOR_ACCENT)
        self.style.configure("Body.TLabel", font=FONT_BODY, background=COLOR_BG_PANEL, foreground=COLOR_TEXT_SECONDARY)
        self.style.configure("Status.TLabel", font=FONT_BODY, background=COLOR_BG_PANEL, foreground=COLOR_ACCENT_2)
        
        self.style.configure("BigLetter.TLabel", font=FONT_BIG_LETTER, background=COLOR_BG_MAIN, foreground=COLOR_ACCENT)

    def _setup_ui(self):
        # --- HEADER ---
        header = ttk.Frame(self, style="Panel.TFrame", padding=(20, 15))
        header.pack(fill=tk.X, side=tk.TOP)
        
        ttk.Label(header, text="Traductor de Lenguaje de Señas", style="Header.TLabel").pack(side=tk.LEFT)

        # --- CONTENEDOR PRINCIPAL ---
        main_container = tk.Frame(self, bg=COLOR_BG_MAIN)
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # IMPORTANTE: Definimos la Barra Lateral PRIMERO para que 'pack' reserve su espacio a la derecha.
        # Si ponemos el video primero (con expand=True), se comería todo el espacio.

        # --- BARRA LATERAL (Derecha) ---
        sidebar = ttk.Frame(main_container, style="Panel.TFrame", padding=20, width=320)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=(20, 0))
        sidebar.pack_propagate(False) # Forzar ancho fijo para que no colapse

        # Sección: Resultado
        ttk.Label(sidebar, text="TRADUCCIÓN EN VIVO", style="SubHeader.TLabel").pack(anchor="w", pady=(0, 15))
        
        # Tarjeta de Letra (Fondo oscuro dentro del panel)
        self.letter_card = tk.Frame(sidebar, bg=COLOR_BG_MAIN, padx=10, pady=10)
        self.letter_card.pack(fill=tk.X, pady=(0, 10))
        
        self.lbl_letra = ttk.Label(self.letter_card, text="--", style="BigLetter.TLabel", anchor="center")
        self.lbl_letra.pack(pady=10)

        self.lbl_status = ttk.Label(sidebar, text="Cargando...", style="Status.TLabel", anchor="center")
        self.lbl_status.pack(fill=tk.X, pady=(0, 20))

        # Línea divisoria
        tk.Frame(sidebar, bg=COLOR_BORDER, height=1).pack(fill=tk.X, pady=10)

        # Sección: Instrucciones
        ttk.Label(sidebar, text="GUÍA DE USO", style="SubHeader.TLabel").pack(anchor="w", pady=(10, 10))
        
        info_text = (
            "1. Asegura buena luz.\n"
            "2. Muestra tu mano derecha.\n"
            "3. Mantén la mano estable.\n\n"
            "LETRAS SOPORTADAS:\n"
            "• Vocales: A, E, I, O, U\n"
            "• Consonantes: B, C, D, F, G\n"
            "  H, K, L, M, N, R, S, T, V, W, X, Y\n"
            "• Saludo: Mano abierta (HOLA)"
        )
        ttk.Label(sidebar, text=info_text, style="Body.TLabel", justify=tk.LEFT).pack(anchor="w")

        
        # --- ÁREA DE VIDEO (Izquierda) ---
        # Definida al final para que ocupe "el resto" del espacio disponible
        video_frame = tk.Frame(main_container, bg="black", bd=2, relief="flat")
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Etiqueta de video (centrada)
        self.video_label = tk.Label(video_frame, bg="black", text="Iniciando sistema...", fg="gray", font=("Segoe UI", 16))
        self.video_label.pack(expand=True, fill=tk.BOTH)

    def process_queue(self):
        try:
            while True:
                msg = self.app_queue.get_nowait()
                type_ = msg[0]
                data = msg[1]

                if type_ == "video_frame":
                    # Ajustar imagen al tamaño del frame de video
                    w = self.video_label.winfo_width()
                    h = self.video_label.winfo_height()
                    # Evitar errores si la ventana está minimizada o muy pequeña
                    if w < 10 or h < 10: 
                        # Si no hay tamaño válido, saltamos este frame para no romper la UI
                        continue
                    
                    # Mantener aspect ratio sin deformar
                    img = Image.fromarray(cv2.cvtColor(data, cv2.COLOR_BGR2RGB))
                    img = ImageOps.contain(img, (w, h), Image.Resampling.LANCZOS)
                    imgtk = ImageTk.PhotoImage(image=img)
                    
                    self.video_label.config(image=imgtk, text="")
                    self.video_label.image = imgtk
                
                elif type_ == "gesture":
                    # Actualizar letra
                    if data == "..." or data == "":
                        self.lbl_letra.config(text="--", foreground=COLOR_TEXT_SECONDARY)
                        self.lbl_status.config(text="Esperando mano...", foreground=COLOR_TEXT_SECONDARY)
                    else:
                        self.lbl_letra.config(text=data, foreground=COLOR_ACCENT)
                        texto_status = "Detectado" if len(data) == 1 else "Gesto"
                        self.lbl_status.config(text=texto_status, foreground=COLOR_ACCENT_2)
                
                elif type_ == "status" or type_ == "ready":
                    self.lbl_status.config(text=data)
                    if type_ == "status":
                        self.video_label.config(text=data)

                elif type_ == "error":
                    messagebox.showerror("Error del Sistema", data)

        except queue.Empty:
            pass
        
        self.after(15, self.process_queue)

    def on_closing(self):
        self.gesture_control.stop()
        self.destroy()

if __name__ == "__main__":
    app = SignRecognitionApp()
    app.mainloop()