import cv2
import mediapipe as mp
import socket
import speech_recognition as sr
import os
import struct
import threading
import time
import tkinter as tk
from tkinter import filedialog

# --- CONFIGURACIÓN ---
SERVER_IP = '26.254.114.220'  # <--- ¡VERIFICA TU IP!
PORT = 5000

# --- ESTADOS GLOBALES ---
ruta_imagen_actual = "imagen_a_enviar.jpg"
imagen_thumbnail = None
ultimo_envio = 0
cooldown_envio = 4 #  tiempo 
lock_envio = threading.Lock()

lock_voz = threading.Lock()
escuchando_ahora = False 

# Logs visuales
lista_mensajes = [] 
DURACION_MENSAJE = 3

# UI - Quité los emojis para que no salga"
botones = {
    "imagen": {"x": 20, "y": 20, "w": 200, "h": 50, "texto": "[ ELEGIR FOTO ]", "hover": False},
    "voz":    {"x": 240, "y": 20, "w": 200, "h": 50, "texto": "[ VOZ  ]", "hover": False}
}

# ================= LÓGICA DE DEDOS (MEDIAPIPE) =================
def contar_dedos(hand_landmarks):
    # IDs de las puntas de los dedos: 4(Pulgar), 8(Indice), 12, 16, 20
    # IDs de los nudillos inferiores: 3, 6, 10, 14, 18
    dedos = []
    
    # Pulgar (Lógica diferente: eje X)
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        dedos.append(1) # Abierto
    else:
        dedos.append(0) # Cerrado

    # Otros 4 dedos (Lógica eje Y: punta más arriba que nudillo)
    # Nota: En OpenCV Y=0 es arriba, por eso usamos "menor que" (<) para decir "más arriba"
    for tip_id in [8, 12, 16, 20]:
        pip_id = tip_id - 2 
        if hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[pip_id].y:
            dedos.append(1)
        else:
            dedos.append(0)
            
    return sum(dedos)

# ================= RED Y ARCHIVOS =================
def log_visual(texto, tipo="info"):
    colores = {"info": (255,255,255), "exito": (0,255,0), "error": (0,0,255), "alerta": (0,255,255)}
    lista_mensajes.insert(0, {"txt": texto, "color": colores.get(tipo, (255,255,255)), "time": time.time()})
    if len(lista_mensajes) > 5: lista_mensajes.pop()
    print(f"[{tipo}] {texto}")

def cargar_miniatura(ruta):
    global imagen_thumbnail
    if not os.path.exists(ruta): return
    try:
        img = cv2.imread(ruta)
        if img is not None:
            imagen_thumbnail = cv2.resize(img, (160, 120))
            log_visual(f"Foto: {os.path.basename(ruta)}", "info")
    except: pass

def seleccionar_imagen_tk():
    global ruta_imagen_actual
    root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
    ruta = filedialog.askopenfilename(filetypes=[("Imágenes", "*.jpg *.png")])
    root.destroy()
    if ruta:
        ruta_imagen_actual = ruta
        cargar_miniatura(ruta)

def enviar_imagen_red(modo):
    """
    modo 'F': Fondo de Pantalla
    modo 'G': Solo Guardar
    """
    global ultimo_envio
    if time.time() - ultimo_envio < cooldown_envio: return

    with lock_envio:
        if not os.path.exists(ruta_imagen_actual):
            log_visual("!NO HAY FOTO!", "error")
            return

        tipo_txt = "FONDO" if modo == 'F' else "ARCHIVO"
        log_visual(f"Enviando como {tipo_txt}...", "alerta")
        
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(3)
            s.connect((SERVER_IP, PORT))
            
            # 1. Enviar MODO (1 byte)
            s.send(modo.encode('utf-8'))

            # 2. Enviar TAMAÑO
            file_size = os.path.getsize(ruta_imagen_actual)
            s.send(struct.pack("I", file_size))

            # 3. Enviar DATOS
            with open(ruta_imagen_actual, 'rb') as f:
                while True:
                    data = f.read(4096)
                    if not data: break
                    s.send(data)
            
            log_visual("!ENVIO EXITOSO!", "exito")
            s.close()
            ultimo_envio = time.time()
        except Exception as e:
            log_visual(f"Error Red: {e}", "error")

# ================= VOZ =================
def apagar_escucha_timer():
    global escuchando_ahora
    with lock_voz: escuchando_ahora = False
    log_visual("Voz desactivada", "info")

def hilo_escucha_voz():
    global escuchando_ahora
    r = sr.Recognizer()
    mic = sr.Microphone()
    with mic as source:
        r.adjust_for_ambient_noise(source)
        while True:
            with lock_voz: activo = escuchando_ahora
            if not activo:
                time.sleep(0.1); continue

            try:
                audio = r.listen(source, timeout=4, phrase_time_limit=3)
                texto = r.recognize_google(audio, language="es-ES").lower()
                
                # COMANDOS DE FONDO
                if any(w in texto for w in ["fondo", "pantalla", "wallpaper", "pónmela"]):
                    log_visual(f"Voz (Fondo): {texto}", "exito")
                    with lock_voz: escuchando_ahora = False
                    enviar_imagen_red('F')
                
                # COMANDOS DE SOLO GUARDAR
                elif any(w in texto for w in ["transferir", "guardar", "archivo", "enviar"]):
                    log_visual(f"Voz (Archivo): {texto}", "exito")
                    with lock_voz: escuchando_ahora = False
                    enviar_imagen_red('G')
                    
                else:
                    log_visual(f": {texto}", "alerta")
            except: 
                pass # Silencio o error

# ================= MOUSE =================
def mouse_handler(event, x, y, flags, param):
    global escuchando_ahora
    if event == cv2.EVENT_MOUSEMOVE:
        for k, btn in botones.items():
            btn['hover'] = (btn['x'] < x < btn['x']+btn['w'] and btn['y'] < y < btn['y']+btn['h'])

    if event == cv2.EVENT_LBUTTONDOWN:
        if botones['imagen']['hover']: threading.Thread(target=seleccionar_imagen_tk).start()
        elif botones['voz']['hover']:
            with lock_voz:
                if not escuchando_ahora:
                    escuchando_ahora = True
                    log_visual("Escuchando...", "alerta")
                    threading.Timer(5.0, apagar_escucha_timer).start()

# ================= MAIN =================
def main():
    threading.Thread(target=hilo_escucha_voz, daemon=True).start()
    cargar_miniatura(ruta_imagen_actual)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(min_detection_confidence=0.7, max_num_hands=1)
    
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280); cap.set(4, 720) # Resolución HD
    
    cv2.namedWindow("Sistema"); cv2.setMouseCallback("Sistema", mouse_handler)
    log_visual("Sistema Iniciado", "info")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (800, 600)) # Tamaño ventana
        overlay = frame.copy()

        # 1. GESTOS
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        
        if res.multi_hand_landmarks:
            for hand in res.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                
                # Contar dedos
                num_dedos = contar_dedos(hand)
                
                # LÓGICA DE PUÑO (0 o 1 dedo) -> GUARDAR
                if num_dedos <= 1: 
                    cv2.putText(frame, "DETECTADO: PUNO (GUARDAR)", (20, 550), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                    enviar_imagen_red('G') # 'G' = Guardar
                
                # LÓGICA DE MANO ABIERTA (5 dedos) -> FONDO
                elif num_dedos == 5:
                    cv2.putText(frame, "DETECTADO: MANO (FONDO)", (20, 550), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                    enviar_imagen_red('F') # 'F' = Fondo

        # 2. UI Y LOGS
        cv2.rectangle(overlay, (10, 400), (300, 580), (0,0,0), -1) # Fondo logs
        y_log = 570
        for msg in list(lista_mensajes):
            if time.time() - msg['time'] < DURACION_MENSAJE:
                cv2.putText(overlay, msg['txt'], (15, y_log), cv2.FONT_HERSHEY_SIMPLEX, 0.5, msg['color'], 1)
                y_log -= 20
            else: lista_mensajes.remove(msg)

        # Botones
        for k, btn in botones.items():
            c = (180,180,180) if btn['hover'] else (100,100,100)
            if k == 'voz':
                with lock_voz: 
                    if escuchando_ahora: c = (0,200,0); btn['texto'] = "ESCUCHANDO..."
                    else: btn['texto'] = "[ ACT. VOZ ]"
            
            cv2.rectangle(overlay, (btn['x'], btn['y']), (btn['x']+btn['w'], btn['y']+btn['h']), c, -1)
            cv2.putText(overlay, btn['texto'], (btn['x']+20, btn['y']+35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        # Miniatura
        if imagen_thumbnail is not None:
            th, tw, _ = imagen_thumbnail.shape
            bx, by = botones['imagen']['x'], botones['imagen']['y'] + 60
            cv2.rectangle(overlay, (bx-5, by-5), (bx+tw+5, by+th+5), (255,255,255), -1)
            frame[by:by+th, bx:bx+tw] = imagen_thumbnail

        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.imshow("Sistema", frame)
        if cv2.waitKey(1) == ord('q'): break

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()