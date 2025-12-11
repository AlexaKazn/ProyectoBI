import socket
import ctypes
import os
import struct

# --- CONFIGURACIÓN ---
HOST = '0.0.0.0'  
PORT = 5000       
SAVE_PATH = "fondo_recibido.jpg" 

def cambiar_fondo_pantalla(image_path):
    path_absoluto = os.path.abspath(image_path)
    print(f"[*] Cambiando fondo a: {path_absoluto}")
    # SPI_SETDESKWALLPAPER = 20
    ctypes.windll.user32.SystemParametersInfoW(20, 0, path_absoluto, 3)

def recibir_archivo():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((HOST, PORT))
    except OSError:
        print(f"Error: Puerto {PORT} ocupado.")
        return

    s.listen(1)
    
    print("\n" + "="*50)
    print(f"   SERVIDOR DE FONDO (ESPERANDO)")
    print("="*50)

    while True:
        try:
            conn, addr = s.accept()
            print(f"\n[+] Conexión desde: {addr[0]}")

            # 1. Recibir tamaño (4 bytes)
            file_size_data = conn.recv(4)
            if not file_size_data:
                conn.close()
                continue
            
            file_size = struct.unpack("I", file_size_data)[0]
            print(f"[*] Recibiendo {file_size} bytes...")

            # 2. Recibir datos
            recibido = 0
            with open(SAVE_PATH, 'wb') as f:
                while recibido < file_size:
                    data = conn.recv(1024)
                    if not data: break
                    f.write(data)
                    recibido += len(data)

            print("[*] Descarga completa.")
            conn.close()
            
            # 3. Cambiar fondo
            cambiar_fondo_pantalla(SAVE_PATH)
            print("[*] ¡Fondo actualizado!")

        except Exception as e:
            print(f"Error en recepción: {e}")
            break

if __name__ == "__main__":
    recibir_archivo()