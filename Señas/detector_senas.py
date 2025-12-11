import cv2
import mediapipe as mp
import math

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
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                if dibujar:
                    self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                letra = self.clasificar_letra(hand_landmarks)
        return letra, frame

    def calcular_distancia(self, p1, p2):
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    def dedo_esta_estirado(self, lm, tip_idx, pip_idx, mcp_idx):
        """
        Detecta si un dedo está estirado calculando distancias,
        funciona aunque la mano esté girada (para G y H).
        """
        dist_tip_mcp = self.calcular_distancia(lm[tip_idx], lm[mcp_idx])
        dist_pip_mcp = self.calcular_distancia(lm[pip_idx], lm[mcp_idx])
        # Si la punta está mucho más lejos del nudillo que la articulación media, está estirado
        return dist_tip_mcp > (dist_pip_mcp * 1.3)

    def clasificar_letra(self, landmarks):
        lm = landmarks.landmark
        
        # 1. Analizar DEDOS ESTIRADOS (Independiente de rotación)
        # Índices: Índice(8), Medio(12), Anular(16), Meñique(20)
        # Usamos PIP(6,10,14,18) y MCP(5,9,13,17) para referencia
        dedos = []
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        mcps = [5, 9, 13, 17]

        for tip, pip, mcp in zip(tips, pips, mcps):
            dedos.append(self.dedo_esta_estirado(lm, tip, pip, mcp))

        indice, medio, anular, menique = dedos

        # 2. Análisis del PULGAR
        # Estirado si la punta(4) está lejos del nudillo(2)
        pulgar_estirado = self.calcular_distancia(lm[4], lm[2]) > 0.05
        # Pulgar abierto (hacia afuera)
        pulgar_abierto = abs(lm[4].x - lm[3].x) > 0.04

        # 3. CLASIFICACIÓN AVANZADA
        
        # --- HOLA (Mano Abierta) ---
        if all(dedos) and pulgar_estirado:
            return "HOLA"

        # --- PUÑOS Y VARIANTES (A, E, M, N, S, T) ---
        if not any(dedos): # 4 dedos cerrados
            # S: Pulgar cruza sobre los dedos (frente al medio/anular)
            if lm[4].x > lm[10].x and lm[4].x < lm[18].x: 
                return "S"
            # E: Pulgar doblado pegado a la palma (debajo de los dedos)
            if lm[4].y > lm[5].y: # Punta pulgar abajo del nudillo índice
                return "E"
            # M: Pulgar asoma entre Anular y Meñique (aprox)
            if lm[4].x > lm[14].x and lm[4].x < lm[18].x and lm[4].y < lm[14].y:
                return "M"
            # N: Pulgar asoma entre Medio y Anular
            if lm[4].x > lm[10].x and lm[4].x < lm[14].x and lm[4].y < lm[10].y:
                return "N"
            # T: Pulgar asoma entre Índice y Medio
            if lm[4].x > lm[6].x and lm[4].x < lm[10].x and lm[4].y < lm[6].y:
                return "T"
            # A: Pulgar al costado, arriba
            return "A"

        # --- LETRAS CON 1 DEDO ---
        # D: Índice arriba, resto círculo
        if indice and not medio and not anular and not menique:
            # Verificar si pulgar toca medio (círculo)
            if self.calcular_distancia(lm[4], lm[12]) < 0.05:
                return "D"
            # G: Índice apunta al lado (horizontal) y pulgar paralelo
            # Verificamos si la mano está rotada: Nudillo(5) vs Muñeca(0) en X
            if abs(lm[5].x - lm[0].x) > abs(lm[5].y - lm[0].y): 
                return "G"
            # L: Pulgar estirado en 90 grados
            if pulgar_estirado:
                return "L"
            return "D" # Por defecto si apunta arriba

        # I: Solo Meñique
        if not indice and not medio and not anular and menique:
            if pulgar_estirado: return "Y" # I + Pulgar = Y
            return "I"

        # --- LETRAS CON 2 DEDOS ---
        if indice and medio and not anular and not menique:
            # H: Mano horizontal
            if abs(lm[5].x - lm[0].x) > abs(lm[5].y - lm[0].y):
                return "H"
            # V / U / R / K
            dist_u = self.calcular_distancia(lm[8], lm[12])
            if dist_u < 0.035: # Muy juntos
                if lm[8].x > lm[12].x: # Cruzados (asumiendo mano derecha)
                    return "R"
                return "U"
            else:
                # K: Pulgar metido entre dedos (cerca del nudillo medio)
                if self.calcular_distancia(lm[4], lm[6]) < 0.05:
                    return "K"
                return "V"

        # --- OTRAS ---
        # F: Pulgar e índice se tocan (círculo), resto arriba
        if not indice and medio and anular and menique:
            return "F"
        
        # W: 3 dedos
        if indice and medio and anular and not menique:
            return "W"
            
        # B: 4 dedos
        if indice and medio and anular and menique and not pulgar_estirado:
            return "B"

        # C / O (Mano curva)
        if not anular and not menique: # Solo nos fijamos en la apertura
             dist_apertura = self.calcular_distancia(lm[4], lm[8])
             if 0.03 < dist_apertura < 0.16:
                 if dist_apertura < 0.06: return "O"
                 return "C"

        return "..."