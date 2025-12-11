import pygame
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# --- CONFIGURACIÓN DE PANTALLA Y DISEÑO ---
BLOCK_SIZE = 30
COLS = 10
ROWS = 20
BOARD_WIDTH = COLS * BLOCK_SIZE
BOARD_HEIGHT = ROWS * BLOCK_SIZE
PANEL_WIDTH = 220  # Espacio para el panel lateral
SCREEN_WIDTH = BOARD_WIDTH + PANEL_WIDTH
SCREEN_HEIGHT = BOARD_HEIGHT
FPS = 999 
EPISODES = 600

# --- PALETA DE COLORES PROFESIONAL ---
# Formato: (R, G, B)
THEME = {
    "background": (43, 43, 43),      # Gris oscuro elegante
    "panel_bg": (30, 30, 30),        # Panel lateral más oscuro
    "grid": (60, 60, 60),            # Líneas sutiles
    "text": (220, 220, 220),         # Texto blanco humo
    "highlight": (100, 200, 255),    # Azul claro para énfasis
    "pieces": [
        (43, 43, 43),     # 0: Vacío (mismo que fondo)
        (76, 175, 80),    # 1: I - Verde Material Design
        (255, 193, 7),    # 2: O - Amber/Amarillo
        (156, 39, 176),   # 3: T - Púrpura intenso
    ]
}

# --- FORMAS (Simplificadas para aprendizaje rápido) ---
SHAPES = [
    [[1, 1, 1, 1]],         # I
    [[1, 1], [1, 1]],       # O
    [[1, 1, 1], [0, 1, 0]], # T
]

class Tetris:
    def __init__(self):
        self.board = np.zeros((ROWS, COLS), dtype=int)
        self.score = 0
        self.game_over = False
        self.bag = list(range(len(SHAPES)))
        random.shuffle(self.bag)
        self.current_piece = self.new_piece()

    def new_piece(self):
        if not self.bag:
            self.bag = list(range(len(SHAPES)))
            random.shuffle(self.bag)
        shape_idx = self.bag.pop()
        return SHAPES[shape_idx], shape_idx + 1

    def check_collision(self, board, shape, offset):
        off_x, off_y = offset
        for cy, row in enumerate(shape):
            for cx, val in enumerate(row):
                if val:
                    try:
                        if board[cy + off_y][cx + off_x] > 0: return True
                    except IndexError: return True
        return False

    def get_valid_moves(self):
        moves = {} 
        original_shape, color_idx = self.current_piece
        curr_shape = original_shape
        
        for rot in range(4):
            width = len(curr_shape[0])
            for x in range(COLS - width + 1):
                board_copy = self.board.copy()
                y = 0
                while not self.check_collision(board_copy, curr_shape, (x, y + 1)):
                    y += 1
                
                self.place_piece(board_copy, curr_shape, (x, y), color_idx)
                cleared, new_board = self.clear_lines(board_copy)
                moves[(x, rot)] = (new_board, cleared, self.game_over_check(new_board))
            curr_shape = [list(row) for row in zip(*curr_shape[::-1])]
        return moves

    def place_piece(self, board, shape, offset, color_idx):
        off_x, off_y = offset
        for cy, row in enumerate(shape):
            for cx, val in enumerate(row):
                if val:
                    if 0 <= cy + off_y < ROWS and 0 <= cx + off_x < COLS:
                        board[cy + off_y][cx + off_x] = color_idx

    def clear_lines(self, board):
        lines_cleared = 0
        new_board = np.zeros_like(board)
        r = ROWS - 1
        for y in range(ROWS - 1, -1, -1):
            if np.all(board[y] > 0):
                lines_cleared += 1
            else:
                new_board[r] = board[y]
                r -= 1
        return lines_cleared, new_board

    def game_over_check(self, board):
        return np.any(board[0] > 0)

    def step(self, action_state, cleared_lines, done):
        self.board = action_state
        # Recompensa alta para motivar
        score_add = (1 + (cleared_lines ** 3) * 100)
        self.score += score_add
        self.game_over = done
        self.current_piece = self.new_piece()
        return score_add, done

# --- CEREBRO IA ---
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(4, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

def get_board_features(board):
    heights = []
    for x in range(COLS):
        h = 0
        for y in range(ROWS):
            if board[y][x] > 0:
                h = ROWS - y
                break
        heights.append(h)
    
    aggregate_height = sum(heights)
    bumpiness = sum(abs(heights[i] - heights[i+1]) for i in range(len(heights)-1))
    holes = 0
    for x in range(COLS):
        block_found = False
        for y in range(ROWS):
            if board[y][x] > 0: block_found = True
            elif block_found and board[y][x] == 0: holes += 1
            
    return np.array([0, holes, bumpiness, aggregate_height], dtype=np.float32)

# --- SISTEMA DE RENDERIZADO PROFESIONAL ---
def draw_dashboard(screen, font, title_font, score, episode, epsilon, high_score):
    # 1. Fondo del Panel
    panel_rect = pygame.Rect(BOARD_WIDTH, 0, PANEL_WIDTH, SCREEN_HEIGHT)
    pygame.draw.rect(screen, THEME["panel_bg"], panel_rect)
    pygame.draw.line(screen, THEME["grid"], (BOARD_WIDTH, 0), (BOARD_WIDTH, SCREEN_HEIGHT), 2)

    # 2. Textos
    x_pad = BOARD_WIDTH + 20
    
    # Título
    title = title_font.render("AI TETRIS", True, THEME["highlight"])
    screen.blit(title, (x_pad, 30))
    
    # Función auxiliar para dibujar stats
    def draw_stat(label, value, y_pos, color=THEME["text"]):
        lbl = font.render(label, True, (150, 150, 150))
        val = font.render(str(value), True, color)
        screen.blit(lbl, (x_pad, y_pos))
        screen.blit(val, (x_pad, y_pos + 25))

    draw_stat("EPISODIO", f"{episode}/{EPISODES}", 100)
    draw_stat("PUNTAJE ACTUAL", f"{score:.0f}", 170)
    draw_stat("MEJOR PUNTAJE", f"{high_score:.0f}", 240, color=THEME["highlight"])
    
    # Barra de Epsilon (Exploración)
    lbl_eps = font.render("EXPLORACIÓN (IA)", True, (150, 150, 150))
    screen.blit(lbl_eps, (x_pad, 320))
    
    # Dibujar barra de progreso de epsilon
    bar_width = 160
    bar_height = 10
    fill_width = int(bar_width * epsilon)
    pygame.draw.rect(screen, (50,50,50), (x_pad, 350, bar_width, bar_height)) # Fondo barra
    pygame.draw.rect(screen, (255, 100, 100), (x_pad, 350, fill_width, bar_height)) # Relleno

def draw_game_board(screen, board):
    # 1. Dibujar Rejilla (Grid)
    for x in range(0, BOARD_WIDTH, BLOCK_SIZE):
        pygame.draw.line(screen, THEME["grid"], (x, 0), (x, SCREEN_HEIGHT), 1)
    for y in range(0, SCREEN_HEIGHT, BLOCK_SIZE):
        pygame.draw.line(screen, THEME["grid"], (0, y), (BOARD_WIDTH, y), 1)

    # 2. Dibujar Bloques
    for y in range(ROWS):
        for x in range(COLS):
            color_idx = board[y][x]
            if color_idx > 0:
                color = THEME["pieces"][color_idx]
                rect = (x*BLOCK_SIZE, y*BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE)
                
                # Relleno base
                pygame.draw.rect(screen, color, rect)
                
                # Borde sutil para efecto "Losa"
                pygame.draw.rect(screen, (30,30,30), rect, 1) # Borde oscuro
                
                # Brillo interior (opcional, detalle pro)
                inner_rect = (x*BLOCK_SIZE + 4, y*BLOCK_SIZE + 4, BLOCK_SIZE - 8, BLOCK_SIZE - 8)
                pygame.draw.rect(screen, (255, 255, 255, 50), inner_rect, 1) # Usando mezcla alpha si fuera surface, pero aqui solo linea

def train():
    env = Tetris()
    model = DQN()
    optimizer = optim.Adam(model.parameters(), lr=0.002)
    criterion = nn.MSELoss()
    scores = []
    high_score = 0
    
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Neural Tetris - Training Dashboard")
    clock = pygame.time.Clock()
    
    # Fuentes
    font_ui = pygame.font.SysFont('calibri', 20)
    font_title = pygame.font.SysFont('impact', 30)

    print(f"Iniciando entrenamiento visual...")
    
    try:
        for episode in range(EPISODES):
            env = Tetris()
            total_score = 0
            
            while not env.game_over:
                # Renderizado "Inteligente": Mostrar cada 5 episodios para velocidad
                render_game = (episode % 5 == 0)

                if render_game:
                    clock.tick(FPS)
                    screen.fill(THEME["background"])
                    
                    draw_game_board(screen, env.board)
                    epsilon_val = max(0.01, 1.0 - episode / 80)
                    draw_dashboard(screen, font_ui, font_title, total_score, episode, epsilon_val, high_score)
                    
                    pygame.display.flip()
                    
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            pygame.quit()
                            return scores

                # --- LÓGICA IA ---
                next_states = env.get_valid_moves()
                if not next_states: break
                
                best_score_val = -float('inf')
                best_move = None
                best_state_tensor = None
                
                epsilon = max(0.01, 1.0 - episode / 80)
                
                if random.random() < epsilon:
                    chosen_key = random.choice(list(next_states.keys()))
                    board_state, cleared, done = next_states[chosen_key]
                    best_move = (board_state, cleared, done)
                    features = get_board_features(board_state)
                    features[0] = cleared
                    best_state_tensor = torch.tensor(features).unsqueeze(0)
                else:
                    for move, (board_state, cleared, done) in next_states.items():
                        features = get_board_features(board_state)
                        features[0] = cleared
                        feat_tensor = torch.tensor(features).unsqueeze(0)
                        with torch.no_grad():
                            q_value = model(feat_tensor)
                        if q_value.item() > best_score_val:
                            best_score_val = q_value.item()
                            best_move = (board_state, cleared, done)
                            best_state_tensor = feat_tensor
                
                if best_move is None: break

                state_board, cleared, done = best_move
                reward, done = env.step(state_board, cleared, done)
                total_score += reward
                
                # Entrenamiento
                pred = model(best_state_tensor)
                target = torch.tensor([[reward]], dtype=torch.float32)
                loss = criterion(pred, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            scores.append(total_score)
            if total_score > high_score: high_score = total_score
            
            if episode % 10 == 0:
                print(f"Episodio {episode}/{EPISODES} | Score: {total_score:.0f} | High: {high_score:.0f}")

    except KeyboardInterrupt:
        print("\nEntrenamiento finalizado por usuario.")
    
    pygame.quit()
    return scores

if __name__ == "__main__":
    scores = train()
    if len(scores) > 0:
        plt.style.use('dark_background') # Gráfica modo oscuro
        plt.figure(figsize=(10, 5))
        window_size = 10 
        smoothed = np.convolve(scores, np.ones(window_size)/window_size, mode='valid')
        plt.plot(scores, color='#00BCD4', alpha=0.3, label='Puntaje')
        plt.plot(smoothed, color='#E91E63', linewidth=2, label='Aprendizaje')
        plt.title("Rendimiento de la Red Neuronal")
        plt.xlabel("Episodios")
        plt.ylabel("Puntaje")
        plt.legend()
        plt.grid(True, color='#333333', linestyle='--')
        plt.show()