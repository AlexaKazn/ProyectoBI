import pygame
import random
import numpy as np
import sys

# --- CONFIGURACIÓN ---
ANCHO_VENTANA = 640
ALTO_VENTANA = 480
TAMANO_CELDA = 20
VELOCIDAD = 40  # FPS (Auméntalo para entrenar más rápido)

# COLORES
BLANCO = (255, 255, 255)
NEGRO = (15, 23, 42)
ROJO = (239, 68, 68)
VERDE = (34, 197, 94)
AZUL = (56, 189, 248)
GRIS = (51, 65, 85)

# DIRECCIONES
ARRIBA = 0
ABAJO = 1
IZQUIERDA = 2
DERECHA = 3

class SnakeGame:
    def __init__(self):
        self.w = ANCHO_VENTANA
        self.h = ALTO_VENTANA
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption("Snake AI - Q-Learning")
        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        # Estado inicial
        self.direction = DERECHA
        self.head = [self.w/2, self.h/2]
        self.snake = [self.head, 
                      [self.head[0]-TAMANO_CELDA, self.head[1]],
                      [self.head[0]-(2*TAMANO_CELDA), self.head[1]]]
        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0

    def _place_food(self):
        x = random.randint(0, (self.w-TAMANO_CELDA)//TAMANO_CELDA)*TAMANO_CELDA
        y = random.randint(0, (self.h-TAMANO_CELDA)//TAMANO_CELDA)*TAMANO_CELDA
        self.food = [x, y]
        if self.food in self.snake:
            self._place_food()

    def play_step(self, action):
        self.frame_iteration += 1
        
        # 1. Moverse
        self._move(action)
        self.snake.insert(0, list(self.head))
        
        # 2. Comprobar si juego terminó
        reward = -0.1 # Pequeño castigo por paso (incentiva rapidez)
        game_over = False
        
        # Choque o bucle infinito
        if self.is_collision() or self.frame_iteration > 100*len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score

        # 3. Comprobar comida
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            # Recompensa por acercarse (Shaping)
            # Calculamos distancia antes y después (simplificado aquí)
            self.snake.pop()
        
        return reward, game_over, self.score

    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        # Paredes
        if pt[0] > self.w - TAMANO_CELDA or pt[0] < 0 or pt[1] > self.h - TAMANO_CELDA or pt[1] < 0:
            return True
        # A sí misma
        if pt in self.snake[1:]:
            return True
        return False

    def _move(self, action):
        # action: [0: ARRIBA, 1: ABAJO, 2: IZQ, 3: DER]
        # Nota: La IA decide dirección absoluta en este ejemplo simple
        
        clock_wise = [ARRIBA, DERECHA, ABAJO, IZQUIERDA]
        
        x = self.head[0]
        y = self.head[1]

        if action == ARRIBA:
            y -= TAMANO_CELDA
        elif action == DERECHA:
            x += TAMANO_CELDA
        elif action == ABAJO:
            y += TAMANO_CELDA
        elif action == IZQUIERDA:
            x -= TAMANO_CELDA

        self.head = [x, y]

    def render(self, generation, epsilon):
        self.display.fill(NEGRO)

        for pt in self.snake:
            pygame.draw.rect(self.display, AZUL, pygame.Rect(pt[0], pt[1], TAMANO_CELDA, TAMANO_CELDA))
            pygame.draw.rect(self.display, (0, 100, 255), pygame.Rect(pt[0]+4, pt[1]+4, 12, 12))

        pygame.draw.rect(self.display, ROJO, pygame.Rect(self.food[0], self.food[1], TAMANO_CELDA, TAMANO_CELDA))

        font = pygame.font.SysFont('arial', 20)
        text = font.render(f"Puntaje: {self.score} | Gen: {generation} | Eps: {epsilon:.2f}", True, BLANCO)
        self.display.blit(text, [10, 10])
        pygame.display.flip()

# --- CEREBRO IA (Q-LEARNING) ---

class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0.5 # Randomness
        self.gamma = 0.9   # Discount rate
        self.lr = 0.1      # Learning rate
        self.q_table = {}  # Memoria

    def get_state(self, game):
        head = game.snake[0]
        
        # Puntos alrededor para chequear colisiones
        point_l = [head[0] - TAMANO_CELDA, head[1]]
        point_r = [head[0] + TAMANO_CELDA, head[1]]
        point_u = [head[0], head[1] - TAMANO_CELDA]
        point_d = [head[0], head[1] + TAMANO_CELDA]
        
        # Direcciones
        dir_l = game.direction == IZQUIERDA
        dir_r = game.direction == DERECHA
        dir_u = game.direction == ARRIBA
        dir_d = game.direction == ABAJO

        # Estado: [PeligroArr, PeligroAbj, PeligroIzq, PeligroDer, ComidaArr, ComidaAbj, ComidaIzq, ComidaDer]
        # Convertimos booleanos a 0 o 1
        state = [
            # Peligro (Paredes o cuerpo)
            int(game.is_collision(point_u)),
            int(game.is_collision(point_d)),
            int(game.is_collision(point_l)),
            int(game.is_collision(point_r)),
            
            # Comida
            int(game.food[1] < game.head[1]), # Comida Arriba
            int(game.food[1] > game.head[1]), # Comida Abajo
            int(game.food[0] < game.head[0]), # Comida Izquierda
            int(game.food[0] > game.head[0])  # Comida Derecha
        ]
        
        # Convertimos la lista a string para usarla como clave en el diccionario (Hashable)
        return "".join(map(str, state))

    def get_action(self, state):
        self.epsilon = max(0.01, 0.995 * self.epsilon) # Decaimiento de exploración
        
        # Exploración
        if random.random() < self.epsilon:
            return random.randint(0, 3)
        
        # Explotación
        if state not in self.q_table:
            self.q_table[state] = [0, 0, 0, 0]
            
        return np.argmax(self.q_table[state])

    def train(self, state, action, reward, next_state, done):
        if state not in self.q_table:
            self.q_table[state] = [0, 0, 0, 0]
        if next_state not in self.q_table:
            self.q_table[next_state] = [0, 0, 0, 0]

        q_predict = self.q_table[state][action]
        
        if done:
            q_target = reward
        else:
            q_target = reward + self.gamma * np.max(self.q_table[next_state])
            
        # Actualizar tabla Q (Ecuación de Bellman)
        self.q_table[state][action] += self.lr * (q_target - q_predict)


# --- BUCLE PRINCIPAL ---

def train():
    pygame.init()
    agent = Agent()
    game = SnakeGame()
    
    record = 0
    
    print("Iniciando entrenamiento... Presiona Ctrl+C en la terminal para salir.")

    while True:
        # Eventos Pygame (para cerrar ventana)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        # 1. Obtener estado actual
        state_old = agent.get_state(game)

        # 2. Decidir acción
        final_move = agent.get_action(state_old)

        # 3. Realizar movimiento y obtener resultado
        reward, done, score = game.play_step(final_move)
        
        # 4. Obtener nuevo estado
        state_new = agent.get_state(game)

        # 5. Entrenar (Short memory)
        agent.train(state_old, final_move, reward, state_new, done)

        # Renderizar juego
        game.render(agent.n_games, agent.epsilon)
        game.clock.tick(VELOCIDAD) # Controlar velocidad del juego

        if done:
            game.reset()
            agent.n_games += 1
            agent.epsilon = max(0.01, agent.epsilon * 0.995) # Reducir exploración al morir
            
            if score > record:
                record = score
                # print(f"Nuevo Record: {record}")

            # print(f'Juego: {agent.n_games}, Puntaje: {score}, Record: {record}')

if __name__ == '__main__':
    train()