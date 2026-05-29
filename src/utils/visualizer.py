import pygame
from typing import List, Tuple
from ..core.grid import Grid, Position
from ..core.agent import Solution

# Couleurs
WHITE = (240, 240, 240)
BLACK = (40, 40, 40)
GRAY = (200, 200, 200)
DARK_GRAY = (100, 100, 100)
AGENT_COLORS = [(33, 150, 243), (76, 175, 80), (255, 152, 0), (156, 39, 176), (255, 82, 82)]

class Visualizer:
    def __init__(self, grid: Grid, tile_size: int = 50):
        pygame.init()
        self.grid = grid
        self.tile_size = tile_size
        self.screen = pygame.display.set_mode((grid.width * tile_size, grid.height * tile_size + 60))
        pygame.display.set_caption("MAPF Debug : Trace & Collision Temporelle")
        self.font = pygame.font.SysFont('Arial', 18, bold=True)
        self.clock = pygame.time.Clock()
        self.fps = 2 

    def _draw_grid(self):
        for y in range(self.grid.height):
            for x in range(self.grid.width):
                rect = pygame.Rect(x * self.tile_size, y * self.tile_size, self.tile_size, self.tile_size)
                color = BLACK if self.grid.is_obstacle(x, y) else WHITE
                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, GRAY, rect, 1)

    def _draw_markers(self, agents):
        """Affiche les points de départ (S) et d'arrivée (G)"""
        for i, agent in enumerate(agents):
            color = AGENT_COLORS[i % len(AGENT_COLORS)]
            # Départ (S)
            s_pos = (agent.start.x * self.tile_size + self.tile_size // 2, 
                     agent.start.y * self.tile_size + self.tile_size // 2)
            self._draw_text(f"S{agent.id}", s_pos, color)
            # Arrivée (G)
            g_pos = (agent.goal.x * self.tile_size + self.tile_size // 2, 
                     agent.goal.y * self.tile_size + self.tile_size // 2)
            pygame.draw.circle(self.screen, color, g_pos, self.tile_size // 5, 2)
            self._draw_text(f"G{agent.id}", g_pos, color)

    def _draw_path_history(self, solution: Solution, current_t: int):
        """Laisse la trace des chemins parcourus par chaque agent jusqu'à l'instant t"""
        for i, agent_path in enumerate(solution.paths):
            color = AGENT_COLORS[i % len(AGENT_COLORS)]
            if current_t > 0:
                points = []
                for step in range(current_t + 1):
                    pos = agent_path.get_position_at_time(step)
                    points.append((pos.x * self.tile_size + self.tile_size // 2, 
                                   pos.y * self.tile_size + self.tile_size // 2))
                if len(points) > 1:
                    pygame.draw.lines(self.screen, color, False, points, 3)

    def _draw_agents_at_t(self, solution: Solution, t: int):
        """Dessine les robots et leurs intentions (ghosts)"""
        for i, agent_path in enumerate(solution.paths):
            color = AGENT_COLORS[i % len(AGENT_COLORS)]
            pos = agent_path.get_position_at_time(t)
            center = (pos.x * self.tile_size + self.tile_size // 2, pos.y * self.tile_size + self.tile_size // 2)

            # Ombre pour la position t+1 (intention)
            next_pos = agent_path.get_position_at_time(t + 1)
            if next_pos != pos:
                next_center = (next_pos.x * self.tile_size + self.tile_size // 2, next_pos.y * self.tile_size + self.tile_size // 2)
                pygame.draw.circle(self.screen, (*color, 80), next_center, self.tile_size // 6)

            # Dessin du robot
            pygame.draw.circle(self.screen, color, center, self.tile_size // 2.5)
            pygame.draw.circle(self.screen, WHITE, center, self.tile_size // 2.5, 2) # Contour
            self._draw_text(str(agent_path.agent.id), center, WHITE)

    def _draw_text(self, text, center, color, bg=None):
        surf = self.font.render(text, True, color, bg)
        rect = surf.get_rect(center=center)
        self.screen.blit(surf, rect)

    def run(self, solution: Solution):
        makespan = solution.get_makespan()
        t = 0
        running, paused = True, False

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT: running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE: paused = not paused
                    if event.key == pygame.K_RIGHT: t = min(makespan - 1, t + 1)
                    if event.key == pygame.K_LEFT: t = max(0, t - 1)
                    if event.key == pygame.K_UP: self.fps = min(20, self.fps + 1)
                    if event.key == pygame.K_DOWN: self.fps = max(1, self.fps - 1)

            self.screen.fill(WHITE)
            self._draw_grid()
            self._draw_markers(solution.agents)
            self._draw_path_history(solution, t)
            self._draw_agents_at_t(solution, t)

            # Barre d'état
            status = f"T = {t}/{makespan-1} | Vitesse: {self.fps} FPS | {'PAUSE' if paused else 'LECTURE'}"
            pygame.draw.rect(self.screen, DARK_GRAY, (0, self.grid.height * self.tile_size, self.screen.get_width(), 60))
            self._draw_text(status, (self.screen.get_width() // 2, self.grid.height * self.tile_size + 30), WHITE)

            pygame.display.flip()

            if not paused:
                if t < makespan - 1:
                    t += 1
                    self.clock.tick(self.fps)
                else:
                    pygame.time.wait(2000) # Pause de 2s à la fin avant de reboucler
                    t = 0 
            else:
                self.clock.tick(60)

        pygame.quit()