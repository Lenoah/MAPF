"""
Représentation de la grille (environnement de l'entrepôt)
"""
import numpy as np
from typing import Tuple, List, Set
from dataclasses import dataclass


@dataclass
class Position:
    """Représente une position sur la grille"""
    x: int
    y: int
    
    def __hash__(self):
        return hash((self.x, self.y))
    
    def __eq__(self, other):
        if not isinstance(other, Position):
            return False
        return self.x == other.x and self.y == other.y
    
    def __repr__(self):
        return f"({self.x},{self.y})"
    
    def to_tuple(self) -> Tuple[int, int]:
        return (self.x, self.y)
    
    @staticmethod
    def from_tuple(t: Tuple[int, int]) -> 'Position':
        return Position(t[0], t[1])


class Grid:
    """Grille représentant l'entrepôt"""
    
    def __init__(self, width: int, height: int):
        """
        Initialise une grille vide
        
        Args:
            width: Largeur de la grille
            height: Hauteur de la grille
        """
        self.width = width
        self.height = height
        
        # 0 = libre, 1 = obstacle
        self.obstacles = np.zeros((height, width), dtype=int)
        
    def add_obstacle(self, x: int, y: int):
        """Ajoute un obstacle à la position (x, y)"""
        if self.is_within_bounds(x, y):
            self.obstacles[y, x] = 1
    
    def add_obstacles_block(self, x: int, y: int, width: int, height: int):
        """Ajoute un bloc d'obstacles (étagère)"""
        for i in range(x, x + width):
            for j in range(y, y + height):
                self.add_obstacle(i, j)
    
    def is_within_bounds(self, x: int, y: int) -> bool:
        """Vérifie si la position est dans les limites"""
        return 0 <= x < self.width and 0 <= y < self.height
    
    def is_obstacle(self, x: int, y: int) -> bool:
        """Vérifie si la position est un obstacle"""
        if not self.is_within_bounds(x, y):
            return True
        return self.obstacles[y, x] == 1
    
    def is_free(self, x: int, y: int) -> bool:
        """Vérifie si la position est libre"""
        return self.is_within_bounds(x, y) and not self.is_obstacle(x, y)
    
    def get_neighbors(self, pos: Position) -> List[Position]:
        """
        Retourne les positions voisines valides (4-connecté)
        
        Returns:
            Liste des positions voisines libres
        """
        neighbors = []
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # Haut, Bas, Droite, Gauche
        
        for dx, dy in directions:
            nx, ny = pos.x + dx, pos.y + dy
            if self.is_free(nx, ny):
                neighbors.append(Position(nx, ny))
        
        return neighbors
    
    def get_all_free_positions(self) -> List[Position]:
        """Retourne toutes les positions libres de la grille"""
        positions = []
        for y in range(self.height):
            for x in range(self.width):
                if self.is_free(x, y):
                    positions.append(Position(x, y))
        return positions
    
    def copy(self) -> 'Grid':
        """Crée une copie de la grille"""
        new_grid = Grid(self.width, self.height)
        new_grid.obstacles = self.obstacles.copy()
        return new_grid
    
    def __repr__(self):
        """Représentation textuelle de la grille"""
        result = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                if self.is_obstacle(x, y):
                    row.append('▓')
                else:
                    row.append('.')
            result.append(' '.join(row))
        return '\n'.join(result)