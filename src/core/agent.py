"""
Représentation d'un agent (robot)
"""
from dataclasses import dataclass
from typing import List, Optional
from .grid import Position


@dataclass
class Agent:
    """Représente un robot dans l'entrepôt"""
    
    id: int
    start: Position
    goal: Position
    
    def __repr__(self):
        return f"Agent{self.id}[{self.start}→{self.goal}]"
    
    def __hash__(self):
        return hash(self.id)


class AgentPath:
    """Représente le chemin d'un agent"""
    
    def __init__(self, agent: Agent, path: List[Position]):
        """
        Args:
            agent: L'agent concerné
            path: Liste ordonnée de positions
        """
        self.agent = agent
        self.path = path
    
    def __len__(self) -> int:
        """Longueur du chemin"""
        return len(self.path)
    
    def get_position_at_time(self, t: int) -> Position:
        """
        Retourne la position de l'agent au temps t
        Si t >= len(path), l'agent reste au goal
        """
        if t < len(self.path):
            return self.path[t]
        else:
            return self.path[-1]  # Reste au but
    
    def is_complete(self) -> bool:
        """Vérifie si le chemin atteint le but"""
        return len(self.path) > 0 and self.path[-1] == self.agent.goal
    
    def cost(self) -> int:
        """Coût du chemin (longueur)"""
        return len(self.path) - 1  # -1 car on compte les moves, pas les positions
    
    def __repr__(self):
        return f"Path[{self.agent.id}]: {len(self.path)} steps"


class Solution:
    """Représente une solution complète pour tous les agents"""
    
    def __init__(self, paths: List[AgentPath]):
        """
        Args:
            paths: Liste des chemins de chaque agent
        """
        self.paths = paths
        self.agents = [p.agent for p in paths]
    
    def get_makespan(self) -> int:
        """
        Makespan = temps jusqu'à ce que tous les agents arrivent
        """
        return max(len(p.path) for p in self.paths)
    
    def get_total_cost(self) -> int:
        """Somme des coûts de tous les chemins"""
        return sum(p.cost() for p in self.paths)
    
    def is_valid(self) -> bool:
        """Vérifie si tous les agents atteignent leur but"""
        return all(p.is_complete() for p in self.paths)
    
    def get_path_for_agent(self, agent_id: int) -> Optional[AgentPath]:
        """Retourne le chemin d'un agent spécifique"""
        for path in self.paths:
            if path.agent.id == agent_id:
                return path
        return None
    
    def __repr__(self):
        valid = "✓" if self.is_valid() else "✗"
        return f"Solution {valid}: {len(self.agents)} agents, makespan={self.get_makespan()}"