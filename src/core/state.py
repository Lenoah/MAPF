"""
Gestion des états du système multi-agents
"""
from typing import List, Tuple, Optional, Set
from dataclasses import dataclass
from .grid import Position
from .agent import Agent


@dataclass(frozen=True)
class State:
    """
    État du système = positions de tous les agents à un instant t
    
    Frozen = immutable = peut être hashé pour visited sets
    """
    positions: Tuple[Position, ...]  # Tuple pour hashabilité
    
    def __init__(self, positions: List[Position]):
        """Note: utilise __setattr__ car dataclass est frozen"""
        object.__setattr__(self, 'positions', tuple(positions))
    
    def __hash__(self):
        return hash(self.positions)
    
    def __eq__(self, other):
        if not isinstance(other, State):
            return False
        return self.positions == other.positions
    
    def __repr__(self):
        return f"State{self.positions}"
    
    def get_position(self, agent_id: int) -> Position:
        """Retourne la position d'un agent spécifique"""
        return self.positions[agent_id]
    
    def num_agents(self) -> int:
        """Nombre d'agents"""
        return len(self.positions)


class Action:
    """
    Action d'un agent.
    L'ordre dans la liste ALL définit la priorité d'exploration :
    Haut > Gauche > Droite > Bas > Attente
    """
    
    UP = (0, -1)     # Priorité 1
    LEFT = (-1, 0)   # Priorité 2
    RIGHT = (1, 0)   # Priorité 3
    DOWN = (0, 1)    # Priorité 4
    WAIT = (0, 0)    # Priorité 5
    
    # Liste ordonnée utilisée par itertools.product dans BFS
    ALL = [UP, LEFT, RIGHT, DOWN, WAIT]
    
    @staticmethod
    def apply(pos: Position, action: Tuple[int, int]) -> Position:
        """Applique une action à une position"""
        dx, dy = action
        return Position(pos.x + dx, pos.y + dy)
    
    @staticmethod
    def to_string(action: Tuple[int, int]) -> str:
        """Convertit une action en string lisible"""
        mapping = {
            (0, -1): "UP",
            (-1, 0): "LEFT",
            (1, 0): "RIGHT",
            (0, 1): "DOWN",
            (0, 0): "WAIT"
        }
        return mapping.get(action, "UNKNOWN")


class Conflict:
    """Représente un conflit entre agents"""
    
    def __init__(self, 
                 agent1_id: int, 
                 agent2_id: int, 
                 timestep: int,
                 conflict_type: str,
                 position: Optional[Position] = None):
        """
        Args:
            agent1_id: ID du premier agent
            agent2_id: ID du second agent
            timestep: Moment du conflit
            conflict_type: 'vertex' ou 'edge'
            position: Position du conflit (pour vertex)
        """
        self.agent1_id = agent1_id
        self.agent2_id = agent2_id
        self.timestep = timestep
        self.conflict_type = conflict_type
        self.position = position
    
    def __repr__(self):
        if self.conflict_type == 'vertex':
            return f"Vertex conflict: agents {self.agent1_id} & {self.agent2_id} at {self.position} (t={self.timestep})"
        else:
            return f"Edge conflict: agents {self.agent1_id} & {self.agent2_id} (t={self.timestep})"


class StateValidator:
    """Valide les états et détecte les conflits"""
    
    @staticmethod
    def has_vertex_conflict(state: State) -> bool:
        """
        Vérifie si deux agents occupent la même position
        """
        positions_set = set(state.positions)
        return len(positions_set) < len(state.positions)
    
    @staticmethod
    def has_edge_conflict(state_t: State, state_t1: State) -> bool:
        """
        Vérifie si deux agents échangent leurs positions
        
        Args:
            state_t: État au temps t
            state_t1: État au temps t+1
        """
        for i in range(state_t.num_agents()):
            for j in range(i + 1, state_t.num_agents()):
                if (state_t.positions[i] == state_t1.positions[j] and
                    state_t.positions[j] == state_t1.positions[i]):
                    return True
        return False
    
    @staticmethod
    def is_valid_transition(state_t: State, state_t1: State) -> bool:
        """
        Vérifie si la transition entre deux états est valide
        (pas de conflits)
        """
        return (not StateValidator.has_vertex_conflict(state_t1) and
                not StateValidator.has_edge_conflict(state_t, state_t1))
    
    @staticmethod
    def find_all_conflicts(paths: List[List[Position]]) -> List[Conflict]:
        """
        Trouve tous les conflits dans un ensemble de chemins
        """
        conflicts = []
        if not paths: return conflicts
        
        max_time = max(len(path) for path in paths)
        
        extended_paths = []
        for path in paths:
            extended = path + [path[-1]] * (max_time - len(path))
            extended_paths.append(extended)
        
        for t in range(max_time):
            positions_at_t = {}
            for agent_id, path in enumerate(extended_paths):
                pos = path[t]
                if pos in positions_at_t:
                    conflict = Conflict(
                        agent1_id=positions_at_t[pos],
                        agent2_id=agent_id,
                        timestep=t,
                        conflict_type='vertex',
                        position=pos
                    )
                    conflicts.append(conflict)
                else:
                    positions_at_t[pos] = agent_id
            
            if t > 0:
                for i in range(len(extended_paths)):
                    for j in range(i + 1, len(extended_paths)):
                        pos_i_prev = extended_paths[i][t-1]
                        pos_i_curr = extended_paths[i][t]
                        pos_j_prev = extended_paths[j][t-1]
                        pos_j_curr = extended_paths[j][t]
                        
                        if pos_i_prev == pos_j_curr and pos_j_prev == pos_i_curr:
                            conflict = Conflict(
                                agent1_id=i,
                                agent2_id=j,
                                timestep=t,
                                conflict_type='edge'
                            )
                            conflicts.append(conflict)
        
        return conflicts