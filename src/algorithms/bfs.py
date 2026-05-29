"""
BFS (Breadth-First Search) pour MAPF.

Recherche en largeur sur l'espace d'états joint.
Garantit de trouver la solution optimale en nombre d'étapes (makespan minimal)
car elle explore tous les états à profondeur d avant d+1.

Complexité temporelle : O(b^d) où b = facteur de branchement (5^n agents), d = profondeur
Complexité spatiale : O(b^d) — stocke tous les noeuds dans la file et le visited set
"""
from collections import deque
from typing import Optional
from .base import BaseAlgorithm
from ..core.agent import Solution
from ..core.state import State


class BFS(BaseAlgorithm):
    """
    BFS sur l'espace d'états joint.

    Principe : on explore les états niveau par niveau (FIFO).
    Le premier état but trouvé est forcément le plus proche en nombre d'étapes.
    Optimal en makespan mais très coûteux en mémoire (garde tout en file).
    """

    def __init__(self):
        super().__init__("BFS (Breadth-First Search)")

    def _search(self) -> Optional[Solution]:
        """
        Recherche BFS : utilise une file FIFO.

        Chaque élément de la file contient (état_courant, historique_des_états).
        On marque les états visités pour ne pas les ré-explorer.
        """
        # État initial : chaque agent est à sa position de départ
        initial_positions = [agent.start for agent in self.agents]
        initial_state = State(initial_positions)

        # Condition d'arrêt : tous les agents à leur destination
        goal_positions = tuple(agent.goal for agent in self.agents)

        # File FIFO — l'élément est (état, historique)
        queue = deque([(initial_state, [])])

        # Ensemble des états déjà visités pour éviter les cycles
        visited = {initial_state}

        while queue:
            current_state, path_history = queue.popleft()
            self.nodes_explored += 1

            # Vérifier si on a atteint le but
            if current_state.positions == goal_positions:
                return self._reconstruct_paths(path_history, initial_positions)

            # Générer et ajouter les successeurs non visités
            for next_state in self._get_successors(current_state):
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, path_history + [next_state]))

            # Limite de sécurité
            if self.nodes_explored > self.MAX_NODES:
                return None

        # File vide = pas de solution
        return None
