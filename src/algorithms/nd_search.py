"""
Recherche Non-Déterministe (Non-Deterministic Search) pour MAPF.

Utilise une pile (DFS) avec mélange aléatoire des successeurs.
Le non-déterminisme simule un choix arbitraire parmi les actions possibles,
ce qui donne un résultat différent à chaque exécution.

Complexité temporelle : O(b^d) dans le pire cas
Complexité spatiale : O(b*d) — meilleure que BFS car DFS ne garde qu'une branche
Non optimal : le premier chemin trouvé n'est pas forcément le plus court.
"""
import random
from typing import Optional
from .base import BaseAlgorithm
from ..core.agent import Solution
from ..core.state import State


class NDSearch(BaseAlgorithm):
    """
    Recherche Non-Déterministe sur l'espace d'états joint.

    Principe : comme un DFS mais on mélange les successeurs aléatoirement
    avant de les empiler. Cela simule un oracle non-déterministe qui
    "devine" le bon chemin. En pratique, les résultats varient à chaque run.
    """

    def __init__(self):
        super().__init__("Non-Deterministic Search")

    def _search(self) -> Optional[Solution]:
        """
        Recherche DFS non-déterministe : pile + shuffle des successeurs.

        La pile (LIFO) favorise l'exploration en profondeur.
        Le shuffle introduit le non-déterminisme dans l'ordre d'exploration.
        """
        initial_positions = [agent.start for agent in self.agents]
        initial_state = State(initial_positions)
        goal_positions = tuple(agent.goal for agent in self.agents)

        # Pile pour DFS — (état, historique)
        stack = [(initial_state, [])]
        visited = {initial_state}

        while stack:
            current_state, path_history = stack.pop()
            self.nodes_explored += 1

            # Vérifier si on a atteint le but
            if current_state.positions == goal_positions:
                return self._reconstruct_paths(path_history, initial_positions)

            # Générer les successeurs et les mélanger aléatoirement
            successors = self._get_successors(current_state)
            random.shuffle(successors)

            for next_state in successors:
                if next_state not in visited:
                    visited.add(next_state)
                    stack.append((next_state, path_history + [next_state]))

            # Limite de sécurité
            if self.nodes_explored > self.MAX_NODES:
                return None

        return None
