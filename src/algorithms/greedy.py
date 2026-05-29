"""
Greedy Search (Recherche Gloutonne) pour MAPF.

Utilise uniquement l'heuristique h(n) pour guider la recherche.
La file de priorité est triée par h(n) = somme des distances de Manhattan.
L'algorithme choisit toujours le noeud qui SEMBLE le plus proche du but.

Avantage : très rapide, explore peu de noeuds
Inconvénient : NON optimal — peut trouver un chemin sous-optimal car
               il ignore le coût déjà parcouru g(n).

Complexité temporelle : O(b^d) pire cas, mais souvent bien meilleur grâce à h
Complexité spatiale : O(b^d) — similaire à BFS (garde les noeuds en mémoire)
"""
import heapq
from typing import Optional
from .base import BaseAlgorithm
from ..core.agent import Solution
from ..core.state import State


class GreedySearch(BaseAlgorithm):
    """
    Recherche Gloutonne sur l'espace d'états joint.

    Principe : à chaque étape, on développe le noeud avec la plus petite
    valeur heuristique h(n). On ne tient PAS compte du coût g(n) déjà payé.
    C'est comme quelqu'un qui marche toujours vers la direction qui semble
    la plus proche du but, sans considérer le chemin déjà parcouru.
    """

    def __init__(self):
        super().__init__("Greedy Search")

    def _search(self) -> Optional[Solution]:
        """
        Greedy Search : file de priorité ordonnée par h(n) uniquement.

        On utilise un compteur unique pour départager les noeuds ayant
        le même h(n) — cela garantit un ordre stable dans le heap.
        """
        initial_positions = [agent.start for agent in self.agents]
        initial_state = State(initial_positions)
        goal_positions = tuple(agent.goal for agent in self.agents)

        # Compteur unique pour départager les ex-aequo dans le heap
        counter = 0

        # File de priorité : (h(n), compteur, état, historique)
        h_init = self._heuristic(initial_state)
        heap = [(h_init, counter, initial_state, [])]
        visited = {initial_state}

        while heap:
            h_val, _, current_state, path_history = heapq.heappop(heap)
            self.nodes_explored += 1

            # Vérifier si on a atteint le but
            if current_state.positions == goal_positions:
                return self._reconstruct_paths(path_history, initial_positions)

            # Générer les successeurs
            for next_state in self._get_successors(current_state):
                if next_state not in visited:
                    visited.add(next_state)
                    counter += 1
                    h_next = self._heuristic(next_state)
                    heapq.heappush(heap, (h_next, counter, next_state,
                                          path_history + [next_state]))

            # Limite de sécurité
            if self.nodes_explored > self.MAX_NODES:
                return None

        return None
