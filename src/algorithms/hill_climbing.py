"""
Hill Climbing Search (Escalade) pour MAPF.

Recherche locale qui choisit à chaque étape le MEILLEUR successeur uniquement.
Contrairement à Greedy Search qui garde tous les noeuds en mémoire,
Hill Climbing ne garde qu'un seul noeud courant et avance toujours vers
le voisin avec le meilleur h(n).

Avantage : très peu de mémoire (O(b) seulement pour les voisins immédiats)
Inconvénient : peut rester bloqué sur un plateau ou un minimum local.

Pour contourner les blocages, on utilise :
- Mouvements latéraux : accepter un voisin avec h(n) égal (plateaux)
- Redémarrages aléatoires : si on est bloqué, repartir d'un état aléatoire

Complexité temporelle : O(d * b) par tentative (linéaire en profondeur)
Complexité spatiale : O(b) — ne garde que les voisins du noeud courant
Non optimal : très dépendant du point de départ et de la topologie.
"""
import random
from typing import Optional
from .base import BaseAlgorithm
from ..core.agent import Solution
from ..core.state import State


class HillClimbingSearch(BaseAlgorithm):
    """
    Hill Climbing avec mouvements latéraux et redémarrages.

    Principe : on se déplace toujours vers le voisin qui a la plus petite
    valeur heuristique. Si aucun voisin n'est meilleur (minimum local),
    on accepte des mouvements latéraux (même h). Si même les mouvements
    latéraux ne progressent plus, on redémarre depuis une position aléatoire.
    """

    # Nombre maximal de mouvements latéraux consécutifs (plateaux)
    MAX_LATERAL_MOVES = 50
    # Nombre maximal de redémarrages aléatoires
    MAX_RESTARTS = 10

    def __init__(self):
        super().__init__("Hill Climbing Search")

    def _search(self) -> Optional[Solution]:
        """
        Hill Climbing avec redémarrages aléatoires.

        À chaque tentative, on part de l'état initial (ou d'un état
        aléatoire après un redémarrage) et on grimpe en suivant le
        meilleur voisin. Si on atteint un plateau, on accepte des
        mouvements latéraux pendant un nombre limité d'étapes.
        """
        initial_positions = [agent.start for agent in self.agents]
        goal_positions = tuple(agent.goal for agent in self.agents)

        # Tentative depuis l'état initial, puis redémarrages si nécessaire
        for restart in range(self.MAX_RESTARTS + 1):
            result = self._hill_climb_attempt(
                initial_positions, goal_positions, restart == 0
            )
            if result is not None:
                return result

            # Limite de sécurité globale
            if self.nodes_explored > self.MAX_NODES:
                return None

        return None

    def _hill_climb_attempt(self, initial_positions, goal_positions,
                            is_first_attempt: bool) -> Optional[Solution]:
        """
        Une tentative de Hill Climbing.

        Si is_first_attempt est True, on part de l'état initial.
        Sinon, on randomise les premières étapes pour diversifier.
        """
        current_state = State(initial_positions)
        current_h = self._heuristic(current_state)
        path_history = []
        visited = {current_state}
        lateral_count = 0

        # Limite de profondeur par tentative pour éviter les boucles
        max_depth = self.MAX_NODES // (self.MAX_RESTARTS + 1)

        for step in range(max_depth):
            self.nodes_explored += 1

            # Vérifier si on a atteint le but
            if current_state.positions == goal_positions:
                return self._reconstruct_paths(path_history, initial_positions)

            # Récupérer tous les successeurs valides
            successors = self._get_successors(current_state)

            if not successors:
                return None  # Impasse, pas de voisin valide

            # Filtrer les successeurs déjà visités
            unvisited = [s for s in successors if s not in visited]

            if not unvisited:
                # Tous les voisins sont visités — autoriser les revisites
                # pour sortir d'une impasse (prendre le meilleur global)
                unvisited = successors

            # Trier par heuristique et prendre le meilleur
            best_state = min(unvisited, key=lambda s: self._heuristic(s))
            best_h = self._heuristic(best_state)

            if best_h < current_h:
                # Amélioration : on monte (on descend le h en fait)
                lateral_count = 0
            elif best_h == current_h:
                # Plateau : mouvement latéral accepté si pas trop
                lateral_count += 1
                if lateral_count > self.MAX_LATERAL_MOVES:
                    return None  # Plateau trop long, on abandonne cette tentative
            else:
                # Minimum local : aucun voisin n'est meilleur
                # Si ce n'est pas la première tentative, on ajoute du bruit
                if not is_first_attempt:
                    # Choisir un successeur aléatoire pour diversifier
                    best_state = random.choice(unvisited)
                    best_h = self._heuristic(best_state)
                    lateral_count += 1
                    if lateral_count > self.MAX_LATERAL_MOVES:
                        return None
                else:
                    return None  # Minimum local, on abandonne

            # Avancer vers le meilleur voisin
            visited.add(best_state)
            path_history.append(best_state)
            current_state = best_state
            current_h = best_h

            # Limite globale
            if self.nodes_explored > self.MAX_NODES:
                return None

        return None
