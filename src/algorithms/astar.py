"""
A* (Estimated Extended Uniform Cost + Branch & Bound + Suppression) pour MAPF.

A* combine trois concepts fondamentaux :
1. Uniform Cost Search étendu : exploration par coût croissant g(n)
2. Branch & Bound : élagage des branches dont f(n) dépasse la meilleure solution connue
3. Suppression (closed set) : ne jamais ré-explorer un état déjà développé

La fonction d'évaluation est f(n) = g(n) + h(n) où :
- g(n) = coût réel du chemin depuis l'état initial (nombre d'étapes)
- h(n) = heuristique admissible (somme des distances de Manhattan)

Propriété clé : si h est admissible (ne surestime jamais), A* est OPTIMAL
et COMPLET. Il trouve toujours le chemin le plus court.

Complexité temporelle : O(b^d) pire cas, mais h réduit drastiquement l'exploration
Complexité spatiale : O(b^d) — garde tous les noeuds en mémoire (open + closed)
"""
import heapq
from typing import Optional, Dict
from .base import BaseAlgorithm
from ..core.agent import Solution
from ..core.state import State
from ..core.grid import Position


class AStar(BaseAlgorithm):
    """
    A* sur l'espace d'états joint.

    Principe : on maintient deux structures :
    - Open list (file de priorité) : noeuds à explorer, triés par f(n)
    - Closed set (ensemble) : noeuds déjà développés (Suppression)

    À chaque itération, on développe le noeud avec le plus petit f(n).
    Si f(n) >= meilleure solution connue, on élague (Branch & Bound).
    Si un noeud est dans le closed set, on le saute (Suppression).
    """

    def __init__(self):
        super().__init__("A* (Branch & Bound + Suppression)")

    def _search(self) -> Optional[Solution]:
        """
        Algorithme A* complet.

        Le heap stocke (f, compteur, g, état, historique).
        On utilise g_scores pour mémoriser le meilleur g connu pour chaque état
        (permet de mettre à jour si on trouve un chemin plus court).
        """
        initial_positions = [agent.start for agent in self.agents]
        initial_state = State(initial_positions)
        goal_positions = tuple(agent.goal for agent in self.agents)

        # g(n) = coût depuis le départ, h(n) = heuristique
        g_init = 0
        h_init = self._heuristic(initial_state)
        f_init = g_init + h_init

        # Compteur unique pour départager les ex-aequo
        counter = 0

        # Open list : file de priorité (f, compteur, g, état, historique)
        open_list = [(f_init, counter, g_init, initial_state, [])]

        # Closed set : états déjà complètement développés (Suppression)
        closed_set = set()

        # g_scores : meilleur coût g connu pour atteindre chaque état
        # Sert au Branch & Bound — si on trouve un chemin plus court, on met à jour
        g_scores: Dict[State, int] = {initial_state: 0}

        # Borne supérieure pour le Branch & Bound (initialement infini)
        best_f = float('inf')

        while open_list:
            f_val, _, g_val, current_state, path_history = heapq.heappop(open_list)
            self.nodes_explored += 1

            # Branch & Bound : élaguer si f dépasse la borne
            if f_val > best_f:
                continue

            # Suppression : si l'état est déjà dans le closed set, on le saute
            if current_state in closed_set:
                continue

            # Marquer comme développé
            closed_set.add(current_state)

            # Vérifier si on a atteint le but
            if current_state.positions == goal_positions:
                # Mettre à jour la borne du Branch & Bound
                best_f = f_val
                return self._reconstruct_paths(path_history, initial_positions)

            # Générer les successeurs
            for next_state in self._get_successors(current_state):
                # Suppression : ne pas ré-explorer les états fermés
                if next_state in closed_set:
                    continue

                # Coût du successeur : g + 1 (chaque pas coûte 1)
                new_g = g_val + 1
                new_h = self._heuristic(next_state)
                new_f = new_g + new_h

                # Branch & Bound : élaguer si f dépasse la borne
                if new_f > best_f:
                    continue

                # Vérifier si on a trouvé un meilleur chemin vers cet état
                if next_state not in g_scores or new_g < g_scores[next_state]:
                    g_scores[next_state] = new_g
                    counter += 1
                    heapq.heappush(open_list, (new_f, counter, new_g,
                                               next_state,
                                               path_history + [next_state]))

            # Limite de sécurité
            if self.nodes_explored > self.MAX_NODES:
                return None

        # Open list vide = pas de solution
        return None
