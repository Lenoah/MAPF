"""
Classe de base abstraite pour tous les algorithmes de recherche MAPF.

Fournit les méthodes communes : génération de successeurs, reconstruction
de chemins, calcul d'heuristique, et mesure de performance (temps, mémoire, noeuds).
"""
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Tuple
from itertools import product
import time
import tracemalloc
from ..core.grid import Grid, Position
from ..core.agent import Agent, Solution, AgentPath
from ..core.state import State, Action, StateValidator


class SearchResult:
    """Résultat d'une recherche avec statistiques complètes pour comparaison"""

    def __init__(self,
                 solution: Optional[Solution],
                 success: bool,
                 stats: Dict[str, Any]):
        self.solution = solution
        self.success = success
        self.stats = stats

    def __repr__(self):
        status = "SUCCESS" if self.success else "FAILED"
        if self.success:
            return f"{status}: makespan={self.solution.get_makespan()}, time={self.stats.get('time', 0):.3f}s"
        else:
            return f"{status}: {self.stats.get('reason', 'Unknown')}"


class BaseAlgorithm(ABC):
    """
    Classe de base pour tous les algorithmes de recherche MAPF.

    Utilise le patron Template Method : solve() orchestre l'exécution,
    _search() est implémentée par chaque algorithme concret.

    Méthodes communes disponibles pour les sous-classes :
    - _get_successors() : génère les états suivants valides
    - _generate_joint_actions() : produit cartésien des actions
    - _reconstruct_paths() : reconstruit les chemins individuels
    - _heuristic() : distance de Manhattan totale (admissible)
    - _manhattan_distance() : distance entre deux positions
    """

    # Limite de sécurité pour éviter les boucles infinies
    MAX_NODES = 100000

    def __init__(self, name: str):
        self.name = name
        self.grid = None
        self.agents = None

        # Statistiques de performance
        self.nodes_explored = 0
        self.time_elapsed = 0.0
        self.memory_peak = 0  # Pic mémoire en octets

    def solve(self,
              grid: Grid,
              agents: List[Agent],
              verbose: bool = False) -> SearchResult:
        """
        Point d'entrée principal — orchestre la recherche et mesure les performances.

        Démarre le suivi mémoire via tracemalloc, lance _search(),
        puis compile toutes les statistiques dans un SearchResult.
        """
        self.grid = grid
        self.agents = agents
        self.nodes_explored = 0
        self.memory_peak = 0

        if verbose:
            print(f"\n{'='*50}")
            print(f"Algorithme: {self.name}")
            print(f"{'='*50}")
            print(f"Grille: {grid.width}x{grid.height}")
            print(f"Agents: {len(agents)}")
            for agent in agents:
                print(f"  - {agent}")

        # Démarrer le suivi mémoire
        tracemalloc.start()
        start_time = time.time()

        try:
            # Appel de la méthode abstraite (Template Method)
            solution = self._search()

            self.time_elapsed = time.time() - start_time
            # Récupérer le pic mémoire utilisé par l'algorithme
            _, self.memory_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            if solution is None:
                if verbose:
                    print(f"\nAucune solution trouvee")
                    print(f"Noeuds explores: {self.nodes_explored}")
                    print(f"Temps: {self.time_elapsed:.3f}s")
                    print(f"Memoire pic: {self.memory_peak / 1024:.1f} Ko")

                return SearchResult(
                    solution=None,
                    success=False,
                    stats={
                        'algorithm': self.name,
                        'nodes_explored': self.nodes_explored,
                        'time': self.time_elapsed,
                        'memory_peak_kb': self.memory_peak / 1024,
                        'reason': 'Aucune solution trouvee'
                    }
                )

            # Solution trouvée
            if verbose:
                print(f"\nSolution trouvee!")
                print(f"Makespan: {solution.get_makespan()}")
                print(f"Cout total: {solution.get_total_cost()}")
                print(f"Noeuds explores: {self.nodes_explored}")
                print(f"Temps: {self.time_elapsed:.3f}s")
                print(f"Memoire pic: {self.memory_peak / 1024:.1f} Ko")

            return SearchResult(
                solution=solution,
                success=True,
                stats={
                    'algorithm': self.name,
                    'nodes_explored': self.nodes_explored,
                    'time': self.time_elapsed,
                    'makespan': solution.get_makespan(),
                    'total_cost': solution.get_total_cost(),
                    'memory_peak_kb': self.memory_peak / 1024,
                }
            )

        except Exception as e:
            self.time_elapsed = time.time() - start_time
            try:
                _, self.memory_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            except Exception:
                pass

            if verbose:
                print(f"\nErreur: {str(e)}")

            return SearchResult(
                solution=None,
                success=False,
                stats={
                    'algorithm': self.name,
                    'nodes_explored': self.nodes_explored,
                    'time': self.time_elapsed,
                    'memory_peak_kb': self.memory_peak / 1024,
                    'reason': f'Erreur: {str(e)}'
                }
            )

    @abstractmethod
    def _search(self) -> Optional[Solution]:
        """Méthode abstraite — chaque algorithme l'implémente différemment"""
        pass

    # ==================== Méthodes communes ====================

    def _get_successors(self, state: State) -> List[State]:
        """
        Génère tous les états successeurs valides depuis un état donné.

        Pour n agents, on calcule le produit cartésien de 5 actions possibles
        (HAUT, GAUCHE, DROITE, BAS, ATTENDRE) = 5^n combinaisons.
        On filtre celles qui sortent de la grille, heurtent un obstacle,
        ou provoquent un conflit entre agents (vertex ou edge).
        """
        successors = []
        action_combinations = self._generate_joint_actions(state.num_agents())

        for joint_action in action_combinations:
            new_positions = []
            valid = True

            for i, action in enumerate(joint_action):
                current_pos = state.get_position(i)
                new_pos = Action.apply(current_pos, action)

                # Vérifier que la nouvelle position est libre et dans la grille
                if not self.grid.is_free(new_pos.x, new_pos.y):
                    valid = False
                    break

                new_positions.append(new_pos)

            if valid:
                new_state = State(new_positions)
                # Vérifier l'absence de conflits (vertex et edge)
                if StateValidator.is_valid_transition(state, new_state):
                    successors.append(new_state)

        return successors

    def _generate_joint_actions(self, n_agents: int) -> List[Tuple]:
        """
        Produit cartésien des actions pour n agents.
        Retourne 5^n combinaisons (chaque agent a 5 actions possibles).
        """
        return list(product(Action.ALL, repeat=n_agents))

    def _reconstruct_paths(self,
                          path_history: List[State],
                          initial_positions: List[Position]) -> Solution:
        """
        Reconstruit les chemins individuels de chaque agent à partir
        de l'historique des états joints (séquence d'états parcourus).
        """
        all_states = [State(initial_positions)] + path_history

        paths = []
        for agent_idx in range(len(self.agents)):
            agent_path = [state.get_position(agent_idx) for state in all_states]
            paths.append(agent_path)

        return self._create_solution(paths)

    def _heuristic(self, state: State) -> int:
        """
        Heuristique admissible : somme des distances de Manhattan
        de chaque agent vers son objectif.

        Admissible car chaque agent doit parcourir au minimum sa
        distance de Manhattan, et la somme sous-estime le coût réel
        (elle ignore les conflits entre agents).
        """
        total = 0
        for i, agent in enumerate(self.agents):
            pos = state.get_position(i)
            total += self._manhattan_distance(pos, agent.goal)
        return total

    @staticmethod
    def _manhattan_distance(a: Position, b: Position) -> int:
        """Distance de Manhattan entre deux positions"""
        return abs(a.x - b.x) + abs(a.y - b.y)

    def _create_solution(self, paths: List[List]) -> Solution:
        """Crée un objet Solution à partir de chemins bruts (listes de Position)"""
        agent_paths = []
        for i, path in enumerate(paths):
            agent_path = AgentPath(self.agents[i], path)
            agent_paths.append(agent_path)
        return Solution(agent_paths)

    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques de la dernière recherche"""
        return {
            'algorithm': self.name,
            'nodes_explored': self.nodes_explored,
            'time': self.time_elapsed,
            'memory_peak_kb': self.memory_peak / 1024,
        }
