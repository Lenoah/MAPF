"""
Interface graphique complète pour le projet MAPF.

Permet de :
- Configurer la grille (taille, obstacles) visuellement
- Placer les agents (départ et arrivée) à la souris
- Choisir l'algorithme et lancer la résolution
- Visualiser l'animation de la solution
- Enregistrer les résultats de chaque algorithme
- Comparer tous les algorithmes via un tableau de bord

Contrôles :
- Clic gauche sur la grille : placer/retirer des obstacles ou des agents
- Boutons du panneau latéral : changer de mode, lancer les algorithmes, comparer
"""
import pygame
import sys
import time
from typing import List, Dict, Optional, Tuple

from ..core.grid import Grid, Position
from ..core.agent import Agent, Solution
from ..algorithms.bfs import BFS
from ..algorithms.nd_search import NDSearch
from ..algorithms.greedy import GreedySearch
from ..algorithms.hill_climbing import HillClimbingSearch
from ..algorithms.astar import AStar
from ..algorithms.base import SearchResult


# ==================== Constantes de couleurs ====================
BLANC = (255, 255, 255)
NOIR = (30, 30, 30)
GRIS_CLAIR = (220, 220, 220)
GRIS = (180, 180, 180)
GRIS_FONCE = (100, 100, 100)
BLEU = (33, 150, 243)
BLEU_FONCE = (21, 101, 163)
VERT = (76, 175, 80)
VERT_FONCE = (56, 130, 58)
ORANGE = (255, 152, 0)
VIOLET = (156, 39, 176)
ROUGE = (229, 57, 53)
ROUGE_CLAIR = (255, 120, 120)
JAUNE = (255, 235, 59)
CYAN = (0, 188, 212)
FOND_PANNEAU = (245, 245, 250)
FOND_BOUTON = (66, 133, 244)
FOND_BOUTON_HOVER = (48, 107, 200)
FOND_BOUTON_DISABLED = (189, 189, 189)
TEXTE_BOUTON = (255, 255, 255)

# Couleurs des agents (jusqu'à 5 agents)
COULEURS_AGENTS = [BLEU, VERT, ORANGE, VIOLET, ROUGE]


class Bouton:
    """Bouton cliquable avec texte, couleur et état hover/disabled"""

    def __init__(self, x: int, y: int, w: int, h: int, texte: str,
                 couleur=FOND_BOUTON, couleur_hover=FOND_BOUTON_HOVER):
        self.rect = pygame.Rect(x, y, w, h)
        self.texte = texte
        self.couleur = couleur
        self.couleur_hover = couleur_hover
        self.actif = True  # Si False, le bouton est grisé
        self.survol = False

    def dessiner(self, surface, font):
        """Dessine le bouton sur la surface donnée"""
        if not self.actif:
            couleur = FOND_BOUTON_DISABLED
        elif self.survol:
            couleur = self.couleur_hover
        else:
            couleur = self.couleur

        pygame.draw.rect(surface, couleur, self.rect, border_radius=6)
        pygame.draw.rect(surface, GRIS_FONCE, self.rect, 1, border_radius=6)

        texte_surf = font.render(self.texte, True, TEXTE_BOUTON)
        texte_rect = texte_surf.get_rect(center=self.rect.center)
        surface.blit(texte_surf, texte_rect)

    def contient(self, pos) -> bool:
        """Vérifie si la position de la souris est sur le bouton"""
        return self.rect.collidepoint(pos) and self.actif

    def mettre_a_jour_survol(self, pos_souris):
        """Met à jour l'état de survol"""
        self.survol = self.rect.collidepoint(pos_souris) and self.actif


class GUI:
    """
    Interface graphique principale du projet MAPF.

    Architecture : la fenêtre est divisée en deux zones :
    - Zone grille (gauche) : affiche la grille, les obstacles, les agents
    - Panneau latéral (droite) : boutons de contrôle et informations

    États de l'application :
    - MODE_OBSTACLE : clic pour placer/retirer des obstacles
    - MODE_DEPART : clic pour placer le point de départ d'un agent
    - MODE_ARRIVEE : clic pour placer le point d'arrivée d'un agent
    - MODE_ANIMATION : lecture de la solution trouvée
    - MODE_COMPARAISON : affichage du tableau comparatif
    """

    # Modes d'interaction
    MODE_OBSTACLE = "obstacles"
    MODE_DEPART = "depart"
    MODE_ARRIVEE = "arrivee"
    MODE_ANIMATION = "animation"
    MODE_COMPARAISON = "comparaison"

    # Taille minimale des cellules
    TAILLE_CELLULE = 50
    # Largeur du panneau latéral
    LARGEUR_PANNEAU = 340

    def __init__(self):
        pygame.init()

        # Paramètres par défaut de la grille
        self.largeur_grille = 12
        self.hauteur_grille = 10
        self.grid = Grid(self.largeur_grille, self.hauteur_grille)

        # Agents configurés par l'utilisateur
        self.agents: List[Agent] = []
        self.agent_departs: List[Optional[Position]] = []
        self.agent_arrivees: List[Optional[Position]] = []
        self.agent_courant = 0  # Index de l'agent en cours de configuration

        # État de l'application
        self.mode = self.MODE_OBSTACLE
        self.solution: Optional[Solution] = None
        self.resultats: Dict[str, SearchResult] = {}  # Résultats enregistrés

        # Animation
        self.temps_animation = 0
        self.animation_en_pause = True
        self.vitesse_fps = 3

        # Défilement de la section des chemins (vue comparaison)
        self.scroll_comparaison = 0

        # Calcul des dimensions de la fenêtre
        self._recalculer_dimensions()

        # Polices
        self.font_petit = pygame.font.SysFont('Arial', 13)
        self.font_normal = pygame.font.SysFont('Arial', 15)
        self.font_titre = pygame.font.SysFont('Arial', 17, bold=True)
        self.font_grand = pygame.font.SysFont('Arial', 20, bold=True)

        # Créer les boutons
        self._creer_boutons()

        # Horloge pygame
        self.clock = pygame.time.Clock()

        # Algorithmes disponibles avec leurs noms courts pour l'affichage
        self.algorithmes = {
            "BFS": BFS,
            "ND Search": NDSearch,
            "Greedy": GreedySearch,
            "Hill Climbing": HillClimbingSearch,
            "A*": AStar,
        }
        self.algo_selectionne = "BFS"

        # Scénario par défaut pour démarrer avec quelque chose d'intéressant
        self._charger_scenario_defaut()

    def _recalculer_dimensions(self):
        """Recalcule les dimensions de la fenêtre selon la taille de la grille"""
        self.zone_grille_w = self.largeur_grille * self.TAILLE_CELLULE
        self.zone_grille_h = self.hauteur_grille * self.TAILLE_CELLULE
        largeur_fenetre = self.zone_grille_w + self.LARGEUR_PANNEAU
        hauteur_fenetre = max(self.zone_grille_h, 700)
        self.screen = pygame.display.set_mode((largeur_fenetre, hauteur_fenetre))
        pygame.display.set_caption("MAPF - Multi-Agent Path Finding")

    def _charger_scenario_defaut(self):
        """Charge un scénario d'entrepôt réaliste par défaut"""
        # Obstacles (étagères d'entrepôt)
        for x in [2, 3, 6, 7, 10]:
            for y in range(2, 8):
                self.grid.add_obstacle(x, y)

        # 2 agents avec chemins qui se croisent
        self.agent_departs = [Position(0, 0), Position(11, 1)]
        self.agent_arrivees = [Position(11, 9), Position(0, 9)]
        self._reconstruire_agents()

    def _reconstruire_agents(self):
        """Reconstruit la liste d'agents à partir des départs et arrivées"""
        self.agents = []
        for i in range(len(self.agent_departs)):
            if (i < len(self.agent_departs) and i < len(self.agent_arrivees)
                    and self.agent_departs[i] is not None
                    and self.agent_arrivees[i] is not None):
                self.agents.append(Agent(
                    id=i,
                    start=self.agent_departs[i],
                    goal=self.agent_arrivees[i]
                ))

    def _creer_boutons(self):
        """Crée tous les boutons du panneau latéral"""
        x0 = self.zone_grille_w + 15
        w = self.LARGEUR_PANNEAU - 30
        demi_w = (w - 10) // 2

        y = 10
        self.btn_titre = None  # Pas un bouton, juste un label

        # --- Section Mode d'édition ---
        y = 50
        self.btn_mode_obstacle = Bouton(x0, y, w, 32, "Mode: Obstacles",
                                        GRIS_FONCE, NOIR)
        y += 38
        self.btn_mode_depart = Bouton(x0, y, w, 32, "Mode: Departs",
                                      VERT, VERT_FONCE)
        y += 38
        self.btn_mode_arrivee = Bouton(x0, y, w, 32, "Mode: Arrivees",
                                       ROUGE, (180, 40, 40))

        # --- Section Agents ---
        y += 50
        self.btn_ajouter_agent = Bouton(x0, y, demi_w, 32, "+ Agent",
                                         BLEU, BLEU_FONCE)
        self.btn_supprimer_agent = Bouton(x0 + demi_w + 10, y, demi_w, 32,
                                           "- Agent", ROUGE, (180, 40, 40))

        # --- Section Taille de grille ---
        y += 50
        self.btn_grille_moins = Bouton(x0, y, 50, 32, "-", GRIS_FONCE, NOIR)
        self.btn_grille_plus = Bouton(x0 + w - 50, y, 50, 32, "+",
                                      GRIS_FONCE, NOIR)
        # Le label de taille sera dessiné entre les deux boutons

        # --- Section Algorithme ---
        y += 55
        self.y_algo_section = y  # Position Y pour la section algorithme
        self.btn_algo_precedent = Bouton(x0, y, 40, 32, "<", GRIS_FONCE, NOIR)
        self.btn_algo_suivant = Bouton(x0 + w - 40, y, 40, 32, ">",
                                       GRIS_FONCE, NOIR)

        # --- Boutons d'action ---
        y += 50
        self.btn_lancer = Bouton(x0, y, w, 38, "Lancer l'algorithme",
                                  VERT, VERT_FONCE)
        y += 45
        self.btn_lancer_tous = Bouton(x0, y, w, 38, "Lancer TOUS",
                                       ORANGE, (200, 120, 0))
        y += 45
        self.btn_comparaison = Bouton(x0, y, w, 38, "Voir comparaison",
                                       BLEU, BLEU_FONCE)

        # --- Animation ---
        y += 55
        self.btn_play_pause = Bouton(x0, y, demi_w, 32, "Play/Pause",
                                      GRIS_FONCE, NOIR)
        self.btn_reset_anim = Bouton(x0 + demi_w + 10, y, demi_w, 32,
                                      "Reset", GRIS_FONCE, NOIR)
        y += 38
        self.btn_vitesse_moins = Bouton(x0, y, 50, 32, "<<", GRIS_FONCE, NOIR)
        self.btn_vitesse_plus = Bouton(x0 + w - 50, y, 50, 32, ">>",
                                       GRIS_FONCE, NOIR)

        # --- Réinitialisation ---
        y += 55
        self.btn_effacer_grille = Bouton(x0, y, demi_w, 32, "Effacer grille",
                                          ROUGE, (180, 40, 40))
        self.btn_effacer_resultats = Bouton(x0 + demi_w + 10, y, demi_w, 32,
                                            "Effacer res.", ROUGE, (180, 40, 40))

        # --- Retour depuis comparaison ---
        y += 55
        self.btn_retour = Bouton(x0, y, w, 32, "Retour a l'editeur",
                                  GRIS_FONCE, NOIR)

        # Collecter tous les boutons pour le rendu et les events
        self.tous_boutons = [
            self.btn_mode_obstacle, self.btn_mode_depart, self.btn_mode_arrivee,
            self.btn_ajouter_agent, self.btn_supprimer_agent,
            self.btn_grille_moins, self.btn_grille_plus,
            self.btn_algo_precedent, self.btn_algo_suivant,
            self.btn_lancer, self.btn_lancer_tous, self.btn_comparaison,
            self.btn_play_pause, self.btn_reset_anim,
            self.btn_vitesse_moins, self.btn_vitesse_plus,
            self.btn_effacer_grille, self.btn_effacer_resultats,
            self.btn_retour,
        ]

    def _dessiner_grille(self):
        """Dessine la grille avec les obstacles"""
        for y in range(self.hauteur_grille):
            for x in range(self.largeur_grille):
                rect = pygame.Rect(
                    x * self.TAILLE_CELLULE, y * self.TAILLE_CELLULE,
                    self.TAILLE_CELLULE, self.TAILLE_CELLULE
                )
                # Couleur de la cellule
                if self.grid.is_obstacle(x, y):
                    pygame.draw.rect(self.screen, NOIR, rect)
                else:
                    pygame.draw.rect(self.screen, BLANC, rect)

                # Bordure de cellule
                pygame.draw.rect(self.screen, GRIS_CLAIR, rect, 1)

    def _dessiner_agents(self):
        """Dessine les points de départ (S) et d'arrivée (G) des agents"""
        for i in range(len(self.agent_departs)):
            couleur = COULEURS_AGENTS[i % len(COULEURS_AGENTS)]

            # Dessiner le départ
            if i < len(self.agent_departs) and self.agent_departs[i] is not None:
                pos = self.agent_departs[i]
                cx = pos.x * self.TAILLE_CELLULE + self.TAILLE_CELLULE // 2
                cy = pos.y * self.TAILLE_CELLULE + self.TAILLE_CELLULE // 2
                # Carré coloré pour le départ
                r = self.TAILLE_CELLULE // 3
                pygame.draw.rect(self.screen, couleur,
                                 (cx - r, cy - r, r * 2, r * 2),
                                 border_radius=4)
                txt = self.font_petit.render(f"S{i + 1}", True, BLANC)
                self.screen.blit(txt, txt.get_rect(center=(cx, cy)))

            # Dessiner l'arrivée
            if i < len(self.agent_arrivees) and self.agent_arrivees[i] is not None:
                pos = self.agent_arrivees[i]
                cx = pos.x * self.TAILLE_CELLULE + self.TAILLE_CELLULE // 2
                cy = pos.y * self.TAILLE_CELLULE + self.TAILLE_CELLULE // 2
                # Cercle vide pour l'arrivée
                pygame.draw.circle(self.screen, couleur, (cx, cy),
                                   self.TAILLE_CELLULE // 3, 3)
                txt = self.font_petit.render(f"G{i + 1}", True, couleur)
                self.screen.blit(txt, txt.get_rect(center=(cx, cy)))

    def _ligne_pointillee(self, debut, fin, couleur, epaisseur=2,
                          longueur_tiret=8, longueur_espace=6):
        """Trace une ligne en pointillés entre deux points"""
        import math
        x1, y1 = debut
        x2, y2 = fin
        dx, dy = x2 - x1, y2 - y1
        distance = math.hypot(dx, dy)
        if distance == 0:
            return
        # Vecteur unitaire le long du segment
        ux, uy = dx / distance, dy / distance
        pas = longueur_tiret + longueur_espace
        n = int(distance // pas) + 1
        for k in range(n):
            d0 = k * pas
            d1 = min(d0 + longueur_tiret, distance)
            p0 = (x1 + ux * d0, y1 + uy * d0)
            p1 = (x1 + ux * d1, y1 + uy * d1)
            pygame.draw.line(self.screen, couleur, p0, p1, epaisseur)

    def _dessiner_animation(self):
        """Dessine l'animation de la solution courante"""
        if self.solution is None:
            return

        t = self.temps_animation

        def centre(pos):
            return (
                pos.x * self.TAILLE_CELLULE + self.TAILLE_CELLULE // 2,
                pos.y * self.TAILLE_CELLULE + self.TAILLE_CELLULE // 2,
            )

        # Tracer le chemin complet (trait clair, toujours visible) puis la
        # portion déjà parcourue (trait épais et opaque) pour chaque agent
        for i, agent_path in enumerate(self.solution.paths):
            couleur = COULEURS_AGENTS[i % len(COULEURS_AGENTS)]
            # Couleur claire pour le chemin prévu non encore parcouru
            couleur_claire = tuple(min(255, c + 110) for c in couleur)

            # Chemin complet prévu (du départ au but), en pointillés
            points_complet = [centre(p) for p in agent_path.path]
            for j in range(len(points_complet) - 1):
                self._ligne_pointillee(points_complet[j], points_complet[j + 1],
                                       couleur_claire, epaisseur=2)
            # Petits points sur chaque case du chemin pour bien le voir
            for pt in points_complet:
                pygame.draw.circle(self.screen, couleur_claire, pt, 3)

            # Portion déjà parcourue (jusqu'au temps courant)
            if t > 0:
                points_parcourus = [
                    centre(agent_path.get_position_at_time(step))
                    for step in range(t + 1)
                ]
                if len(points_parcourus) > 1:
                    pygame.draw.lines(self.screen, couleur, False,
                                      points_parcourus, 4)

        # Dessiner les agents à la position courante
        for i, agent_path in enumerate(self.solution.paths):
            couleur = COULEURS_AGENTS[i % len(COULEURS_AGENTS)]
            pos = agent_path.get_position_at_time(t)
            cx = pos.x * self.TAILLE_CELLULE + self.TAILLE_CELLULE // 2
            cy = pos.y * self.TAILLE_CELLULE + self.TAILLE_CELLULE // 2

            # Ombre du prochain pas
            next_pos = agent_path.get_position_at_time(t + 1)
            if next_pos != pos:
                ncx = next_pos.x * self.TAILLE_CELLULE + self.TAILLE_CELLULE // 2
                ncy = next_pos.y * self.TAILLE_CELLULE + self.TAILLE_CELLULE // 2
                c_transparent = tuple(min(255, c + 100) for c in couleur)
                pygame.draw.circle(self.screen, c_transparent, (ncx, ncy),
                                   self.TAILLE_CELLULE // 6)

            # Robot principal
            pygame.draw.circle(self.screen, couleur, (cx, cy),
                               self.TAILLE_CELLULE // 2.5)
            pygame.draw.circle(self.screen, BLANC, (cx, cy),
                               self.TAILLE_CELLULE // 2.5, 2)
            txt = self.font_petit.render(str(i + 1), True, BLANC)
            self.screen.blit(txt, txt.get_rect(center=(cx, cy)))

    def _dessiner_panneau(self):
        """Dessine le panneau latéral avec tous les contrôles"""
        x0 = self.zone_grille_w
        # Fond du panneau
        pygame.draw.rect(self.screen, FOND_PANNEAU,
                         (x0, 0, self.LARGEUR_PANNEAU, self.screen.get_height()))
        pygame.draw.line(self.screen, GRIS, (x0, 0),
                         (x0, self.screen.get_height()), 2)

        # Titre
        titre = self.font_grand.render("MAPF - Configuration", True, NOIR)
        self.screen.blit(titre, (x0 + 15, 15))

        # Dessiner les boutons (sauf ceux masqués selon le mode)
        if self.mode == self.MODE_COMPARAISON:
            self.btn_retour.dessiner(self.screen, self.font_normal)
            return

        # Boutons de mode
        self.btn_mode_obstacle.dessiner(self.screen, self.font_normal)
        self.btn_mode_depart.dessiner(self.screen, self.font_normal)
        self.btn_mode_arrivee.dessiner(self.screen, self.font_normal)

        # Indicateur de mode actif
        mode_btns = {
            self.MODE_OBSTACLE: self.btn_mode_obstacle,
            self.MODE_DEPART: self.btn_mode_depart,
            self.MODE_ARRIVEE: self.btn_mode_arrivee,
        }
        if self.mode in mode_btns:
            btn = mode_btns[self.mode]
            pygame.draw.rect(self.screen, JAUNE, btn.rect, 3, border_radius=6)

        # Section agents
        lbl_y = self.btn_ajouter_agent.rect.y - 18
        lbl = self.font_titre.render(
            f"Agents ({len(self.agent_departs)}) - Actif: {self.agent_courant + 1}",
            True, NOIR)
        self.screen.blit(lbl, (x0 + 15, lbl_y))
        self.btn_ajouter_agent.dessiner(self.screen, self.font_normal)
        self.btn_supprimer_agent.dessiner(self.screen, self.font_normal)

        # Section taille de grille
        lbl_y2 = self.btn_grille_moins.rect.y - 18
        lbl2 = self.font_titre.render("Taille de la grille", True, NOIR)
        self.screen.blit(lbl2, (x0 + 15, lbl_y2))
        self.btn_grille_moins.dessiner(self.screen, self.font_normal)
        self.btn_grille_plus.dessiner(self.screen, self.font_normal)
        # Label taille
        taille_txt = self.font_normal.render(
            f"{self.largeur_grille} x {self.hauteur_grille}", True, NOIR)
        taille_rect = taille_txt.get_rect(
            center=(self.btn_grille_moins.rect.right +
                    (self.btn_grille_plus.rect.left -
                     self.btn_grille_moins.rect.right) // 2,
                    self.btn_grille_moins.rect.centery))
        self.screen.blit(taille_txt, taille_rect)

        # Section algorithme
        lbl_y3 = self.y_algo_section - 18
        lbl3 = self.font_titre.render("Algorithme", True, NOIR)
        self.screen.blit(lbl3, (x0 + 15, lbl_y3))
        self.btn_algo_precedent.dessiner(self.screen, self.font_normal)
        self.btn_algo_suivant.dessiner(self.screen, self.font_normal)
        # Nom de l'algorithme
        algo_txt = self.font_normal.render(self.algo_selectionne, True, BLEU_FONCE)
        algo_rect = algo_txt.get_rect(
            center=(self.btn_algo_precedent.rect.right +
                    (self.btn_algo_suivant.rect.left -
                     self.btn_algo_precedent.rect.right) // 2,
                    self.btn_algo_precedent.rect.centery))
        self.screen.blit(algo_txt, algo_rect)

        # Boutons d'action
        self.btn_lancer.dessiner(self.screen, self.font_normal)
        self.btn_lancer_tous.dessiner(self.screen, self.font_normal)
        self.btn_comparaison.dessiner(self.screen, self.font_normal)

        # Animation
        self.btn_play_pause.dessiner(self.screen, self.font_normal)
        self.btn_reset_anim.dessiner(self.screen, self.font_normal)
        self.btn_vitesse_moins.dessiner(self.screen, self.font_normal)
        self.btn_vitesse_plus.dessiner(self.screen, self.font_normal)
        # Label vitesse
        vit_txt = self.font_normal.render(
            f"Vitesse: {self.vitesse_fps} FPS", True, NOIR)
        vit_rect = vit_txt.get_rect(
            center=(self.btn_vitesse_moins.rect.right +
                    (self.btn_vitesse_plus.rect.left -
                     self.btn_vitesse_moins.rect.right) // 2,
                    self.btn_vitesse_moins.rect.centery))
        self.screen.blit(vit_txt, vit_rect)

        # Info animation
        if self.solution is not None:
            makespan = self.solution.get_makespan()
            anim_txt = self.font_normal.render(
                f"T = {self.temps_animation}/{makespan - 1}", True, NOIR)
            self.screen.blit(anim_txt, (x0 + 15, self.btn_vitesse_moins.rect.bottom + 5))

        # Réinitialisation
        self.btn_effacer_grille.dessiner(self.screen, self.font_normal)
        self.btn_effacer_resultats.dessiner(self.screen, self.font_normal)

        # Afficher le résultat courant s'il y en a un
        self._dessiner_resultat_courant()

    def _dessiner_resultat_courant(self):
        """Affiche les stats du dernier algorithme lancé"""
        if not self.resultats:
            return

        x0 = self.zone_grille_w + 15
        y = self.btn_effacer_grille.rect.bottom + 20

        titre = self.font_titre.render("Derniers resultats:", True, NOIR)
        self.screen.blit(titre, (x0, y))
        y += 22

        # Afficher les résultats enregistrés (les plus récents)
        for nom_algo, result in list(self.resultats.items())[-3:]:
            if result.success:
                couleur = VERT_FONCE
                txt = (f"{nom_algo}: makespan={result.stats.get('makespan', '?')}"
                       f"  t={result.stats.get('time', 0):.3f}s"
                       f"  n={result.stats.get('nodes_explored', '?')}")
            else:
                couleur = ROUGE
                txt = f"{nom_algo}: ECHEC"

            surf = self.font_petit.render(txt, True, couleur)
            self.screen.blit(surf, (x0, y))
            y += 17

    def _dessiner_comparaison(self):
        """
        Dessine le tableau comparatif de tous les résultats enregistrés.

        Affiche un tableau avec colonnes : Algorithme, Makespan, Cout,
        Noeuds explorés, Temps, Mémoire, Statut
        """
        if not self.resultats:
            # Message si aucun résultat
            txt = self.font_grand.render(
                "Aucun resultat. Lancez des algorithmes d'abord.", True, ROUGE)
            self.screen.blit(txt, (50, 50))
            return

        x0 = 20
        y0 = 20

        # Titre
        titre = self.font_grand.render(
            "Comparaison des algorithmes", True, NOIR)
        self.screen.blit(titre, (x0, y0))
        y0 += 35

        # En-têtes du tableau
        colonnes = ["Algorithme", "Statut", "Makespan", "Cout total",
                     "Noeuds", "Temps (s)", "Memoire (Ko)"]
        largeurs = [180, 70, 80, 80, 80, 85, 95]

        # Dessiner l'en-tête
        x = x0
        for i, col in enumerate(colonnes):
            pygame.draw.rect(self.screen, BLEU,
                             (x, y0, largeurs[i], 28))
            pygame.draw.rect(self.screen, NOIR,
                             (x, y0, largeurs[i], 28), 1)
            txt = self.font_normal.render(col, True, BLANC)
            self.screen.blit(txt, (x + 5, y0 + 5))
            x += largeurs[i]

        y0 += 28

        # Trouver le meilleur makespan et temps pour surligner
        meilleur_makespan = float('inf')
        meilleur_temps = float('inf')
        meilleur_noeuds = float('inf')
        meilleur_memoire = float('inf')
        for r in self.resultats.values():
            if r.success:
                ms = r.stats.get('makespan', float('inf'))
                if ms < meilleur_makespan:
                    meilleur_makespan = ms
                t = r.stats.get('time', float('inf'))
                if t < meilleur_temps:
                    meilleur_temps = t
                n = r.stats.get('nodes_explored', float('inf'))
                if n < meilleur_noeuds:
                    meilleur_noeuds = n
                m = r.stats.get('memory_peak_kb', float('inf'))
                if m < meilleur_memoire:
                    meilleur_memoire = m

        # Dessiner les lignes
        for nom_algo, result in self.resultats.items():
            x = x0
            stats = result.stats

            valeurs = [
                nom_algo,
                "OK" if result.success else "ECHEC",
                str(stats.get('makespan', '-')),
                str(stats.get('total_cost', '-')),
                str(stats.get('nodes_explored', '-')),
                f"{stats.get('time', 0):.4f}",
                f"{stats.get('memory_peak_kb', 0):.1f}",
            ]

            for i, val in enumerate(valeurs):
                # Couleur de fond : vert clair si c'est le meilleur dans cette colonne
                fond = BLANC
                if result.success and i == 2 and stats.get('makespan') == meilleur_makespan:
                    fond = (200, 255, 200)
                elif result.success and i == 4 and stats.get('nodes_explored') == meilleur_noeuds:
                    fond = (200, 255, 200)
                elif result.success and i == 5 and stats.get('time') == meilleur_temps:
                    fond = (200, 255, 200)
                elif result.success and i == 6 and stats.get('memory_peak_kb') == meilleur_memoire:
                    fond = (200, 255, 200)
                elif not result.success and i == 1:
                    fond = ROUGE_CLAIR

                pygame.draw.rect(self.screen, fond,
                                 (x, y0, largeurs[i], 26))
                pygame.draw.rect(self.screen, GRIS,
                                 (x, y0, largeurs[i], 26), 1)

                couleur_txt = NOIR if result.success else ROUGE
                txt = self.font_petit.render(val, True, couleur_txt)
                self.screen.blit(txt, (x + 5, y0 + 5))
                x += largeurs[i]

            y0 += 26

        # Légende
        y0 += 20
        leg = self.font_normal.render(
            "Vert = meilleur dans cette colonne | Rouge = echec", True, GRIS_FONCE)
        self.screen.blit(leg, (x0, y0))
        y0 += 30

        # Chemins suivis par chaque robot, pour chaque algorithme.
        # Zone défilable (viewport) entre la légende et la barre d'état.
        h = self.screen.get_height()
        largeur_max = self.zone_grille_w - 2 * x0
        viewport_haut = y0
        viewport_bas = h - 30
        viewport_hauteur = viewport_bas - viewport_haut

        # Mesurer la hauteur totale du contenu pour borner le défilement
        hauteur_contenu = self._dessiner_chemins_par_algo(
            x0, 0, largeur_max, dessiner=False)
        max_scroll = max(0, hauteur_contenu - viewport_hauteur)
        self.scroll_comparaison = max(0, min(self.scroll_comparaison, max_scroll))

        # Dessiner le contenu dans le viewport avec découpage (clip)
        self.screen.set_clip(
            pygame.Rect(0, viewport_haut, self.zone_grille_w, viewport_hauteur))
        self._dessiner_chemins_par_algo(
            x0, viewport_haut - self.scroll_comparaison, largeur_max,
            dessiner=True)
        self.screen.set_clip(None)

        # Indicateur de défilement si le contenu dépasse le viewport
        if max_scroll > 0:
            self._dessiner_barre_scroll(
                viewport_haut, viewport_hauteur, hauteur_contenu)

        # Dessiner le panneau latéral en mode comparaison
        self._dessiner_panneau()

    def _dessiner_barre_scroll(self, viewport_haut, viewport_hauteur,
                               hauteur_contenu):
        """Dessine une petite barre de défilement à droite de la zone grille"""
        x = self.zone_grille_w - 8
        # Rail
        pygame.draw.rect(self.screen, GRIS_CLAIR,
                         (x, viewport_haut, 5, viewport_hauteur), border_radius=3)
        # Curseur proportionnel
        ratio_visible = viewport_hauteur / hauteur_contenu
        hauteur_curseur = max(20, int(viewport_hauteur * ratio_visible))
        max_scroll = hauteur_contenu - viewport_hauteur
        ratio_pos = self.scroll_comparaison / max_scroll if max_scroll else 0
        y_curseur = viewport_haut + int(
            (viewport_hauteur - hauteur_curseur) * ratio_pos)
        pygame.draw.rect(self.screen, GRIS_FONCE,
                         (x, y_curseur, 5, hauteur_curseur), border_radius=3)

    def _dessiner_chemins_par_algo(self, x0, y0, largeur_max, dessiner=True):
        """
        Affiche (ou mesure si dessiner=False), pour chaque algorithme ayant
        réussi, le chemin suivi par chaque robot sous forme de nœuds :
        (x,y) -> (x,y) -> ...

        Retourne la position Y atteinte (sert à mesurer la hauteur du contenu).
        """
        if dessiner:
            titre = self.font_titre.render(
                "Chemins suivis par chaque robot (noeuds):", True, NOIR)
            self.screen.blit(titre, (x0, y0))
        y0 += 24

        for nom_algo, result in self.resultats.items():
            if not result.success or result.solution is None:
                continue

            if dessiner:
                entete = self.font_normal.render(
                    f"{nom_algo} :", True, BLEU_FONCE)
                self.screen.blit(entete, (x0, y0))
            y0 += 20

            for i, agent_path in enumerate(result.solution.paths):
                couleur = COULEURS_AGENTS[i % len(COULEURS_AGENTS)]
                noeuds = [f"({p.x},{p.y})" for p in agent_path.path]
                y0 = self._dessiner_chemin_wrap(
                    x0 + 15, y0, f"Robot {i + 1}: ", noeuds,
                    couleur, largeur_max - 15, dessiner)
                y0 += 3
            y0 += 8

        return y0

    def _dessiner_chemin_wrap(self, x, y, label, noeuds, couleur, largeur_max,
                              dessiner=True):
        """
        Dessine (ou mesure si dessiner=False) un label suivi d'une suite de
        nœuds reliés par des flèches, avec retour à la ligne automatique quand
        la largeur est dépassée. Retourne la position Y après la dernière ligne.
        """
        font = self.font_petit
        sep = " -> "
        interligne = 16
        indent = x + 18  # retrait des lignes de continuation

        # Label de départ (ex: "Robot 1: ")
        label_surf = font.render(label, True, NOIR)
        if dessiner:
            self.screen.blit(label_surf, (x, y))
        cx = x + label_surf.get_width()

        for idx, noeud in enumerate(noeuds):
            token = (sep + noeud) if idx > 0 else noeud
            largeur_token = font.size(token)[0]

            # Passage à la ligne si on déborde
            if cx + largeur_token > x + largeur_max:
                y += interligne
                cx = indent
                token = noeud  # pas de flèche en début de ligne
                largeur_token = font.size(token)[0]

            if dessiner:
                self.screen.blit(font.render(token, True, couleur), (cx, y))
            cx += largeur_token

        return y + interligne

    def _gerer_clic_grille(self, pos_souris):
        """Gère un clic sur la zone de la grille"""
        mx, my = pos_souris
        gx = mx // self.TAILLE_CELLULE
        gy = my // self.TAILLE_CELLULE

        if not self.grid.is_within_bounds(gx, gy):
            return

        pos = Position(gx, gy)

        if self.mode == self.MODE_OBSTACLE:
            # Basculer obstacle/libre
            if self.grid.is_obstacle(gx, gy):
                self.grid.obstacles[gy, gx] = 0
            else:
                # Vérifier qu'on ne place pas un obstacle sur un agent
                if pos not in self.agent_departs and pos not in self.agent_arrivees:
                    self.grid.add_obstacle(gx, gy)

        elif self.mode == self.MODE_DEPART:
            if self.agent_courant < len(self.agent_departs):
                if self.grid.is_free(gx, gy):
                    self.agent_departs[self.agent_courant] = pos
                    self._reconstruire_agents()
                    # Effacer la solution car les agents ont changé
                    self.solution = None

        elif self.mode == self.MODE_ARRIVEE:
            if self.agent_courant < len(self.agent_arrivees):
                if self.grid.is_free(gx, gy):
                    self.agent_arrivees[self.agent_courant] = pos
                    self._reconstruire_agents()
                    self.solution = None

    def _gerer_clic_bouton(self, pos_souris):
        """Gère les clics sur les boutons du panneau"""
        # Modes d'édition
        if self.btn_mode_obstacle.contient(pos_souris):
            self.mode = self.MODE_OBSTACLE
        elif self.btn_mode_depart.contient(pos_souris):
            self.mode = self.MODE_DEPART
        elif self.btn_mode_arrivee.contient(pos_souris):
            self.mode = self.MODE_ARRIVEE

        # Agents
        elif self.btn_ajouter_agent.contient(pos_souris):
            if len(self.agent_departs) < 5:
                self.agent_departs.append(None)
                self.agent_arrivees.append(None)
                self.agent_courant = len(self.agent_departs) - 1
                self.solution = None

        elif self.btn_supprimer_agent.contient(pos_souris):
            if len(self.agent_departs) > 1:
                self.agent_departs.pop()
                self.agent_arrivees.pop()
                self.agent_courant = min(self.agent_courant,
                                         len(self.agent_departs) - 1)
                self._reconstruire_agents()
                self.solution = None

        # Taille de grille
        elif self.btn_grille_moins.contient(pos_souris):
            self._redimensionner_grille(-1)
        elif self.btn_grille_plus.contient(pos_souris):
            self._redimensionner_grille(1)

        # Sélection d'algorithme
        elif self.btn_algo_precedent.contient(pos_souris):
            self._changer_algorithme(-1)
        elif self.btn_algo_suivant.contient(pos_souris):
            self._changer_algorithme(1)

        # Actions
        elif self.btn_lancer.contient(pos_souris):
            self._lancer_algorithme(self.algo_selectionne)
        elif self.btn_lancer_tous.contient(pos_souris):
            self._lancer_tous_algorithmes()
        elif self.btn_comparaison.contient(pos_souris):
            self.mode = self.MODE_COMPARAISON
            self.scroll_comparaison = 0

        # Animation
        elif self.btn_play_pause.contient(pos_souris):
            self.animation_en_pause = not self.animation_en_pause
        elif self.btn_reset_anim.contient(pos_souris):
            self.temps_animation = 0
            self.animation_en_pause = True
        elif self.btn_vitesse_moins.contient(pos_souris):
            self.vitesse_fps = max(1, self.vitesse_fps - 1)
        elif self.btn_vitesse_plus.contient(pos_souris):
            self.vitesse_fps = min(20, self.vitesse_fps + 1)

        # Réinitialisation
        elif self.btn_effacer_grille.contient(pos_souris):
            self._effacer_grille()
        elif self.btn_effacer_resultats.contient(pos_souris):
            self.resultats.clear()
            self.solution = None
            self.temps_animation = 0

        # Retour depuis comparaison
        elif self.btn_retour.contient(pos_souris):
            self.mode = self.MODE_OBSTACLE

    def _redimensionner_grille(self, delta: int):
        """Change la taille de la grille de +/- delta"""
        new_w = max(5, min(20, self.largeur_grille + delta))
        new_h = max(5, min(20, self.hauteur_grille + delta))

        if new_w != self.largeur_grille or new_h != self.hauteur_grille:
            self.largeur_grille = new_w
            self.hauteur_grille = new_h
            self.grid = Grid(new_w, new_h)
            # Réinitialiser les agents hors limites
            for i in range(len(self.agent_departs)):
                d = self.agent_departs[i]
                if d and not self.grid.is_within_bounds(d.x, d.y):
                    self.agent_departs[i] = None
                a = self.agent_arrivees[i]
                if a and not self.grid.is_within_bounds(a.x, a.y):
                    self.agent_arrivees[i] = None
            self._reconstruire_agents()
            self.solution = None
            self.resultats.clear()
            self._recalculer_dimensions()
            self._creer_boutons()

    def _changer_algorithme(self, direction: int):
        """Passe à l'algorithme suivant ou précédent"""
        noms = list(self.algorithmes.keys())
        idx = noms.index(self.algo_selectionne)
        idx = (idx + direction) % len(noms)
        self.algo_selectionne = noms[idx]

    def _lancer_algorithme(self, nom_algo: str):
        """Lance un algorithme et enregistre le résultat"""
        if not self.agents:
            return

        # Vérifier que tous les agents ont départ et arrivée
        for i in range(len(self.agent_departs)):
            if self.agent_departs[i] is None or self.agent_arrivees[i] is None:
                return

        # Instancier et lancer l'algorithme
        cls_algo = self.algorithmes[nom_algo]
        algo = cls_algo()
        result = algo.solve(self.grid, self.agents, verbose=True)

        # Enregistrer le résultat
        self.resultats[nom_algo] = result

        # Afficher la solution si trouvée
        if result.success:
            self.solution = result.solution
            self.temps_animation = 0
            self.animation_en_pause = True
            self.mode = self.MODE_ANIMATION

    def _lancer_tous_algorithmes(self):
        """Lance tous les algorithmes séquentiellement et enregistre les résultats"""
        if not self.agents:
            return

        for nom in self.algorithmes:
            self._lancer_algorithme(nom)

        # Remettre la solution de A* pour la visualisation (la meilleure)
        if "A*" in self.resultats and self.resultats["A*"].success:
            self.solution = self.resultats["A*"].solution
        elif "BFS" in self.resultats and self.resultats["BFS"].success:
            self.solution = self.resultats["BFS"].solution

        self.mode = self.MODE_COMPARAISON
        self.scroll_comparaison = 0

    def _effacer_grille(self):
        """Remet la grille à zéro"""
        self.grid = Grid(self.largeur_grille, self.hauteur_grille)
        self.agent_departs = [None] * len(self.agent_departs)
        self.agent_arrivees = [None] * len(self.agent_arrivees)
        self.agents = []
        self.solution = None
        self.temps_animation = 0
        self.resultats.clear()

    def _mettre_a_jour_animation(self):
        """Met à jour le temps de l'animation"""
        if self.solution is None or self.animation_en_pause:
            return

        makespan = self.solution.get_makespan()
        self.temps_animation += 1
        if self.temps_animation >= makespan:
            self.temps_animation = 0

    def run(self):
        """Boucle principale de l'interface graphique"""
        en_cours = True
        dernier_tick = 0

        while en_cours:
            pos_souris = pygame.mouse.get_pos()

            # Mettre à jour l'état de survol des boutons
            for btn in self.tous_boutons:
                btn.mettre_a_jour_survol(pos_souris)

            # Gestion des événements
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    en_cours = False

                elif event.type == pygame.MOUSEWHEEL:
                    # Défilement de la liste des chemins en mode comparaison
                    if self.mode == self.MODE_COMPARAISON:
                        self.scroll_comparaison = max(
                            0, self.scroll_comparaison - event.y * 30)

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Clic gauche
                        mx, my = event.pos
                        if mx < self.zone_grille_w and self.mode not in (
                                self.MODE_COMPARAISON, self.MODE_ANIMATION):
                            self._gerer_clic_grille(event.pos)
                        else:
                            self._gerer_clic_bouton(event.pos)

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.animation_en_pause = not self.animation_en_pause
                    elif event.key == pygame.K_RIGHT:
                        if self.solution:
                            ms = self.solution.get_makespan()
                            self.temps_animation = min(
                                ms - 1, self.temps_animation + 1)
                    elif event.key == pygame.K_LEFT:
                        self.temps_animation = max(0, self.temps_animation - 1)
                    elif event.key == pygame.K_ESCAPE:
                        if self.mode == self.MODE_COMPARAISON:
                            self.mode = self.MODE_OBSTACLE
                        elif self.mode == self.MODE_ANIMATION:
                            self.mode = self.MODE_OBSTACLE
                            self.solution = None
                    # Changer d'agent actif avec les chiffres 1-5
                    elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3,
                                       pygame.K_4, pygame.K_5):
                        num = event.key - pygame.K_1  # touche 1 -> index 0
                        if num < len(self.agent_departs):
                            self.agent_courant = num

            # Effacer l'écran
            self.screen.fill(BLANC)

            # Dessin selon le mode
            if self.mode == self.MODE_COMPARAISON:
                self._dessiner_comparaison()
            else:
                self._dessiner_grille()

                if self.mode == self.MODE_ANIMATION and self.solution:
                    self._dessiner_agents()
                    self._dessiner_animation()
                else:
                    self._dessiner_agents()

                self._dessiner_panneau()

            # Barre d'état en bas
            self._dessiner_barre_etat()

            pygame.display.flip()

            # Animation automatique
            now = pygame.time.get_ticks()
            if not self.animation_en_pause and self.solution:
                intervalle = 1000 // self.vitesse_fps
                if now - dernier_tick >= intervalle:
                    self._mettre_a_jour_animation()
                    dernier_tick = now

            self.clock.tick(60)

        pygame.quit()

    def _dessiner_barre_etat(self):
        """Dessine la barre d'état en bas de la fenêtre"""
        h = self.screen.get_height()
        pygame.draw.rect(self.screen, GRIS_FONCE,
                         (0, h - 25, self.screen.get_width(), 25))

        if self.mode == self.MODE_COMPARAISON:
            txt = (f"Mode: Comparaison | {len(self.resultats)} resultats | "
                   f"Molette = defiler les chemins")
        elif self.mode == self.MODE_ANIMATION:
            pause_txt = "PAUSE" if self.animation_en_pause else "LECTURE"
            txt = (f"Mode: Animation | {pause_txt} | "
                   f"Espace=play/pause, Fleches=step, Echap=retour")
        else:
            txt = (f"Mode: {self.mode.capitalize()} | Agent actif: {self.agent_courant + 1} | "
                   f"Clic=placer, 1-5=changer agent")

        surf = self.font_petit.render(txt, True, BLANC)
        self.screen.blit(surf, (10, h - 20))
