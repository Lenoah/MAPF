"""
Point d'entree principal du projet MAPF.

Lance l'interface graphique interactive qui permet de :
- Configurer la grille et les agents
- Lancer les 5 algorithmes de recherche
- Visualiser les solutions en animation
- Comparer les performances des algorithmes
"""
from src.utils.gui import GUI


def main():
    """Lance l'interface graphique MAPF"""
    print("=" * 60)
    print("  MULTI-AGENT PATH FINDING (MAPF)")
    print("  Interface graphique interactive")
    print("=" * 60)
    print()
    print("Controles :")
    print("  - Clic gauche : placer/retirer obstacles ou agents")
    print("  - Touches 0-4 : changer d'agent actif")
    print("  - Espace : play/pause animation")
    print("  - Fleches gauche/droite : avancer/reculer l'animation")
    print("  - Echap : retour a l'editeur")
    print()

    gui = GUI()
    gui.run()

    print("Session terminee.")


if __name__ == "__main__":
    main()
