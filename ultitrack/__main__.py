import sys
from .serveur import demarrer

demarrer(ouvrir="--sans-navigateur" not in sys.argv, relance="--relance" in sys.argv)
