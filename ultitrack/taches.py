# Les étapes longues (synchro, détection…) tournent en arrière-plan.
# La page interroge régulièrement leur avancement.
import threading, time, traceback

_taches = {}
_verrou = threading.Lock()


class Annule(Exception):
    pass


class Tache:
    def __init__(self, cle, titre):
        self.cle, self.titre = cle, titre
        self.avancement, self.message = 0.0, "En attente…"
        self.etat = "en cours"            # en cours / fini / erreur / annulé
        self.debut, self.resultat, self.stop = time.time(), None, False

    def progres(self, frac, message=None):
        if self.stop:
            raise Annule()
        self.avancement = max(0.0, min(1.0, frac))
        if message:
            self.message = message

    def vue(self):
        reste = None
        if self.etat == "en cours" and self.avancement > 0.02:
            ecoule = time.time() - self.debut
            reste = round(ecoule / self.avancement - ecoule)
        return {"cle": self.cle, "titre": self.titre, "avancement": round(self.avancement, 3),
                "message": self.message, "etat": self.etat, "reste_s": reste, "resultat": self.resultat}


def lancer(cle, titre, fonction, *args):
    """Lance fonction(tache, *args) dans un fil à part ; une seule tâche par clé."""
    with _verrou:
        t = _taches.get(cle)
        if t and t.etat == "en cours":
            return t
        t = Tache(cle, titre)
        _taches[cle] = t

    def run():
        try:
            t.resultat = fonction(t, *args)
            t.avancement, t.etat = 1.0, "fini"
            t.message = t.message if t.message and t.message != "En attente…" else "Terminé"
        except Annule:
            t.etat, t.message = "annulé", "Arrêté"
        except Exception as e:
            traceback.print_exc()
            t.etat, t.message = "erreur", f"Erreur : {e}"

    threading.Thread(target=run, daemon=True).start()
    return t


def arreter(cle):
    t = _taches.get(cle)
    if t:
        t.stop = True


def toutes(prefixe=""):
    return [t.vue() for k, t in _taches.items() if k.startswith(prefixe)]
