# Une séance = un dossier dans « Documents/Ultimate tracking/<nom> » avec :
#   seance.json        : réglages (vidéo montée, ligne de coupure entre les deux vues, joueurs par équipe…)
#   detections_cam1.json, detections_cam2.json, calage_cam1.json, … : résultats des étapes
import json, re, time
from pathlib import Path

RACINE = Path.home() / "Documents" / "Ultimate tracking"


def racine():
    RACINE.mkdir(parents=True, exist_ok=True)
    return RACINE


def slug(nom):
    s = re.sub(r"[^A-Za-z0-9À-ÿ _-]", "", nom).strip()
    return s or time.strftime("Séance %Y-%m-%d %H-%M")


def dossier(sid):
    d = racine() / sid
    if not d.is_dir() or "/" in sid or "\\" in sid or sid.startswith("."):
        raise KeyError(sid)
    return d


def lire(sid):
    return json.loads((dossier(sid) / "seance.json").read_text(encoding="utf-8"))


def ecrire(sid, s):
    p = dossier(sid) / "seance.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def modifier(sid, **champs):
    s = lire(sid)
    s.update(champs)
    ecrire(sid, s)
    return s


def creer(nom):
    sid = slug(nom)
    base, i = sid, 2
    while (racine() / sid).exists():
        sid = f"{base} ({i})"
        i += 1
    (racine() / sid).mkdir()
    s = {
        "id": sid,
        "nom": nom.strip() or sid,
        "cree": time.strftime("%Y-%m-%d %H:%M"),
        # une vidéo montée par l'utilisateur : caméra 1 en haut, caméra 2 en bas
        "video": None,
        "coupure": None,           # ligne (en fraction de la hauteur) où commence la vue du bas
        "joueurs_par_equipe": 5,
        "hauteur_cam": 4.0,        # hauteur des caméras (m), aide le calage
        "terrain": {"longueur": 40, "largeur": 20, "en_but": 6},
    }
    ecrire(sid, s)
    return s


def liste():
    out = []
    for d in sorted(racine().iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        f = d / "seance.json"
        if f.is_file():
            try:
                out.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                pass
    return out


def fichier(sid, nom):
    return dossier(sid) / nom


def etapes(sid):
    """Ce qui est déjà fait pour cette séance (pour afficher les coches)."""
    s, d = lire(sid), dossier(sid)
    return {
        "video": bool(s.get("video")),
        "coupure": s.get("coupure") is not None,
        "calage": all((d / f"calage_{c}.json").exists() for c in ("cam1", "cam2")),
        "detection": all((d / f"detections_{c}.json").exists() for c in ("cam1", "cam2")),
        "joueurs": (d / "regroupement" / "noms.json").exists(),
        "points": (d / "points.json").exists(),
        "suivi": any(d.glob("point_*/suivi.json")),
        "exports": any(d.glob("point_*/*.mp4")) or any(d.glob("point_*/positions.csv")),
    }
