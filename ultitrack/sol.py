# Projection au sol : pour chaque personne détectée, on prend ses pieds (bas du cadre, au milieu)
# et on calcule où elle est sur le terrain grâce au calage de la caméra.
# Sortie : [cam, t, X, Y, confiance, b, g, r, x1, y1, x2, y2]  (cadre en pixels de la vue)
import json, numpy as np
from . import seance
from .modele import Camera

CAMS = ("cam1", "cam2")


def cameras(sid):
    out = {}
    for c in CAMS:
        d = json.loads(seance.fichier(sid, f"calage_{c}.json").read_text(encoding="utf-8"))
        out[c] = Camera.depuis(d)
    return out


def projeter(sid):
    cams = cameras(sid)
    out = []
    for c in CAMS:
        D = json.loads(seance.fichier(sid, f"detections_{c}.json").read_text(encoding="utf-8"))
        if not D:
            continue
        A = np.array(D, float)
        g = cams[c].pixel_vers_sol(np.c_[(A[:, 1] + A[:, 3]) / 2, A[:, 4]])
        for r, (x, y) in zip(D, g):
            out.append([c, round(r[0], 2), round(float(x), 2), round(float(y), 2), r[5], *r[6:9], *r[1:5]])
    out.sort(key=lambda g: (g[1], g[0]))
    seance.fichier(sid, "sol.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    return out


def charger(sid):
    """Positions au sol de toutes les détections. Le fichier sol.json sert de raccourci ; il est refait
    s'il est plus vieux que la détection ou le calage (sinon on garderait les positions d'une ancienne détection)."""
    f = seance.fichier(sid, "sol.json")
    if f.exists():
        sources = [seance.fichier(sid, n) for n in ("detections_cam1.json", "detections_cam2.json",
                                                   "calage_cam1.json", "calage_cam2.json")]
        recent = max((x.stat().st_mtime for x in sources if x.exists()), default=0)
        if f.stat().st_mtime >= recent:
            return json.loads(f.read_text(encoding="utf-8"))
    return projeter(sid)


def position_cameras(sid):
    return {c: cam.C[:2].tolist() for c, cam in cameras(sid).items()}


def garder(cam, x, y, poscams, terrain, marge=6.0):
    """Chaque caméra ne compte que pour la partie du terrain de son côté (au loin, elle se trompe
    de plusieurs mètres) : on garde un point si cette caméra n'est pas beaucoup plus loin que l'autre."""
    L, l = terrain["longueur"], terrain["largeur"]
    if not (-1.5 < x < L + 1.5 and -1.5 < y < l + 1.5):
        return False
    d = {c: np.hypot(x - p[0], y - p[1]) for c, p in poscams.items()}
    return d[cam] <= min(d.values()) + marge
