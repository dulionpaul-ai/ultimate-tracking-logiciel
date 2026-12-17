# Reconnaître l'équipe d'une personne à la couleur de son cadre.
# La couleur mesurée dépend de la caméra et de la distance (un maillot blanc vu de loin paraît gris).
# On l'apprend sur tout le match, sans aucun clic : au début de chaque point, chaque équipe est alignée
# sur sa ligne d'en-but ; l'équipe la plus claire est « clair ». Pour chaque caméra et chaque équipe,
# couleur ≈ a + b × distance, avec sa dispersion. Ensuite, pour une personne vue n'importe où :
# probabilité d'être « clair ». Testé sur le match contre Saône X : bonne équipe 97 fois sur 100.
import json, numpy as np
from . import seance, sol, points

VERSION = 1


def _lignes(G, pt, poscams, T):
    """(caméra, distance, b, g, r, côté droit ?) des personnes alignées sur les lignes, au début du point."""
    L = T["longueur"]
    out = []
    for dt in np.arange(0, 2.01, 0.1):
        for c, _, x, y, conf, b, g, r, *box in G.get(round(pt["debut"] + dt, 1), []):
            if not (1 < y < T["largeur"] - 1) or not sol.garder(c, x, y, poscams, T):
                continue
            if 0.22 * L < x < 0.78 * L:
                continue
            d = float(np.hypot(x - poscams[c][0], y - poscams[c][1]))
            out.append((c, d, b, g, r, x > L / 2))
    return out


def apprendre(sid, G, poscams, T):
    """Le modèle de couleur des deux équipes pour ce match (gardé dans equipes.json)."""
    P = points.lire(sid) or []
    f = seance.fichier(sid, "equipes.json")
    srcs = [seance.fichier(sid, n) for n in ("points.json", "sol.json")]
    cle = [VERSION] + [round(s.stat().st_mtime, 3) if s.exists() else 0 for s in srcs]
    if f.exists():
        m = json.loads(f.read_text(encoding="utf-8"))
        if m.get("cle") == cle:
            return m
    lignes = {c: {"clair": [], "foncé": []} for c in poscams}
    for pt in P:
        R = _lignes(G, pt, poscams, T)
        g = [np.mean(r[2:5]) for r in R if not r[5]]
        d = [np.mean(r[2:5]) for r in R if r[5]]
        if len(g) < 6 or len(d) < 6 or abs(np.mean(g) - np.mean(d)) < 25:
            continue                                      # pas d'alignement net : ce point ne sert pas
        droite_claire = np.mean(d) > np.mean(g)
        for c, dist, b, gg, r, droite in R:
            lignes[c]["clair" if droite == droite_claire else "foncé"].append([dist, b, gg, r])
    m = {"cle": cle, "cams": {}}
    for c, E in lignes.items():
        if min(len(v) for v in E.values()) < 30:
            continue
        m["cams"][c] = {}
        for eq, v in E.items():
            v = np.array(v, float)
            A = np.c_[np.ones(len(v)), v[:, 0]]
            coef = np.linalg.lstsq(A, v[:, 1:], rcond=None)[0]
            S = np.cov((v[:, 1:] - A @ coef).T) + np.eye(3) * 25
            m["cams"][c][eq] = {"coef": coef.tolist(), "cov": S.tolist()}
    f.write_text(json.dumps(m), encoding="utf-8")
    return m


def proba_clair(m, cols):
    """Probabilité d'être de l'équipe « clair » : cols = {caméra: (distance, [b, g, r])}. None si on ne sait pas."""
    ll = 0.0
    vu = False
    for c, (dist, bgr) in cols.items():
        M = m["cams"].get(c)
        if not M:
            continue
        v = []
        for eq in ("clair", "foncé"):
            coef, S = np.array(M[eq]["coef"]), np.array(M[eq]["cov"])
            e = np.asarray(bgr, float) - np.array([1.0, dist]) @ coef
            v.append(-0.5 * e @ np.linalg.solve(S, e) - 0.5 * np.log(np.linalg.det(S)))
        ll += v[0] - v[1]
        vu = True
    if not vu:
        return None
    return float(1 / (1 + np.exp(-np.clip(ll, -30, 30))))
