# Affinage automatique du calage des deux caméras grâce aux joueurs.
# Au milieu du terrain, les deux caméras voient les mêmes personnes : une personne doit tomber au même
# endroit sur le plan quelle que soit la caméra. On ajuste les deux caméras ensemble pour que ce soit le cas,
# en gardant les repères posés par l'utilisateur (coins, lignes) et en ajoutant un indice gratuit :
# avant chaque pull, les deux équipes ont les pieds sur leur ligne d'en-but.
# Testé sur le match contre Saône X : écart entre caméras 1,6 m → 0,57 m (minutes gardées de côté).
import json, shutil, numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from . import seance, sol, points
from .modele import Camera

POIDS_REPERES = 10.0      # un repère posé à la main compte autant que 10 personnes
POIDS_EPINGLES = 0.7
POIDS_LIGNES = 0.7
HAUTEUR_TOL = 0.3         # m : la hauteur annoncée des caméras, à ± 30 cm près
NB_PAIRES = 2500


def _pieds(A):
    return np.c_[(A[:, 1] + A[:, 3]) / 2, A[:, 4]]


def _apparier(cams, DET, T):
    """Paires (index cam1, index cam2) d'une même personne au même instant, sans ambiguïté possible."""
    L = T["longueur"]
    g = {c: cams[c].pixel_vers_sol(_pieds(DET[c])) for c in DET}
    par_t = {c: {} for c in DET}
    for c in DET:
        for k, t in enumerate(DET[c][:, 0]):
            par_t[c].setdefault(t, []).append(k)
    out = []
    for t, L1 in par_t["cam1"].items():
        L2 = par_t["cam2"].get(t)
        if not L2:
            continue
        A, B = g["cam1"][L1], g["cam2"][L2]
        okA = (A[:, 0] > L * 0.2) & (A[:, 0] < L * 0.8) & (A[:, 1] > -1) & (A[:, 1] < T["largeur"] + 1)
        okB = (B[:, 0] > L * 0.2) & (B[:, 0] < L * 0.8) & (B[:, 1] > -1) & (B[:, 1] < T["largeur"] + 1)
        if not okA.any() or not okB.any():
            continue
        M = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
        M[~okA] = 99
        M[:, ~okB] = 99
        r, c = linear_sum_assignment(M)
        for a, b in zip(r, c):
            if M[a, b] > 3.0:
                continue
            autres = np.r_[np.delete(M[a], b), np.delete(M[:, b], a)]
            if autres.size and autres.min() < M[a, b] + 2.5:
                continue
            out.append((t, L1[a], L2[b]))
    return out


def _ecart(P, cams, DET):
    if not P:
        return None
    a = cams["cam1"].pixel_vers_sol(_pieds(DET["cam1"][[p[1] for p in P]]))
    b = cams["cam2"].pixel_vers_sol(_pieds(DET["cam2"][[p[2] for p in P]]))
    return float(np.median(np.hypot(*(a - b).T)))


def _onze(p):
    """Les paramètres d'une caméra, avec le décalage du centre de l'objectif (0 s'il manque)."""
    return list(p)[:11] + [0.0] * (11 - len(p))


def affiner(tache, sid):
    s = seance.lire(sid)
    T, h0 = s["terrain"], float(s.get("hauteur_cam", 2.0))
    L, eb = T["longueur"], T["en_but"]
    CAL = {c: json.loads(seance.fichier(sid, f"calage_{c}.json").read_text(encoding="utf-8")) for c in sol.CAMS}
    tache.progres(0.02, "Lecture des détections…")
    DET = {c: np.array(json.loads(seance.fichier(sid, f"detections_{c}.json").read_text(encoding="utf-8")), float)
           for c in sol.CAMS}
    if any(len(DET[c]) == 0 for c in DET):
        raise ValueError("Il faut d'abord la détection des joueurs sur les deux caméras.")
    u0 = {c: CAL[c]["u0"] for c in CAL}
    cams_de = lambda x: {"cam1": Camera(x[:11], u0["cam1"]), "cam2": Camera(x[11:], u0["cam2"])}
    x0 = np.r_[_onze(CAL["cam1"]["p"]), _onze(CAL["cam2"]["p"])]
    avant = {c: Camera.depuis(CAL[c]) for c in CAL}
    tache.progres(0.08, "Recherche des personnes vues par les deux caméras…")
    P = _apparier(avant, DET, T)
    if len(P) < 200:
        raise ValueError("Trop peu de personnes vues par les deux caméras à la fois pour affiner le calage.")
    garde = lambda p: (p[0] // 60) % 5 == 0                    # 1 minute sur 5 sert seulement à vérifier
    verif = [p for p in P if garde(p)]
    e_avant = _ecart(verif, avant, DET)
    # instants où les deux équipes sont alignées sur leurs lignes d'en-but (avant les pulls)
    B = points.bords_par_instant(sid)
    alig = sorted(t for t, (f, n) in B.items() if f >= 0.9 and n >= 6)
    alig = set(alig[:: max(1, len(alig) // 80)])
    PU = {c: np.where(np.isin(np.round(DET[c][:, 0] * 2) / 2, list(alig)))[0] for c in DET}
    rng = np.random.default_rng(0)
    # garde-fou : les caméras ne s'éloignent pas trop du calage de l'utilisateur (quelques mètres, quelques degrés)
    ech = np.array([3, 3, 1, 0.3, 0.3, 0.15, 0, 300, 0.4, 0.4, 100] * 2, float)
    ech[6], ech[17] = 0.25 * x0[6], 0.25 * x0[17]

    def residus(x, paires):
        cams = cams_de(x)
        a = cams["cam1"].pixel_vers_sol(_pieds(DET["cam1"][[p[1] for p in paires]]))
        b = cams["cam2"].pixel_vers_sol(_pieds(DET["cam2"][[p[2] for p in paires]]))
        r = [np.clip((a - b).ravel(), -20, 20)]
        for c in sol.CAMS:
            cam, M = cams[c], CAL[c].get("main") or {}
            if M.get("ancres"):
                uv = np.array([[q["u"], q["v"]] for q in M["ancres"]])
                XY = np.array([[q["X"], q["Y"]] for q in M["ancres"]])
                r.append(np.clip((cam.pixel_vers_sol(uv) - XY).ravel(), -20, 20) * POIDS_REPERES)
            if M.get("epingles"):
                g = cam.pixel_vers_sol(np.array([[q["u"], q["v"]] for q in M["epingles"]]))
                r.append(np.clip([g[i, 0 if q["axe"] == "X" else 1] - q["val"] for i, q in enumerate(M["epingles"])],
                                 -20, 20) * POIDS_EPINGLES)
            if len(PU[c]):
                g = cam.pixel_vers_sol(_pieds(DET[c][PU[c]]))
                lx = np.where(g[:, 0] < L / 2, eb, L - eb)
                pres = (g[:, 1] > 0) & (g[:, 1] < T["largeur"]) & (np.abs(g[:, 0] - lx) < 5)
                r.append(np.where(pres, g[:, 0] - lx, 0) * POIDS_LIGNES)
            r.append([(cam.C[2] - h0) / HAUTEUR_TOL])
        r.append((x - x0) / ech)
        return np.concatenate([np.ravel(v) for v in r])

    x = x0.copy()
    for tour in range(2):
        tache.progres(0.2 + 0.35 * tour, f"Ajustement des deux caméras ({tour + 1}/2)…")
        app = [p for p in P if not garde(p)]
        sous = [app[i] for i in rng.choice(len(app), min(NB_PAIRES, len(app)), replace=False)]
        x = least_squares(residus, x, args=(sous,), loss="soft_l1", f_scale=0.5, x_scale="jac", max_nfev=300).x
        P = _apparier(cams_de(x), DET, T)                       # avec le meilleur calage, on retrouve plus de paires
        verif = [p for p in P if garde(p)] or verif
    apres = cams_de(x)
    e_apres = _ecart(verif, apres, DET)
    res = {"ecart_avant": round(e_avant, 2), "ecart_apres": round(e_apres, 2), "paires": len(P)}
    if e_apres > 0.85 * e_avant:
        res["applique"] = False
        tache.message = f"Pas d'amélioration nette ({e_avant:.2f} m → {e_apres:.2f} m) : calage inchangé"
        return res
    for i, c in enumerate(sol.CAMS):
        f = seance.fichier(sid, f"calage_{c}.json")
        shutil.copyfile(f, seance.fichier(sid, f"calage_{c}_avant_affinage.json"))
        d = dict(CAL[c])
        d["p"] = [float(v) for v in x[11 * i:11 * i + 11]]
        d.pop("correction", None)                                # la correction locale suivait l'ancien calage
        d["affinage"] = res
        d["qualite"] = "affiné avec les joueurs"
        f.write_text(json.dumps(d), encoding="utf-8")
    res["applique"] = True
    tache.message = f"Écart entre les deux caméras : {e_avant:.2f} m → {e_apres:.2f} m"
    return res


def annuler(sid):
    for c in sol.CAMS:
        b = seance.fichier(sid, f"calage_{c}_avant_affinage.json")
        if not b.exists():
            raise ValueError("Pas d'ancien calage à remettre.")
    for c in sol.CAMS:
        b = seance.fichier(sid, f"calage_{c}_avant_affinage.json")
        shutil.copyfile(b, seance.fichier(sid, f"calage_{c}.json"))
        b.unlink()
    return {"ok": True}
