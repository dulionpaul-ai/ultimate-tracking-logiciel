# Données de l'écran « Qui est qui » d'un point : toutes les 0,2 s, les cadres des deux vues
# (rattachés aux joueurs suivis) et la position de chaque joueur sur le plan.
# Les cadres sont en coordonnées de l'image affichée (1280 de large, vue 1 au-dessus de la vue 2).
import json, numpy as np
from scipy.optimize import linear_sum_assignment
from . import seance, sol, video, suivi

LARG = 1280
PAS = 0.2


def preparer(sid, k):
    s = seance.lire(sid)
    T = s["terrain"]
    inf = video.infos(s["video"])
    ech = LARG / inf["largeur"]
    cpx = int(round(s["coupure"] * inf["hauteur"]))
    J = json.loads((suivi.dossier_point(sid, k) / "suivi.json").read_text(encoding="utf-8"))
    S = suivi.saisies(sid, k)
    poscams = sol.position_cameras(sid)
    G = {}
    for g in sol.charger(sid):
        G.setdefault(round(g[1], 1), []).append(g)
    t0, n = J[0]["t0"], len(J[0]["x"])
    frames = []
    for i in range(0, n, int(round(PAS / suivi.DT))):
        t = round(t0 + i * suivi.DT, 1)
        P = np.array([[j["x"][i], j["y"][i]] for j in J])
        B = []
        for cam, v, off in (("cam1", "T", 0), ("cam2", "B", cpx)):
            L = [g for g in G.get(t, []) if g[0] == cam and -1.5 < g[2] < T["longueur"] + 1.5 and -1.5 < g[3] < T["largeur"] + 1.5]
            a = [-1] * len(L)
            if L:
                C = np.array([[np.hypot(p[0] - g[2], p[1] - g[3]) for g in L] for p in P])
                tol = np.array([1.5 + 0.2 * max(0, np.hypot(g[2] - poscams[cam][0], g[3] - poscams[cam][1]) - 14) for g in L])
                A, Bi = linear_sum_assignment(np.where(C < tol[None], C, 1e3))
                for p, q in zip(A, Bi):
                    if C[p, q] < tol[q]:
                        a[q] = int(p) + 1
                for c in S["corrections"].values():   # corrections déjà intégrées au suivi
                    if abs(c["t"] - t) > 1e-6 or c["v"] != v or c.get("joueur", 0) <= 0:
                        continue
                    for q, g in enumerate(L):
                        if abs(g[2] - c["gx"]) < .06 and abs(g[3] - c["gy"]) < .06:
                            a = [-1 if x == c["joueur"] else x for x in a]
                            a[q] = c["joueur"]
            for g, pl in zip(L, a):
                x1, y1, x2, y2 = g[8:12]
                B.append([round(x1 * ech), round((y1 + off) * ech), round(x2 * ech), round((y2 + off) * ech), pl, v, g[2], g[3]])
        frames.append({"t": t, "b": B, "p": [[round(j["x"][i], 1), round(j["y"][i], 1), j["vu"][i]] for j in J]})
    out = {"joueurs": [{"n": j["joueur"], "team": j["team"]} for j in J], "frames": frames,
           "echelle": ech, "coupure_px": cpx, "W": LARG, "H": round(inf["hauteur"] * ech), "cy": round(cpx * ech),
           "terrain": T}
    (suivi.dossier_point(sid, k) / "qq.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    return out
