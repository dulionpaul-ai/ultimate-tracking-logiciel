# Suivi des joueurs d'un point, sur le plan du terrain.
# - au début du point, chaque équipe est alignée sur sa ligne : les N plus à gauche et les N plus à droite
# - l'équipe au maillot le plus clair = « clair », l'autre = « foncé »
# - chaque caméra ne compte que pour son côté du terrain ; dans la bande commune, les deux vues
#   d'une même personne sont fusionnées (la plus proche pèse plus)
# - chaque joueur retient la couleur de son maillot (par caméra) pour ne pas confondre les équipes
# - les corrections de l'utilisateur (page Qui est qui) sont imposées à leur instant et le suivi repart de là
# - à la fin : anti-sauts + lissage selon la confiance (lissage.py)
import json, numpy as np
from scipy.optimize import linear_sum_assignment
from . import seance, sol, lissage, equipes

DT = 0.1
JOURNAL = None          # pour les essais : (joueur, équipe, probabilité d'être de son équipe) à chaque rattachement


def dossier_point(sid, k):
    d = seance.dossier(sid) / f"point_{k + 1:02d}"
    d.mkdir(exist_ok=True)
    return d


def saisies(sid, k):
    f = dossier_point(sid, k) / "saisies.json"
    s = {}
    if f.exists():
        b = f.read_bytes()
        try:
            s = json.loads(b.decode("utf-8"))
        except UnicodeDecodeError:                 # fichier écrit par la version 0.2/0.3 sous Windows
            s = json.loads(b.decode("cp1252"))
    for c in ("joueurs", "corrections", "points"):
        s.setdefault(c, {})
    s.setdefault("equipes", {"C": "Maillots clairs", "F": "Maillots foncés"})
    return s


def observations(G, t, poscams, terrain):
    """Les personnes vues à l'instant t, une seule fois même si les deux caméras les voient."""
    P = []
    for c, _, x, y, conf, b, g, r, *box in G.get(t, []):
        if not sol.garder(c, x, y, poscams, terrain):
            continue
        d = np.hypot(x - poscams[c][0], y - poscams[c][1])
        P.append([x, y, 1 / (1 + (d / 14) ** 3), c, np.array([b, g, r], float), d])
    P.sort(key=lambda p: -p[2])
    used = [0] * len(P)
    out = []
    for i, p in enumerate(P):
        if used[i]:
            continue
        used[i] = 1
        grp = [p]
        for j, q in enumerate(P):
            if not used[j] and q[3] != p[3] and np.hypot(p[0] - q[0], p[1] - q[1]) < 3:
                used[j] = 1
                grp.append(q)
                break
        W = sum(q[2] for q in grp)
        out.append({"x": sum(q[0] * q[2] for q in grp) / W, "y": sum(q[1] * q[2] for q in grp) / W,
                    "col": {q[3]: q[4] for q in grp}, "dist": {q[3]: q[5] for q in grp}})
    res = []
    for o in out:
        if all(np.hypot(o["x"] - r["x"], o["y"] - r["y"]) > 0.6 for r in res):
            res.append(o)
    return res


def forces(sid, k, cams):
    """Corrections et cadres posés par l'utilisateur → positions imposées {instant: [ {joueur, gx, gy} ]}."""
    S = saisies(sid, k)
    out = {}
    for c in S["corrections"].values():
        out.setdefault(round(c["t"], 1), []).append({"joueur": c["joueur"], "gx": c["gx"], "gy": c["gy"]})
    q = dossier_point(sid, k) / "qq.json"
    Q = json.loads(q.read_text(encoding="utf-8")) if q.exists() else None
    for p in S["points"].values():
        if p.get("joueur", 0) <= 0 or not Q:
            continue
        gx = gy = None
        if not p.get("bh"):                         # clic dans un cadre détecté : position de ce cadre
            fr = next((f for f in Q["frames"] if abs(f["t"] - p["t"]) < 1e-6), None)
            B = [b for b in (fr["b"] if fr else []) if b[5] == p["v"] and b[0] <= p["x"] <= b[2] and b[1] <= p["y"] <= b[3]]
            if B:
                b = min(B, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                gx, gy = b[6], b[7]
        if gx is None:
            cam = "cam1" if p["v"] == "T" else "cam2"
            u = p["x"] / Q["echelle"]
            v = p["y"] / Q["echelle"] - (Q["coupure_px"] if p["v"] == "B" else 0)
            gx, gy = map(float, cams[cam].pixel_vers_sol([[u, v]])[0])
        out.setdefault(round(p["t"], 1), []).append({"joueur": p["joueur"], "gx": gx, "gy": gy})
    return out


CHAINE = 10.0           # une correction vaut jusqu'à 10 s avant et après (ou jusqu'au premier croisement)


def chaine(G, t0, x, y, sens, poscams, T, tmin, tmax, duree=CHAINE):
    """Suit une personne à partir de (x, y) à l'instant t0, vers le futur (sens = 1) ou le passé (-1),
    tant qu'il n'y a aucun doute : on s'arrête dès que quelqu'un d'autre passe tout près (croisement)
    ou si on la perd plus d'une demi-seconde."""
    p, v, perdu, out = np.array([x, y], float), np.zeros(2), 0, []
    for s in range(1, int(round(duree / DT)) + 1):
        t = round(t0 + sens * s * DT, 1)
        if t < tmin - 1e-6 or t > tmax + 1e-6:
            break
        Ob = [np.array([o["x"], o["y"]]) for o in observations(G, t, poscams, T)]
        pr = p + v * DT * (1 + perdu)
        d = sorted((float(np.hypot(*(q - pr))), i) for i, q in enumerate(Ob))
        d1 = d[0][0] if d else 99.0
        d2 = d[1][0] if len(d) > 1 else 99.0
        if d1 < 1.2 and d2 < 1.6:
            break                                           # croisement : on ne sait plus qui est qui
        if d1 < 1.2:
            q = Ob[d[0][1]]
            v = 0.6 * v + 0.4 * (q - p) / (DT * (1 + perdu))
            p, perdu = q, 0
            out.append((t, float(q[0]), float(q[1])))
        else:
            perdu += 1
            if perdu > 5:
                break
    return out


def prolonger(FORCE, G, poscams, T, times):
    """Chaque correction de l'utilisateur est étendue avant et après : la même personne, suivie sans doute
    possible, porte le même nom (ou « personne »). Les corrections faites à la main restent prioritaires."""
    plages = []                                             # pour l'écran : jusqu'où vaut chaque correction
    if not times:
        return FORCE, plages
    out = {t: list(L) for t, L in FORCE.items()}
    for t0, L in sorted(FORCE.items()):
        for c in L:
            de = a = t0
            for sens in (1, -1):
                for t, x, y in chaine(G, t0, c["gx"], c["gy"], sens, poscams, T, times[0], times[-1]):
                    E = out.setdefault(t, [])
                    if any(e["joueur"] == c["joueur"] or np.hypot(e["gx"] - x, e["gy"] - y) < 1.2 for e in E):
                        break                               # une autre correction prend le relais
                    E.append({"joueur": c["joueur"], "gx": x, "gy": y, "chaine": True})
                    de, a = min(de, t), max(a, t)
            plages.append({"joueur": c["joueur"], "t": t0, "de": de, "a": a})
    return out, plages


def suivre(tache, sid, k):
    s = seance.lire(sid)
    T, N = s["terrain"], int(s["joueurs_par_equipe"])
    pt = json.loads(seance.fichier(sid, "points.json").read_text(encoding="utf-8"))[k]
    cams = sol.cameras(sid)
    poscams = {c: cam.C[:2] for c, cam in cams.items()}
    tache.progres(0.02, "Lecture des détections…")
    G = {}
    for g in sol.charger(sid):
        G.setdefault(round(g[1], 1), []).append(g)
    times = [t for t in sorted(G) if pt["debut"] - 1e-6 <= t <= pt["fin"] + 1e-6]
    if not times:
        raise ValueError("Pas de détection dans ce point : la détection a-t-elle tourné sur ce passage ?")
    FORCE, plages = prolonger(forces(sid, k, cams), G, poscams, T, times)
    (dossier_point(sid, k) / "propagation.json").write_text(json.dumps(plages), encoding="utf-8")
    ME = equipes.apprendre(sid, G, poscams, T)

    def p_clair(o):
        if "pc" not in o:
            o["pc"] = equipes.proba_clair(ME, {v: (o["dist"][v], c) for v, c in o["col"].items()})
        return o["pc"]
    # personnes immobiles pendant tout le point (spectateurs, arbitre, sac…) : pas des joueurs
    occ = {}
    for t in times:
        for o in observations(G, t, poscams, T):
            occ.setdefault((round(o["x"] / 1.5), round(o["y"] / 1.5)), set()).add(t)
    def immobile(o):
        # seulement au bord ou hors du terrain : sur le terrain, une équipe peut rester longtemps sur sa ligne
        if 1.5 < o["x"] < T["longueur"] - 1.5 and 1.5 < o["y"] < T["largeur"] - 1.5:
            return False
        cx, cy = round(o["x"] / 1.5), round(o["y"] / 1.5)
        vus = set().union(*(occ.get((cx + a, cy + b), set()) for a in (-1, 0, 1) for b in (-1, 0, 1)))
        return len(vus) > 0.6 * len(times)
    # départ : les N les plus à gauche et les N les plus à droite (chaque équipe sur sa ligne)
    O, meilleur = [], []
    for t in times[:30]:                                      # les 3 premières secondes
        O = sorted((o for o in observations(G, t, poscams, T) if not immobile(o)), key=lambda o: o["x"])
        if len(O) > len(meilleur):
            meilleur = O
        if len(O) >= 2 * N:
            break
    O = meilleur
    if len(O) < 2 * N - 2:
        raise ValueError(f"Seulement {len(O)} joueurs vus au début du point (il en faut au moins {2 * N - 2}). "
                         "Choisis un début de point où tout le monde est visible.")
    # chaque équipe sur sa moitié ; s'il manque 1 ou 2 joueurs (cachés derrière un autre), on les pose
    # sur la ligne de leur équipe : ils seront rattachés à la première personne libre qui apparaît
    mi = T["longueur"] / 2
    gauche, droite = [o for o in O if o["x"] < mi][:N], [o for o in O if o["x"] >= mi][-N:]
    absents = set()
    for grp, x0 in ((gauche, T["en_but"]), (droite, T["longueur"] - T["en_but"])):
        if not grp:
            raise ValueError("Une équipe n'est pas visible au début du point : vérifie le début du point.")
        while len(grp) < N:
            fantome = {"x": float(np.mean([o["x"] for o in grp])) if grp else x0, "y": T["largeur"] / 2,
                       "col": {v: c.copy() for v, c in grp[0]["col"].items()}}
            absents.add(id(fantome))
            grp.append(fantome)
    lum = lambda grp: np.mean([np.mean([c.mean() for c in o["col"].values()]) for o in grp if id(o) not in absents])
    clairs, fonces = (gauche, droite) if lum(gauche) > lum(droite) else (droite, gauche)
    clairs.sort(key=lambda o: o["y"]); fonces.sort(key=lambda o: o["y"])
    O = clairs + fonces                                       # clairs = 1..N, foncés = N+1..2N
    team = ["clair"] * N + ["foncé"] * N
    n = 2 * N
    pos = np.array([[o["x"], o["y"]] for o in O]); vel = np.zeros((n, 2)); lost = np.zeros(n)
    jamais = np.array([id(o) in absents for o in O])          # pas encore vu : peut être rattaché de loin
    colm = [dict(o["col"]) for o in O]
    tr = [[] for _ in range(n)]

    def coldist(i, o):
        d = [np.linalg.norm(colm[i][v] - c) for v, c in o["col"].items() if v in colm[i]]
        return min(d) if d else None

    for it, t in enumerate(times):
        pred = pos + vel * DT
        Ob = observations(G, t, poscams, T)
        forced = {}
        for c in FORCE.get(round(t, 1), []):
            for o in Ob:
                if np.hypot(o["x"] - c["gx"], o["y"] - c["gy"]) < 1.2:
                    o["pris"] = 1
            if 0 < c["joueur"] <= n:
                forced[c["joueur"] - 1] = (np.array([c["gx"], c["gy"]]), 1 if c.get("chaine") else 2)
        Ob = [o for o in Ob if not o.get("pris")]
        m = {}
        free = [i for i in range(n) if i not in forced]
        if Ob and free:
            C = np.zeros((len(free), len(Ob)))
            for a, i in enumerate(free):
                for b, o in enumerate(Ob):
                    d = np.hypot(pred[i][0] - o["x"], pred[i][1] - o["y"])
                    cd = coldist(i, o)
                    d += 0 if cd is None else min(cd, 120) / 160
                    pc = p_clair(o)
                    if pc is None:                       # pas de modèle d'équipes : ancienne règle
                        L = np.mean([c.mean() for c in o["col"].values()])
                        if (team[i] == "clair" and L < 95) or (team[i] == "foncé" and L > 170):
                            d += 1.5
                    else:
                        pe = pc if team[i] == "clair" else 1 - pc
                        # maillot de l'autre équipe sans aucun doute : interdit (même pour un joueur fantôme)
                        d = 1e3 if pe < 0.03 else d - 0.5 * np.log(max(pe, 0.03))
                    C[a, b] = d
            gate = np.array([40.0 if jamais[i] else 2.0 + 0.8 * min(lost[i], 5) for i in free])
            for a, i in enumerate(free):
                if jamais[i]:
                    C[a] += 5                                 # seulement si personne d'autre ne prend cette personne
            A, B = linear_sum_assignment(np.where(C < gate[:, None], C, 1e3))
            m = {free[a]: Ob[b] for a, b in zip(A, B) if C[a, b] < gate[a]}
            if JOURNAL is not None:
                for i, o in m.items():
                    pc = p_clair(o)
                    JOURNAL.append((k, i, team[i], None if pc is None else (pc if team[i] == "clair" else 1 - pc)))
        for i in range(n):
            if i in forced:
                new, ok = forced[i]                        # 2 = posé par l'utilisateur (gardé tel quel), 1 = déduit de sa correction
                vel[i] = 0.6 * vel[i] + 0.4 * (new - pos[i]) / (DT * (1 + lost[i])) if ok == 1 else 0
                pos[i] = new; lost[i] = 0; jamais[i] = False
            elif i in m:
                o = m[i]; new = np.array([o["x"], o["y"]])
                vel[i] = 0.6 * vel[i] + 0.4 * (new - pos[i]) / (DT * (1 + lost[i]))
                pos[i] = new; lost[i] = 0; ok = 1; jamais[i] = False
                for v, c in o["col"].items():
                    colm[i][v] = 0.9 * colm[i][v] + 0.1 * c if v in colm[i] else c
            else:
                pos[i] = pred[i]; vel[i] *= 0.8; lost[i] += 1; ok = 0
            tr[i].append([t, float(pos[i][0]), float(pos[i][1]), ok])
        if it % 20 == 0:
            tache.progres(0.05 + 0.75 * it / len(times), f"Suivi des joueurs : {t - times[0]:.0f} s sur {times[-1] - times[0]:.0f} s")
    tache.progres(0.82, "Nettoyage des trajectoires (sauts)…")
    out = []
    for i in range(n):
        a = np.array(tr[i])
        x, y = lissage.nettoyer(a[:, 1], a[:, 2], a[:, 3] > 0, [poscams[c] for c in poscams])
        f = a[:, 3] == 2
        x[f], y[f] = a[f, 1], a[f, 2]                          # positions données par l'utilisateur : gardées
        out.append({"joueur": i + 1, "team": team[i], "t0": float(a[0, 0]), "dt": DT,
                    "x": [round(float(v), 2) for v in x], "y": [round(float(v), 2) for v in y],
                    "vu": [int(min(v, 1)) for v in a[:, 3]],
                    "dist": round(float(np.sum(np.hypot(np.diff(x), np.diff(y)))))})
    (dossier_point(sid, k) / "suivi.json").write_text(json.dumps(out), encoding="utf-8")
    tache.progres(0.85, "Préparation de l'écran Qui est qui…")
    from . import qq
    qq.preparer(sid, k)
    tache.message = f"{n} joueurs suivis"
    return {"joueurs": n}
