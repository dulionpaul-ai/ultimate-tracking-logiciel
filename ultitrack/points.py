# Découpage en points : au début d'un point, chaque équipe est alignée sur sa ligne d'en-but
# (une équipe d'un côté, l'autre en face). On cherche ces moments dans la vidéo, puis l'utilisateur
# valide ou corrige la liste.
import json, numpy as np
from . import seance, sol


def pulls(sid):
    """Instants où les équipes quittent leur alignement sur les lignes d'en-but (le pull), et la fin des données."""
    s = seance.lire(sid)
    T, N = s["terrain"], int(s["joueurs_par_equipe"])
    L, e = T["longueur"], T["en_but"]
    G = sol.charger(sid)
    poscams = sol.position_cameras(sid)
    par_t = {}
    for g in G:
        if sol.garder(g[0], g[2], g[3], poscams, T):
            par_t.setdefault(round(g[1] * 2) / 2, []).append((g[2], g[3]))   # par demi-seconde
    instants = sorted(par_t)
    aligne = []
    for t in instants:
        P = np.array(par_t[t])
        gauche = np.sum(P[:, 0] < e + 3)
        droite = np.sum(P[:, 0] > L - e - 3)
        milieu = np.sum((P[:, 0] > e + 6) & (P[:, 0] < L - e - 6))
        # chaque observation compte une fois par caméra qui voit le joueur : on tolère des doublons
        aligne.append(gauche >= N - 1 and droite >= N - 1 and milieu <= 2)
    # un début de point = fin d'une période d'alignement (le moment où le jeu part)
    debuts = []
    for i, t in enumerate(instants):
        if aligne[i] and (i + 1 == len(instants) or not aligne[i + 1]):
            # on remonte au début de cette période pour la durée d'alignement
            j = i
            while j > 0 and aligne[j - 1]:
                j -= 1
            if not debuts or t - debuts[-1] > 20:
                debuts.append(t)
    return debuts, instants


def proposer(sid):
    debuts, instants = pulls(sid)
    fin_video = instants[-1] if instants else 0
    pts = []
    for k, d in enumerate(debuts):
        f = debuts[k + 1] - 5 if k + 1 < len(debuts) else fin_video
        pts.append({"debut": round(d, 1), "fin": round(max(d + 5, f), 1)})
    if not pts and instants:
        pts = [{"debut": instants[0], "fin": fin_video}]
    return pts


def lire(sid):
    f = seance.fichier(sid, "points.json")
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def ecrire(sid, pts):
    pts = sorted(({"debut": round(float(p["debut"]), 1), "fin": round(float(p["fin"]), 1)} for p in pts),
                 key=lambda p: p["debut"])
    for p in pts:
        if p["fin"] <= p["debut"] + 2:
            raise ValueError("Un point doit durer plus de 2 secondes")
    seance.fichier(sid, "points.json").write_text(json.dumps(pts), encoding="utf-8")
    return pts


def bords_par_instant(sid, pas=0.5):
    """Pour chaque instant (toutes les 0,5 s) : part des personnes vues sur le terrain qui sont
    près d'une ligne d'en-but (0 si l'une des deux lignes est vide), et leur nombre.
    Avant le pull, presque tout le monde y est. Chaque joueur peut compter deux fois (deux caméras)."""
    s = seance.lire(sid)
    T = s["terrain"]
    L, e = T["longueur"], T["en_but"]
    poscams = sol.position_cameras(sid)
    par_t = {}
    for g in sol.charger(sid):
        if sol.garder(g[0], g[2], g[3], poscams, T) and -0.5 < g[3] < T["largeur"] + 0.5:
            par_t.setdefault(round(g[1] / pas) * pas, []).append(g[2])
    out = {}
    for t, X in par_t.items():
        X = np.array(X)
        g, d = np.sum(X < e + 4), np.sum(X > L - e - 4)
        # avant un pull, les DEUX lignes d'en-but sont occupées : sinon c'est un arrêt de jeu d'un seul côté
        out[t] = ((g + d) / len(X) if min(g, d) >= 3 else 0.0, len(X))
    return out


def pull_proche(B, t0, fen=10.0, pas=0.5, penalite=0.01, bornes=None):
    """Le pull le plus probable autour de t0 : l'instant où la part des joueurs près des lignes
    d'en-but chute d'un coup (avant : alignés ; après : tout le monde court). None si rien de net."""
    def moy(a, b):
        v = [B[t][0] for t in (np.arange(a / pas, b / pas + 1e-6).round() * pas).round(2) if t in B and B[t][1] >= 4]
        return np.mean(v) if len(v) >= max(2, int(0.5 * (b - a) / pas)) else None
    meilleur, tm = 0.0, None
    a, b = bornes or (t0 - fen, t0 + fen)
    t0 = round(t0 / pas) * pas                    # les instants sont rangés par pas de 0,5 s
    for t in (np.arange(round(a / pas), round(b / pas) + 1) * pas).round(2):
        avant, apres = moy(t - 2.5, t), moy(t + 2, t + 5)
        if avant is None or apres is None or avant < 0.55:
            continue
        saut = avant - apres + 0.5 * max(0.0, avant - 0.85) - penalite * abs(t - t0)   # alignement net, proche de l'estimation
        if saut > meilleur:
            meilleur, tm = saut, float(t)
    return tm if meilleur > 0.2 else None
