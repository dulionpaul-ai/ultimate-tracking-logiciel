# Reconnaissance des joueurs par leur apparence.
# Pour chaque joueur suivi d'un point : une « carte d'identité » faite des couleurs du haut,
# du short et du bas des jambes (chaussettes, chaussures), lue dans la vidéo en pleine résolution.
# Les noms donnés dans « Qui est qui » sur les autres points servent d'exemples :
# on propose pour chaque joueur pas encore nommé le prénom dont la carte ressemble le plus,
# parmi les joueurs DiscIQ présents sur ce point quand on les connaît.
import json, cv2, numpy as np
from scipy.optimize import linear_sum_assignment
from . import seance, suivi, video, disciq, points

# (de, à, poids) en fraction de la hauteur du cadre. Dans une équipe tout le monde a le même maillot :
# ce sont surtout le short, les jambes (peau, collant) et les chaussures qui distinguent les joueurs.
PARTIES = {"tete": (0.0, 0.14, 0.12), "haut": (0.16, 0.46, 0.12), "bas": (0.47, 0.64, 0.26),
           "jambes": (0.64, 0.82, 0.25), "pieds": (0.82, 1.0, 0.25)}
NB_INSTANTS = 14
MIN_H = 70           # taille minimale d'un cadre (pixels de la vidéo d'origine)
SEUIL = 0.35         # au-delà, trop différent : pas de proposition
VERSION = 3


def histo(zone):
    """Histogramme de couleurs : 12 teintes (couleurs vives) + noir, gris, blanc."""
    if zone.size == 0:
        return None
    hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    vif = (s > 60) & (v > 50)
    out = np.zeros(15, np.float32)
    np.add.at(out, (h[vif] / 15).astype(int) % 12, 1)
    terne = ~vif
    out[12] = np.sum(terne & (v < 70))
    out[13] = np.sum(terne & (v >= 70) & (v < 170))
    out[14] = np.sum(terne & (v >= 170))
    t = out.sum()
    return out / t if t else None


def carte(im, x1, y1, x2, y2):
    """Carte d'un cadre : un histogramme par partie du corps (centre du cadre seulement, pour éviter le sol)."""
    w, h = x2 - x1, y2 - y1
    cx1, cx2 = int(x1 + 0.25 * w), int(x2 - 0.25 * w)
    out = {}
    for nom, (a, b, _) in PARTIES.items():
        z = im[max(0, int(y1 + a * h)):int(y1 + b * h), max(0, cx1):cx2]
        hi = histo(z)
        if hi is None:
            return None
        out[nom] = hi
    return out


def distance(A, B):
    """0 = identiques, 1 = rien à voir (distance de Bhattacharyya, moyenne pondérée des parties)."""
    d = 0.0
    for nom, (_, _, poids) in PARTIES.items():
        d += poids * np.sqrt(max(0.0, 1 - float(np.sum(np.sqrt(np.asarray(A[nom]) * np.asarray(B[nom]))))))
    return d


def moyenne(L):
    return {nom: (np.mean([c[nom] for c in L], 0)).tolist() for nom in PARTIES}


def _isole(b, B):
    """Le cadre ne touche aucun autre cadre de la même vue (sinon les couleurs se mélangent)."""
    for o in B:
        if o is b or o[5] != b[5]:
            continue
        if o[0] < b[2] and b[0] < o[2] and o[1] < b[3] and b[1] < o[3]:
            return False
    return True


def cartes_du_point(sid, k, tache=None, t_min=None, t_max=None):
    """{numéro: carte moyenne} pour les joueurs du point k (gardé en cache dans le dossier du point)."""
    d = suivi.dossier_point(sid, k)
    fq, fc = d / "qq.json", d / "apparence.json"
    if not fq.exists():
        return {}
    cle = [VERSION, fq.stat().st_mtime, t_min, t_max]
    if fc.exists():
        c = json.loads(fc.read_text(encoding="utf-8"))
        if c.get("cle") == cle:
            return {int(n): v for n, v in c["cartes"].items()}
    Q = json.loads(fq.read_text(encoding="utf-8"))
    s = seance.lire(sid)
    ech = Q["echelle"]
    F = [f for f in Q["frames"] if (t_min is None or f["t"] >= t_min) and (t_max is None or f["t"] <= t_max)]
    # pour chaque joueur, les instants où il est seul dans son cadre
    bons = {}
    for i, f in enumerate(F):
        for b in f["b"]:
            if b[4] > 0 and (b[3] - b[1]) / ech >= MIN_H and _isole(b, f["b"]):
                bons.setdefault(b[4], []).append(i)
    # on choisit des instants répartis dans le point, qui servent à plusieurs joueurs à la fois
    choix = set()
    for n, L in bons.items():
        for j in np.linspace(0, len(L) - 1, min(len(L), 4)).round().astype(int):
            choix.add(L[j])
    choix = sorted(choix)
    if len(choix) > NB_INSTANTS * 2:
        choix = [choix[j] for j in np.linspace(0, len(choix) - 1, NB_INSTANTS * 2).round().astype(int)]
    vues = {}
    for m, i in enumerate(choix):
        if tache:
            tache.progres(m / max(1, len(choix)))
        im = video.image(s["video"], F[i]["t"])
        for b in F[i]["b"]:
            if b[4] > 0 and (b[3] - b[1]) / ech >= MIN_H and _isole(b, F[i]["b"]):
                c = carte(im, *(v / ech for v in b[:4]))
                if c:
                    vues.setdefault(b[4], []).append(c)
    cartes = {n: {**moyenne(L), "vues": len(L)} for n, L in vues.items() if len(L) >= 2}
    fc.write_text(json.dumps({"cle": cle, "cartes": cartes}), encoding="utf-8")
    return cartes


def equipe(S, n, J):
    return (S["joueurs"].get(str(n)) or {}).get("team") or ("C" if J[n - 1]["team"] == "clair" else "F")


def exemples(sid, sauf, tache=None):
    """Cartes des joueurs déjà nommés dans les autres points : {nom: {"cartes": [...], "equipe": C/F}}."""
    P = points.lire(sid) or []
    out = {}
    for k in range(len(P)):
        if k == sauf:
            continue
        S = suivi.saisies(sid, k)
        noms = {int(n): v for n, v in S["joueurs"].items() if (v.get("name") or "").strip()}
        if not noms or not (suivi.dossier_point(sid, k) / "qq.json").exists():
            continue
        if tache:
            tache.message = f"Lecture des joueurs nommés du point {k + 1}…"
        C = cartes_du_point(sid, k)
        for n, v in noms.items():
            if n in C:
                e = out.setdefault(v["name"].strip().lower(), {"nom": v["name"].strip(), "cartes": [], "equipe": v.get("team")})
                e["cartes"].append(C[n])
    return out


def proposer(tache, sid, k):
    """Propositions de noms pour les joueurs pas encore nommés du point k."""
    tache.progres(0, "Lecture des joueurs nommés…")
    E = exemples(sid, k, tache)
    if not E:
        raise ValueError("Il faut d'abord nommer les joueurs d'au moins un autre point : "
                         "le logiciel apprend leur apparence à partir de tes noms.")
    tache.progres(0.5, "Lecture des joueurs de ce point…")
    C = cartes_du_point(sid, k)
    S = suivi.saisies(sid, k)
    Q = json.loads((suivi.dossier_point(sid, k) / "qq.json").read_text(encoding="utf-8"))
    J = Q["joueurs"]
    pris = {(v.get("name") or "").strip().lower() for v in S["joueurs"].values() if (v.get("name") or "").strip()}
    # joueurs DiscIQ : ceux du match qui ne sont pas sur ce point sont exclus
    dq, d = disciq.du_point(sid, k), disciq.lire(sid)
    exclus = set()
    if dq and d:
        exclus = {n.lower() for n in d.get("players", [])} - {n.lower() for n in dq["joueurs"]}
    noms = [e for c, e in E.items() if c not in pris and c not in exclus]
    libres = [j["n"] for j in J if not (S["joueurs"].get(str(j["n"])) or {}).get("name") and j["n"] in C]
    if not noms or not libres:
        return {"propositions": [], "message": "Rien à proposer : tous les joueurs reconnaissables ont déjà un nom."}
    M = np.full((len(libres), len(noms)), 9.0)
    for a, n in enumerate(libres):
        for b, e in enumerate(noms):
            if e["equipe"] and e["equipe"] != equipe(S, n, J):
                continue                               # jamais un joueur de l'autre équipe
            M[a, b] = min(distance(C[n], c) for c in e["cartes"])
    A, B = linear_sum_assignment(M)
    out = []
    for a, b in zip(A, B):
        if M[a, b] > SEUIL:
            continue
        autres = np.delete(M[a], b)
        marge = float(autres.min() - M[a, b]) if autres.size else 1.0
        sur = "sûr" if M[a, b] < 0.25 and marge > 0.08 else ("probable" if marge > 0.03 else "à vérifier")
        out.append({"n": libres[a], "nom": noms[b]["nom"], "equipe": noms[b]["equipe"] or equipe(S, libres[a], J),
                    "ecart": round(float(M[a, b]), 3), "marge": round(marge, 3), "confiance": sur})
    tache.message = f"{len(out)} nom(s) proposé(s)"
    return {"propositions": sorted(out, key=lambda p: p["n"])}


# ---------- photos des joueurs d'un point (écran « Joueurs ») ----------
PHOTOS_POINT = 4


def _colle(planche, vu, r, col, im, b, ech):
    x1, y1, x2, y2 = (int(round(v / ech)) for v in b[:4])
    z = im[max(0, y1):y2, max(0, x1):x2]
    if z.size:
        planche[160 * r:160 * r + 160, 64 * col:64 * col + 64] = cv2.resize(z, (64, 160), interpolation=cv2.INTER_AREA)
        vu[r][col] = True


def photos_point(sid, k):
    """4 photos de chaque joueur suivi du point k : au pull (alignés, bien séparés) puis pendant le point.
    Renvoie {"joueurs": [{"n", "team", "photos": [vrai/faux]}], "v": clé} ; l'image est dans joueurs_photos.jpg
    (une ligne par joueur, une colonne par instant, 64 × 160 chacune)."""
    d = suivi.dossier_point(sid, k)
    fq = d / "qq.json"
    if not fq.exists():
        return None
    cle = [2, fq.stat().st_mtime]
    fj, fi = d / "joueurs_photos.json", d / "joueurs_photos.jpg"
    if fj.exists() and fi.exists():
        c = json.loads(fj.read_text(encoding="utf-8"))
        if c.get("cle") == cle:
            return c
    Q = json.loads(fq.read_text(encoding="utf-8"))
    s = seance.lire(sid)
    ech, F, J = Q["echelle"], Q["frames"], Q["joueurs"]
    if not F:
        return None
    ligne = {j["n"]: i for i, j in enumerate(J)}
    planche = np.full((160 * len(J), 64 * PHOTOS_POINT, 3), 235, np.uint8)
    vu = [[False] * PHOTOS_POINT for _ in J]
    proche = lambda c: min(range(len(F)), key=lambda i: abs(F[i]["t"] - c))
    t0 = F[0]["t"]
    # colonne 0 (au pull) : pour chaque joueur, le premier instant des 3 premières secondes où il est seul ;
    # à défaut, son plus grand cadre même collé à un voisin. Colonnes 1-3 : à 20 %, 45 % et 70 % du point.
    colonnes = [[proche(t0 + d) for d in (0.5, 1.0, 1.5, 2.0, 3.0)]] + [[int(len(F) * f)] for f in (0.2, 0.45, 0.7)]
    for col, instants in enumerate(colonnes):
        secours = {}
        for i in dict.fromkeys(instants):
            f = F[i]
            manque = [n for n in ligne if not vu[ligne[n]][col]]
            if not manque:
                break
            try:
                im = video.image(s["video"], f["t"])
            except Exception:
                continue
            meilleur = {}
            for b in f["b"]:
                if b[4] in manque:
                    seul = _isole(b, f["b"])
                    h = b[3] - b[1]
                    if seul and h > meilleur.get(b[4], (0,))[0]:
                        meilleur[b[4]] = (h, b)
                    if h > secours.get(b[4], (0, None, None))[0]:
                        secours[b[4]] = (h, b, im)
            for n, (_, b) in meilleur.items():
                _colle(planche, vu, ligne[n], col, im, b, ech)
        for n, (_, b, im) in secours.items():
            if not vu[ligne[n]][col]:
                _colle(planche, vu, ligne[n], col, im, b, ech)
    ok, buf = cv2.imencode(".jpg", planche, [cv2.IMWRITE_JPEG_QUALITY, 85])
    fi.write_bytes(buf.tobytes())
    c = {"cle": cle, "v": int(fq.stat().st_mtime), "joueurs": [{"n": j["n"], "team": "C" if j["team"] == "clair" else "F",
                                                                 "photos": vu[r]} for r, j in enumerate(J)]}
    fj.write_text(json.dumps(c), encoding="utf-8")
    return c
