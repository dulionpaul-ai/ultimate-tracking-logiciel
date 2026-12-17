# Calage guidé : l'utilisateur clique des repères du terrain dans une vue (coins, lignes de zone, plots…)
# et quelques points le long des lignes. On cherche la caméra (position, angle, objectif) qui
# fait tomber ces repères au bon endroit.
import json, numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from .modele import Camera, correction_locale


def repere_terrain(terrain):
    """Les repères proposés à l'utilisateur, d'après les dimensions du terrain."""
    L, l, e = terrain["longueur"], terrain["largeur"], terrain["en_but"]
    pts = []
    for X, nomX in ((0, "fond gauche"), (e, "zone gauche"), (L / 2, "milieu"), (L - e, "zone droite"), (L, "fond droit")):
        for Y, nomY in ((0, "côté caméras"), (l, "côté opposé")):
            pts.append({"X": X, "Y": Y, "nom": f"{nomX} × {nomY}"})
    lignes = []                                    # dans l'ordre où l'utilisateur les dessine
    for X, n in ((0, "Ligne de fond gauche"), (e, "Ligne de zone gauche"), (L / 2, "Ligne du milieu"),
                 (L - e, "Ligne de zone droite"), (L, "Ligne de fond droite")):
        lignes.append({"axe": "X", "val": X, "nom": n})
    lignes += [{"axe": "Y", "val": l, "nom": "Touche opposée (au fond)"}, {"axe": "Y", "val": 0, "nom": "Touche côté caméras"}]
    return {"points": pts, "lignes": lignes}


def _monde_ligne(axe, val, terrain):
    s = np.linspace(-15, max(terrain["longueur"], terrain["largeur"]) + 15, 1500)
    return np.c_[np.full_like(s, val), s] if axe == "X" else np.c_[s, np.full_like(s, val)]


def _prolonger(tr, f=0.12):
    """Un trait dessiné, prolongé un peu aux deux bouts (le dessin s'arrête souvent juste avant le croisement)."""
    tr = np.asarray(tr, float)
    if len(tr) < 2:
        return tr
    L = np.sum(np.linalg.norm(np.diff(tr, axis=0), axis=1))
    k = min(3, len(tr) - 1)
    def bout(a, b):
        d = a - b
        n = np.linalg.norm(d)
        return a + d / n * f * L if n > 0 else a
    return np.vstack([bout(tr[0], tr[k]), tr, bout(tr[-1], tr[-1 - k])])


def _croise(A, B, angle_min=20):
    """Premier croisement entre deux lignes brisées (pixels), ou None."""
    for i in range(len(A) - 1):
        p, r = A[i], A[i + 1] - A[i]
        q, s = B[:-1], B[1:] - B[:-1]
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        ok = np.abs(den) > 1e-9
        if not ok.any():
            continue
        qp = q - p
        t = np.where(ok, (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / np.where(ok, den, 1), -1)
        u = np.where(ok, (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / np.where(ok, den, 1), -1)
        j = np.where(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))[0]
        if len(j):
            k = j[0]
            sin = abs(den[k]) / (np.linalg.norm(r) * np.linalg.norm(s[k]) + 1e-9)
            if sin < np.sin(np.radians(angle_min)):
                return None                      # croisement trop rasant : imprécis, on n'en tire pas de coin
            return p + t[k] * r
    return None


def croisements(lignes):
    """Les coins du terrain trouvés là où une ligne en long croise une ligne en travers."""
    out = []
    LX = [l for l in lignes if l["axe"] == "X"]
    LY = [l for l in lignes if l["axe"] == "Y"]
    for lx in LX:
        for ly in LY:
            for ta in lx.get("traits") or []:
                if len(ta) < 2:
                    continue
                c = None
                for tb in ly.get("traits") or []:
                    if len(tb) >= 2:
                        c = _croise(_prolonger(ta), _prolonger(tb))
                        if c is not None:
                            break
                if c is not None:
                    out.append({"X": lx["val"], "Y": ly["val"], "u": float(c[0]), "v": float(c[1]),
                                "nom": f"croisement {lx.get('nom', '')} / {ly.get('nom', '')}", "auto": True})
                    break
    return out


def ajuster(largeur, hauteur_vue, points, lignes, terrain, hauteur_cam=4.0, tache=None):
    """points : [{X,Y,u,v}] ; lignes : [{axe,val,pts:[[u,v],…]}] ; pixels de la vue en pleine résolution.
    Renvoie (paramètres, rapport)."""
    pris = {(p["X"], p["Y"]) for p in points}
    points = list(points) + [c for c in croisements(lignes) if (c["X"], c["Y"]) not in pris]
    nl = sum(1 for l in lignes if len(l["pts"]) >= 2)
    if len(points) < 4 and nl < 3:
        raise ValueError("Pas assez d'informations : dessine au moins 3 lignes du terrain (ou clique 4 repères)")
    u0 = largeur / 2
    W = np.array([[p["X"], p["Y"]] for p in points], float).reshape(-1, 2)
    UV = np.array([[p["u"], p["v"]] for p in points], float).reshape(-1, 2)
    POIDS = np.array([1.5 if p.get("auto") else 3.0 for p in points]).reshape(-1, 1)  # un coin déduit d'un dessin compte moins

    def _peu(pts, n):                                         # un trait dessiné a beaucoup de points : on en garde n
        pts = np.array(pts, float)
        return pts[np.linspace(0, len(pts) - 1, min(n, len(pts))).round().astype(int)]

    def _segment(l, n):                                       # la ligne du terrain, sur sa vraie longueur (+1 m)
        s_ = np.linspace(-1, (terrain["largeur"] if l["axe"] == "X" else terrain["longueur"]) + 1, n)
        return np.c_[np.full_like(s_, l["val"]), s_] if l["axe"] == "X" else np.c_[s_, np.full_like(s_, l["val"])]
    LG = [(_segment(l, 1200), _peu(l["pts"], 60)) for l in lignes if len(l["pts"]) >= 1]
    LGc = [(_segment(l, 150), _peu(l["pts"], 15)) for l in lignes if len(l["pts"]) >= 1]   # version rapide
    echelle = largeur / 3840                                    # les poids sont pensés pour une vue 4K

    def res(p, avec_lignes=True, lg=None):
        cam = Camera(p, u0)
        r = []
        if len(W):
            pr = cam.sol_vers_pixel(W)
            bad = ~np.all(np.isfinite(pr), 1)
            pr[bad] = UV[bad] + 800 * echelle
            r += list(((pr - UV) / echelle * POIDS).ravel())
        if avec_lignes:
            for wl, obs in (lg or LG):
                uv = cam.sol_vers_pixel(wl)
                ok = np.all(np.isfinite(uv), 1) & (np.abs(uv).max(1) < 4 * largeur)
                if ok.sum() < 5:
                    r += [500] * len(obs)
                    continue
                d, _ = cKDTree(uv[ok]).query(obs)
                r += list(np.minimum(d / echelle, 500))
        r += [(p[2] - hauteur_cam) * 4]                          # la hauteur annoncée : un simple indice
        return np.array(r)

    avec_coins = len(points) >= 4
    centre = W.mean(0) if avec_coins else np.array([terrain["longueur"] / 2, terrain["largeur"] / 2])
    lo = [-60, -60, 0.5, -20, -0.4, -0.25, 300 * echelle, -0.5 * hauteur_vue, -0.6, -0.3]
    hi = [100, 80, max(7.0, hauteur_cam + 3), 20, 1.2, 0.25, 4000 * echelle, 1.5 * hauteur_vue, 1.0, 0.6]
    rng = np.random.default_rng(0)
    essais = []
    N = 120 if avec_coins else 90
    for it in range(N):
        a = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(4, 35) if avec_coins else rng.uniform(8, 40)
        C = centre + d * np.array([np.cos(a), np.sin(a)])
        vise = centre if avec_coins else centre + rng.uniform(-1, 1, 2) * [terrain["longueur"] / 4, terrain["largeur"] / 4]
        cap = np.arctan2(*(vise - C)[::-1])                     # la caméra regarde vers le terrain
        h0 = hauteur_cam if it % 2 == 0 else rng.uniform(1.0, 6.0)   # la hauteur saisie peut être fausse
        incl = np.clip(np.arctan2(h0, np.linalg.norm(vise - C)) + rng.normal(0, 0.05), 0.0, 1.0)
        p0 = [C[0], C[1], h0, cap, incl, 0, rng.uniform(700, 2400) * echelle,
              rng.uniform(0.3, 0.7) * hauteur_vue, rng.uniform(-0.2, 0.1), 0]
        p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        try:
            if avec_coins:
                r = least_squares(lambda p: res(p, False), p0, loss="soft_l1", f_scale=8, bounds=(lo, hi), max_nfev=200)
            else:
                r = least_squares(lambda p: res(p, True, LGc), p0, loss="soft_l1", f_scale=8, bounds=(lo, hi), max_nfev=60)
            essais.append((r.cost, r.x))
        except Exception:
            pass
        if tache:
            tache.progres(0.7 * (it + 1) / N, "Recherche de la position de la caméra…")
    essais.sort(key=lambda e: e[0])
    retenus = []                                   # 6 départs différents (positions de caméra éloignées d'au moins 1 m)
    for c, x in essais:
        if all(np.hypot(x[0] - y[0], x[1] - y[1]) > 1 for y in retenus):
            retenus.append(x)
        if len(retenus) == 6:
            break
    fins = []
    for k, x in enumerate(retenus):
        r = least_squares(res, x, loss="soft_l1", f_scale=6, bounds=(lo, hi), max_nfev=600)
        fins.append(r)
        if tache:
            tache.progres(0.7 + 0.3 * (k + 1) / len(retenus), "Affinage avec les lignes…")
    fins.sort(key=lambda r: r.cost)
    meilleur = fins[0]
    # Doute : d'autres positions de caméra expliquent-elles presque aussi bien les clics ?
    # Si oui, on mesure de combien elles placeraient les joueurs ailleurs (en mètres).
    cb = Camera(list(meilleur.x), u0)
    G = np.array([[x, y] for x in np.arange(0, terrain["longueur"] + .1, 2) for y in np.arange(0, terrain["largeur"] + .1, 2)], float)
    G = G[np.hypot(G[:, 0] - meilleur.x[0], G[:, 1] - meilleur.x[1]) < 26]          # la partie utile pour cette caméra
    pix = cb.sol_vers_pixel(G)
    vis = np.all(np.isfinite(pix), 1) & (pix[:, 0] > 0) & (pix[:, 0] < largeur) & (pix[:, 1] > 0) & (pix[:, 1] < hauteur_vue)
    incertitude = 0.0
    for r in fins[1:]:
        if r.cost <= meilleur.cost * 1.5 + 50 and vis.sum() > 3:
            m = Camera(list(r.x), u0).pixel_vers_sol(pix[vis])
            e = np.linalg.norm(m - G[vis], axis=1)
            e = e[np.isfinite(e)]
            if len(e):
                incertitude = max(incertitude, float(np.percentile(e, 75)))
    p = list(map(float, meilleur.x))
    cam = Camera(p, u0)
    ecarts = np.linalg.norm(cam.sol_vers_pixel(W) - UV, axis=1) / echelle if len(W) else np.zeros(0)
    med = float(np.nanmedian(ecarts)) if len(ecarts) else 0.0
    douteux = [i for i, e in enumerate(ecarts) if e > max(40, 4 * med) and not points[i].get("auto")]   # repères sans doute mal cliqués
    bons = [e for i, e in enumerate(ecarts) if i not in douteux]
    el = []                                                  # écart des traits dessinés aux lignes calculées
    for wl, obs in LG:
        uv = cam.sol_vers_pixel(wl)
        ok = np.all(np.isfinite(uv), 1)
        if ok.sum() > 1:
            el += list(cKDTree(uv[ok]).query(obs)[0] / echelle)
    tous = bons + el
    rapport = {"ecart_moyen_px4k": round(float(np.median(tous) if el else np.mean(bons)), 1), "douteux": douteux,
               "douteux_noms": [points[i].get("nom", "") for i in douteux],
               "incertitude_m": round(incertitude, 2),
               "hauteur_annoncee": hauteur_cam,
               "ecart_lignes_px4k": round(float(np.median(el)), 1) if el else None,
               "ecart_max_px4k": round(float(np.nanmax(ecarts)), 1) if len(ecarts) else None,
               "camera": {"x": round(p[0], 1), "y": round(p[1], 1), "hauteur": round(p[2], 2)},
               "ecarts": [round(float(e), 1) for e in ecarts]}
    return p, rapport


def qualite(rapport):
    """bon / moyen / mauvais / incertain (les lignes s'accordent avec plusieurs positions de caméra)."""
    e = rapport["ecart_moyen_px4k"]
    i = rapport.get("incertitude_m") or 0
    if e >= 30:
        return "mauvais"
    if i > 0.6:
        return "incertain"
    if e < 12 and i <= 0.3:
        return "bon"
    return "moyen"


def dessiner_grille(im, cam, terrain, epais=2):
    """Trace le quadrillage du terrain (tous les 2 m, lignes du terrain en épais) sur l'image de la vue."""
    L, l, e = terrain["longueur"], terrain["largeur"], terrain["en_but"]
    im = im.copy()
    k = im.shape[1] / 3840

    def trait(world, col, ep):
        uv = cam.sol_vers_pixel(world)
        for a, b in zip(uv[:-1], uv[1:]):
            if np.all(np.isfinite([*a, *b])) and np.abs([*a, *b]).max() < 4 * im.shape[1]:
                cv2.line(im, tuple(int(v) for v in a), tuple(int(v) for v in b), col, ep, cv2.LINE_AA)
    t = max(1, int(round(epais * k * 2)))
    for X in np.arange(0, L + 0.01, 2):
        trait(np.c_[np.full(60, X), np.linspace(0, l, 60)], (80, 220, 255), max(1, t // 2))
    for Y in np.arange(0, l + 0.01, 2):
        trait(np.c_[np.linspace(0, L, 150), np.full(150, Y)], (80, 220, 255), max(1, t // 2))
    for X in (0, e, L - e, L):
        trait(np.c_[np.full(60, X), np.linspace(0, l, 60)], (255, 0, 255), t * 2)
    for Y in (0, l):
        trait(np.c_[np.linspace(0, L, 150), np.full(150, Y)], (255, 0, 255), t * 2)
    trait(np.c_[np.full(60, L / 2), np.linspace(0, l, 60)], (0, 0, 255), t * 2)
    return im


# ——— Calage « à la main » : la caméra posée sur le plan, puis le quadrillage ajusté avec des poignées ———
# l'utilisateur place la caméra sur le plan (position + direction + hauteur) : on en tire un quadrillage de départ.
# Il fait ensuite glisser les croisements de lignes (ou une ligne) sur la vidéo ; à chaque geste, on
# recale la caméra en partant de la solution courante, avec un rappel doux vers la position posée
# sur le plan : peu de poignées suffisent et le calcul prend quelques centièmes de seconde.
OBJECTIF = {"f": 2350.0, "k1": 0.4, "k2": -0.2}          # ultra grand angle des téléphones, vue 4K de large


def depart(largeur, hauteur_vue, camera, vise, h):
    """Paramètres de départ d'après la caméra posée sur le plan."""
    C, V = np.array(camera, float), np.array(vise, float)
    d = max(1.0, float(np.linalg.norm(V - C)))
    cap = float(np.arctan2(V[1] - C[1], V[0] - C[0]))
    e = largeur / 3840
    return [float(C[0]), float(C[1]), float(h), cap, float(np.arctan2(h, d)), 0.0,
            OBJECTIF["f"] * e, hauteur_vue / 2, OBJECTIF["k1"], OBJECTIF["k2"]]


def croisements_terrain(terrain):
    """Les poignées : les croisements de lignes (« coin »), puis des points tous les 5 m
    (10 m sur un grand terrain) le long des touches et des lignes en travers."""
    L, l, e = terrain["longueur"], terrain["largeur"], terrain["en_but"]
    pas = 5 if L <= 60 else 10
    tx = (0, e, L / 2, L - e, L)
    out = [{"X": X, "Y": Y, "coin": True} for Y in (l, 0) for X in tx]
    out += [{"X": float(X), "Y": Y} for Y in (l, 0) for X in np.arange(pas, L, pas) if min(abs(X - t) for t in tx) > 1]
    out += [{"X": X, "Y": float(Y)} for X in tx for Y in np.arange(pas, l, pas) if l - Y > 1]
    return out


def depart_defaut(largeur, hauteur_vue, cam, terrain, h):
    """Sans plan : caméra 1 près du coin gauche, caméra 2 près du coin droit, côté caméras."""
    L, l = terrain["longueur"], terrain["largeur"]
    x = 0.05 * L if cam == "cam1" else 0.95 * L
    base = {"camera": [x, -5.0], "vise": [L / 2, 0.6 * l], "h": h}
    return base, depart(largeur, hauteur_vue, base["camera"], base["vise"], h)


def _lignes_terrain(terrain):
    L, l, e = terrain["longueur"], terrain["largeur"], terrain["en_but"]
    out = [{"axe": "X", "val": X} for X in (0, e, L / 2, L - e, L)] + [{"axe": "Y", "val": Y} for Y in (0, l)]
    return out


def _monde(axe, val, terrain, n, marge=0.0):
    if axe == "X":
        s = np.linspace(-marge, terrain["largeur"] + marge, n)
        return np.c_[np.full_like(s, val), s]
    s = np.linspace(-marge, terrain["longueur"] + marge, n)
    return np.c_[s, np.full_like(s, val)]


def recaler(largeur, hauteur_vue, p, base, ancres, epingles, terrain):
    """p : paramètres courants ; base : {camera:[x,y], h} posés sur le plan ;
    ancres : [{X,Y,u,v}] croisements placés ; epingles : [{axe,val,u,v}] points posés sur une ligne."""
    u0, e = largeur / 2, largeur / 3840
    W = np.array([[a["X"], a["Y"]] for a in ancres], float).reshape(-1, 2)
    UV = np.array([[a["u"], a["v"]] for a in ancres], float).reshape(-1, 2)
    EP = [(_monde(q["axe"], q["val"], terrain, 400, 2), np.array([q["u"], q["v"]], float)) for q in epingles]
    Cb, hb = np.array(base["camera"], float), float(base["h"])
    n = len(ancres) + len(epingles)
    # moins il y a de poignées, plus on fait confiance à ce qui a été posé sur le plan
    k_pos = {0: 6.0, 1: 3.0, 2: 1.0, 3: 0.3}.get(n, 0.08)
    k_obj = 1.0 if n < 4 else 0.3

    def res(x):
        cam = Camera(x, u0)
        r = []
        if len(W):
            pr = cam.sol_vers_pixel(W)
            bad = ~np.all(np.isfinite(pr), 1)
            pr[bad] = UV[bad] + 800 * e
            r += list(((pr - UV) / e).ravel())
        for wl, q in EP:
            uv = cam.sol_vers_pixel(wl)
            ok = np.all(np.isfinite(uv), 1)
            r.append(float(np.min(np.hypot(*(uv[ok] - q).T)) / e) if ok.sum() > 2 else 500.0)
        r += list((x[:2] - Cb) * 20 * k_pos)                  # 1 m d'écart ≈ 20 px (×k)
        r.append((x[2] - hb) * 40 * k_pos)
        r.append(x[5] * 300)                                  # caméra à peu près droite
        r += [(x[6] / e - OBJECTIF["f"]) / 40 * k_obj, (x[8] - OBJECTIF["k1"]) * 100 * k_obj,
              (x[9] - OBJECTIF["k2"]) * 100 * k_obj]
        r.append(x[10] / e / 100 * k_obj)                     # centre de l'objectif : au milieu, sauf image recadrée
        return np.array(r)

    lo = [-80, -80, 0.3, -1e3, -0.5, -0.3, 400 * e, -1.5 * hauteur_vue, -0.6, -0.6, -0.25 * largeur]
    hi = [120, 100, 15, 1e3, 1.4, 0.3, 5000 * e, 2.5 * hauteur_vue, 1.2, 0.8, 0.25 * largeur]
    p = list(p)[:11] + [0.0] * (11 - len(p))
    x0 = np.clip(np.array(p, float), np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    r = least_squares(res, x0, loss="soft_l1", f_scale=10, bounds=(lo, hi), max_nfev=300)
    if len(W) >= 4 and (len(W) > 4 or np.median(np.abs(r.fun[:2 * len(W)])) > 15):
        # assez de repères : on essaie aussi d'autres places de caméra autour du terrain (la position
        # posée au départ peut être fausse), et on garde la meilleure
        rng = np.random.default_rng(len(W))
        ctr = W.mean(0)
        for _ in range(10):
            a_ = rng.uniform(0, 2 * np.pi)
            C = ctr + rng.uniform(6, 30) * np.array([np.cos(a_), np.sin(a_)])
            hh = rng.uniform(1, 5)
            y0 = depart(largeur, hauteur_vue, C, ctr, hh) + [0.0]
            y0 = np.clip(y0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            try:
                r2 = least_squares(res, y0, loss="soft_l1", f_scale=10, bounds=(lo, hi), max_nfev=150)
                if r2.cost < r.cost * 0.8:
                    r = least_squares(res, r2.x, loss="soft_l1", f_scale=10, bounds=(lo, hi), max_nfev=300)
            except Exception:
                pass
    x = list(map(float, r.x))
    corr = correction(largeur, x, ancres, epingles, terrain)
    cam = Camera(x, u0, corr)
    ec = np.linalg.norm(Camera(x, u0).sol_vers_pixel(W) - UV, axis=1) / e if len(W) else np.zeros(0)
    return x, [round(float(v), 1) for v in ec], corr


def correction(largeur, p, ancres, epingles, terrain):
    """La petite déformation qui fait passer le quadrillage exactement par les repères posés."""
    cam = Camera(p, largeur / 2)
    src, cib = [], []
    for a in ancres:
        q = cam.sol_vers_pixel([[a["X"], a["Y"]]])[0]
        if np.all(np.isfinite(q)):
            src.append(q)
            cib.append([a["u"], a["v"]])
    for q in epingles:
        uv = cam.sol_vers_pixel(_monde(q["axe"], q["val"], terrain, 600, 3))
        ok = np.all(np.isfinite(uv), 1)
        if ok.sum() > 2:
            uv = uv[ok]
            src.append(uv[np.argmin(np.hypot(*(uv - [q["u"], q["v"]]).T))])
            cib.append([q["u"], q["v"]])
    # seuil 6 px (vue 4K) : en dessous, c'est l'imprécision du geste, pas une vraie déformation de l'objectif
    return correction_locale(src, cib, 0.15 * largeur, seuil=6 * largeur / 3840, lam=0.05)


def dessin(largeur, hauteur_vue, p, terrain, corr=None):
    """Ce que la page dessine par-dessus la vidéo : quadrillage, lignes du terrain, poignées (pixels de la vue)."""
    cam = Camera(p, largeur / 2, corr)
    lim = 3 * max(largeur, hauteur_vue)

    def poly(w):
        uv = cam.sol_vers_pixel(w)
        out, cur = [], []
        for a in uv:
            if np.all(np.isfinite(a)) and np.abs(a).max() < lim:
                cur.append([round(float(a[0]), 1), round(float(a[1]), 1)])
            elif cur:
                out.append(cur)
                cur = []
        if cur:
            out.append(cur)
        return [c for c in out if len(c) > 1]
    L, l = terrain["longueur"], terrain["largeur"]
    grille = []
    for X in np.arange(0, L + 0.01, 2):
        grille += poly(_monde("X", X, terrain, 60))
    for Y in np.arange(0, l + 0.01, 2):
        grille += poly(_monde("Y", Y, terrain, 160))
    lignes = [{**q, "traits": poly(_monde(q["axe"], q["val"], terrain, 200 if q["axe"] == "Y" else 80))}
              for q in _lignes_terrain(terrain)]
    pts = croisements_terrain(terrain)
    uv = cam.sol_vers_pixel(np.array([[q["X"], q["Y"]] for q in pts], float))
    poignees = [{**q, "u": round(float(a[0]), 1), "v": round(float(a[1]), 1)}
                for q, a in zip(pts, uv) if np.all(np.isfinite(a)) and np.abs(a).max() < lim]
    return {"grille": grille, "lignes": lignes, "poignees": poignees,
            "camera": {"x": round(p[0], 1), "y": round(p[1], 1), "hauteur": round(p[2], 2)}}


def sol_de_pixel(largeur, p, u, v, corr=None):
    """Le point du terrain (mètres) sous un pixel : sert à savoir quelle ligne on a attrapée."""
    g = Camera(p, largeur / 2, corr).pixel_vers_sol([[u, v]])[0]
    return [float(g[0]), float(g[1])]
