# Regroupement des joueurs « à la Google Photos ».
# 1. On découpe tout le match en petits morceaux sûrs : une personne seule, suivie d'image en image
#    dans une caméra, sans croiser personne.
# 2. Pour chaque morceau : une petite photo et une « carte » de couleurs (haut, short, jambes, pieds).
# 3. On regroupe les morceaux qui se ressemblent, avec des règles sûres :
#    - deux morceaux vus en même temps dans la même caméra = deux personnes différentes ;
#    - jamais un maillot clair avec un maillot foncé ;
#    - un morceau qui reprend juste après un autre, au même endroit, sans personne autour = même personne ;
#    - au même instant, au même endroit du terrain, vu par les deux caméras = même personne.
# 4. L'utilisateur nomme les groupes. Les noms sont rangés par morceau : deux groupes au même nom
#    fusionnent, et une photo retirée d'un groupe (« pas lui ») n'y revient plus.
# Tout se fait sur l'ordinateur, sans internet.
import json, threading, numpy as np, cv2
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from . import seance, sol, apparence, points, suivi

VERSION = 2
MIN_H = 60            # hauteur minimale d'un cadre (pixels de la vue)
MIN_DUREE = 0.8       # durée minimale d'un morceau (s)
PHOTOS = 3            # images lues par morceau
PAR_PLANCHE = 500
SEUIL = 0.7           # au-delà (distance / médiane), deux groupes ne sont pas fusionnés
PERSONNE = "—personne—"
_cache, _verrou = {}, threading.Lock()


def _dossier(sid):
    d = seance.dossier(sid) / "regroupement"
    d.mkdir(exist_ok=True)
    return d


def _chevauche(a, b):
    return a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]


def _iou(a, b):
    ix = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    iy = max(0, min(a[4], b[4]) - max(a[2], b[2]))
    i = ix * iy
    return i / ((a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - i + 1e-9)


def isoles(B):
    """Cadres sûrs d'une image : assez grands et ne touchant aucun autre cadre (mêmes règles que les morceaux)."""
    B = [b for b in B if b[5] >= 0.4]
    return [b for b in B if b[4] - b[2] >= MIN_H and not any(o is not b and _chevauche(b, o) for o in B)]


def ecrire_vignettes(sid, idx, cartes, jpg, coupure):
    """Vignettes prises pendant la détection (appelé juste après l'écriture des détections)."""
    d = _dossier(sid)
    (d / "vignettes.bin").write_bytes(jpg)
    np.save(d / "vignettes_cartes.npy", np.array(cartes, np.float16).reshape(-1, 15 * len(apparence.PARTIES)))
    (d / "vignettes.json").write_text(json.dumps({"coupure": coupure, "idx": idx}, separators=(",", ":")),
                                      encoding="utf-8")


def _vignettes(sid):
    """Vignettes de la détection si elles vont avec les détections actuelles, sinon None."""
    d = seance.dossier(sid) / "regroupement"
    f = d / "vignettes.json"
    if not f.exists() or not (d / "vignettes.bin").exists() or not (d / "vignettes_cartes.npy").exists():
        return None
    det = [seance.fichier(sid, f"detections_{c}.json") for c in sol.CAMS]
    if any(x.exists() and x.stat().st_mtime > f.stat().st_mtime + 1 for x in det):
        return None                       # détection refaite depuis (ancienne version sans vignettes)
    v = json.loads(f.read_text(encoding="utf-8"))
    if v.get("coupure") != seance.lire(sid).get("coupure"):
        return None
    return v["idx"], np.load(d / "vignettes_cartes.npy").astype(np.float32), (d / "vignettes.bin").read_bytes()


def decouper(sid):
    """Petits morceaux sûrs de toutes les caméras : [{cle, cam, b: [[t,x1,y1,x2,y2,conf,b,g,r]...], g: [[X,Y]...]}]."""
    s = seance.lire(sid)
    cams = sol.cameras(sid)
    L, l = s["terrain"]["longueur"], s["terrain"]["largeur"]
    out = []
    for cam in sol.CAMS:
        D = json.loads(seance.fichier(sid, f"detections_{cam}.json").read_text(encoding="utf-8"))
        par_t = {}
        for d in D:
            if d[5] >= 0.4:
                par_t.setdefault(d[0], []).append(d)
        T = sorted(par_t)
        pas = float(np.median(np.diff(T))) if len(T) > 2 else 0.1
        fini, ouverts = [], []
        for t in T:
            B = par_t[t]
            seule = [not any(o is not b and _chevauche(b, o) for o in B) for b in B]
            pris, nouv = set(), []
            for tr in ouverts:
                der = tr[-1]
                if t - der[0] > 1.6 * pas:
                    fini.append(tr)
                    continue
                c = [j for j, b in enumerate(B) if j not in pris and _iou(der, b) > 0.3]
                if len(c) == 1 and seule[c[0]]:
                    pris.add(c[0])
                    tr.append(B[c[0]])
                    nouv.append(tr)
                else:
                    fini.append(tr)
            for j, b in enumerate(B):
                if j not in pris and seule[j]:
                    nouv.append([b])
            ouverts = nouv
        fini += ouverts
        for tr in fini:
            if tr[-1][0] - tr[0][0] < MIN_DUREE or np.median([b[4] - b[2] for b in tr]) < MIN_H:
                continue
            A = np.array([b[:5] for b in tr], float)
            g = cams[cam].pixel_vers_sol(np.c_[(A[:, 1] + A[:, 3]) / 2, A[:, 4]])
            dedans = (g[:, 0] > -1) & (g[:, 0] < L + 1) & (g[:, 1] > -1) & (g[:, 1] < l + 1)
            if dedans.mean() < 0.5:
                continue                                  # hors du terrain : public, remplaçants assis…
            out.append({"cle": f"{cam}_{tr[0][0]:.2f}_{tr[0][1]}_{tr[0][2]}", "cam": cam,
                        "b": [list(map(float, b[:9])) for b in tr], "g": np.round(g, 2).tolist()})
    return out


def _cle_sources(sid):
    s = seance.lire(sid)
    f = [seance.fichier(sid, n) for n in ("detections_cam1.json", "detections_cam2.json",
                                         "calage_cam1.json", "calage_cam2.json")]
    return [VERSION, s.get("video"), s.get("coupure")] + [x.stat().st_mtime if x.exists() else 0 for x in f]


def preparer(tache, sid):
    """Découpe en morceaux et lit leurs photos dans la vidéo (le plus long : un passage dans la vidéo)."""
    d = _dossier(sid)
    cle = _cle_sources(sid)
    fm = d / "morceaux.json"
    if pret(sid):
        tache.message = "Déjà prêt"
        return {"morceaux": len(json.loads(fm.read_text(encoding="utf-8"))["morceaux"])}
    tache.progres(0.01, "Découpage en petits morceaux sûrs…")
    M = decouper(sid)
    s = seance.lire(sid)
    V = _vignettes(sid)
    if V is not None:
        return _depuis_vignettes(tache, sid, M, V, cle)
    # images à lire : PHOTOS instants par morceau, répartis dedans
    besoin = {}
    for i, m in enumerate(M):
        n = len(m["b"])
        for j in sorted(set(np.linspace(1, n - 2, PHOTOS).round().astype(int))):
            besoin.setdefault(m["b"][j][0], []).append((i, j))
    cap = cv2.VideoCapture(str(s["video"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cartes = [[] for _ in M]
    photo = [None] * len(M)
    taille = [0] * len(M)
    pos = -10 ** 9
    instants = sorted(besoin)
    for k, t in enumerate(instants):
        f = int(round(t * fps))
        if 0 <= f - pos - 1 <= 2 * fps:
            for _ in range(f - pos - 1):
                cap.grab()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        pos = f
        if not ok:
            continue
        y = int(round(s["coupure"] * fr.shape[0]))
        V = {"cam1": fr[:y], "cam2": fr[y:]}
        for i, j in besoin[t]:
            b = M[i]["b"][j]
            im = V[M[i]["cam"]]
            x1, y1, x2, y2 = (int(round(v)) for v in b[1:5])
            c = apparence.carte(im, x1, y1, x2, y2)
            if c:
                cartes[i].append(np.concatenate([c[p] for p in apparence.PARTIES]))
            if y2 - y1 > taille[i]:
                taille[i] = y2 - y1
                z = im[max(0, y1):y2, max(0, x1):x2]
                if z.size:
                    photo[i] = cv2.resize(z, (64, 160), interpolation=cv2.INTER_AREA)
        if k % 20 == 0:
            tache.progres(0.05 + 0.9 * k / len(instants),
                          f"Photos des joueurs : {t / 60:.0f} min sur {instants[-1] / 60:.0f} min")
    cap.release()
    garde = [i for i in range(len(M)) if cartes[i] and photo[i] is not None]
    return _ecrire(sid, [M[i] for i in garde], np.array([np.mean(cartes[i], 0) for i in garde], np.float32),
                   [photo[i] for i in garde], cle, tache)


def _depuis_vignettes(tache, sid, M, V, cle):
    """Photos et couleurs prises pendant la détection : rien à relire dans la vidéo."""
    idx, CV, jpg = V
    ou = {(c, round(t, 2), x1, y1): k for k, (c, t, x1, y1, _, _) in enumerate(idx)}
    cartes, photo = [], []
    for i, m in enumerate(M):
        ks = [ou[k] for k in ((m["cam"], round(b[0], 2), int(b[1]), int(b[2])) for b in m["b"]) if k in ou]
        if not ks:
            cartes.append(None)
            photo.append(None)
            continue
        cartes.append(CV[ks].mean(0))
        k = max(ks, key=lambda k: idx[k][5])          # la plus nette (fichier le plus gros)
        o, n = idx[k][4], idx[k][5]
        photo.append(cv2.imdecode(np.frombuffer(jpg[o:o + n], np.uint8), cv2.IMREAD_COLOR))
        if i % 200 == 0:
            tache.progres(0.1 + 0.85 * i / max(1, len(M)), "Photos des joueurs…")
    garde = [i for i in range(len(M)) if cartes[i] is not None and photo[i] is not None]
    return _ecrire(sid, [M[i] for i in garde], np.array([cartes[i] for i in garde], np.float32),
                   [photo[i] for i in garde], cle, tache)


def _ecrire(sid, M, C, photos, cle, tache):
    d = _dossier(sid)
    for f in d.glob("photos_*.jpg"):
        f.unlink()
    for a in range(0, max(1, len(photos)), PAR_PLANCHE):
        L = photos[a:a + PAR_PLANCHE] or [np.zeros((160, 64, 3), np.uint8)]
        ok, buf = cv2.imencode(".jpg", np.hstack(L), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("Impossible d'enregistrer les photos des joueurs")
        (d / f"photos_{a // PAR_PLANCHE}.jpg").write_bytes(buf.tobytes())   # (cv2.imwrite échoue sans rien dire sur certains chemins Windows)
    np.save(d / "cartes.npy", C)
    (d / "morceaux.json").write_text(json.dumps({"cle": cle, "morceaux": M}, separators=(",", ":")), encoding="utf-8")
    with _verrou:
        _cache.pop(sid, None)
    tache.message = f"{len(M)} morceaux"
    return {"morceaux": len(M)}


PAR_AFFICHE = 100      # photos par image envoyée à l'écran (6400 px : les cartes graphiques refusent souvent > 16000 px)
_planches = {}


def planche(sid, n):
    """Image n à afficher : photos n*PAR_AFFICHE à (n+1)*PAR_AFFICHE, découpée dans les planches enregistrées."""
    d = seance.dossier(sid) / "regroupement"
    a = n * PAR_AFFICHE
    f = d / f"photos_{a // PAR_PLANCHE}.jpg"
    cle = (sid, n, f.stat().st_mtime)
    with _verrou:
        if cle in _planches:
            return _planches[cle]
    im = cv2.imdecode(np.frombuffer(f.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    x = (a % PAR_PLANCHE) * 64
    ok, buf = cv2.imencode(".jpg", im[:, x:x + PAR_AFFICHE * 64], [cv2.IMWRITE_JPEG_QUALITY, 85])
    with _verrou:
        if len(_planches) > 200:
            _planches.clear()
        _planches[cle] = buf.tobytes()
    return _planches[cle]


def pret(sid):
    d = seance.dossier(sid) / "regroupement"
    fm = d / "morceaux.json"
    if not fm.exists() or not (d / "cartes.npy").exists() or not (d / "photos_0.jpg").exists():
        return False
    try:
        return json.loads(fm.read_text(encoding="utf-8")).get("cle") == _cle_sources(sid)
    except Exception:
        return False


# ---------- regroupement ----------

def _distances(C):
    """Distance entre cartes (Bhattacharyya pondérée par partie du corps), toutes paires d'un coup."""
    S = np.sqrt(np.clip(C, 0, None))
    D = np.zeros((len(C), len(C)), np.float32)
    k = 0
    for nom, (_, _, poids) in apparence.PARTIES.items():
        P = S[:, k:k + 15]
        k += 15
        D += poids * np.sqrt(np.clip(1 - P @ P.T, 0, None))
    return D


def _equipes(M, C):
    """Clair / foncé : deux paquets par caméra d'après les couleurs du haut (la lumière diffère entre caméras)."""
    eq = np.zeros(len(M), int)
    k0 = list(apparence.PARTIES).index("haut") * 15
    for cam in sol.CAMS:
        I = [i for i, m in enumerate(M) if m["cam"] == cam]
        if len(I) < 2:
            continue
        X = np.sqrt(C[I, k0:k0 + 15]).astype(np.float32)
        _, lab, cen = cv2.kmeans(X, 2, None, (3, 100, 1e-4), 10, cv2.KMEANS_PP_CENTERS)
        clarte = (cen ** 2) @ np.r_[np.full(12, 0.6), 0.1, 0.5, 1.0]
        clair = int(np.argmax(clarte))
        for i, v in zip(I, lab.ravel()):
            eq[i] = 1 if v == clair else 0
    return eq


def _base(sid):
    """Morceaux, cartes, distances, liens sûrs et interdits (gardés en mémoire)."""
    with _verrou:
        c = _cache.get(sid)
        cle = _cle_sources(sid)
        if c and c["cle"] == cle:
            return c
    d = seance.dossier(sid) / "regroupement"
    M = json.loads((d / "morceaux.json").read_text(encoding="utf-8"))["morceaux"]
    C = np.load(d / "cartes.npy")
    n = len(M)
    D = _distances(C)
    med = float(np.median(D[np.triu_indices(n, 1)])) if n > 2 else 1.0
    D /= max(med, 1e-6)
    eq = _equipes(M, C)
    t0 = np.array([m["b"][0][0] for m in M])
    t1 = np.array([m["b"][-1][0] for m in M])
    cam = np.array([m["cam"] for m in M])
    interdit = (cam[:, None] == cam[None, :]) & (t0[:, None] <= t1[None, :]) & (t0[None, :] <= t1[:, None])
    interdit |= eq[:, None] != eq[None, :]
    np.fill_diagonal(interdit, False)
    G = [np.array(m["g"]) for m in M]
    liens = []
    # même caméra : reprise juste après, au même endroit, sans autre candidat
    ordre = np.argsort(t0)
    for i in range(n):
        cand = []
        for j in ordre[np.searchsorted(t0[ordre], t1[i] + 1e-6):np.searchsorted(t0[ordre], t1[i] + 1.0, "right")]:
            if cam[j] != cam[i] or j == i:
                continue
            dt = t0[j] - t1[i]
            cand.append((float(np.linalg.norm(G[j][0] - G[i][-1])), dt, j))
        ok = [c for c in cand if c[0] <= 1.0 + 6 * c[1]]
        if len(ok) == 1 and len([c for c in cand if c[0] <= 4.0]) == 1:
            liens.append((ok[0][0], i, ok[0][2]))
    # deux caméras : mêmes instants, même endroit
    for i in range(n):
        if cam[i] != "cam1":
            continue
        ti = np.round([b[0] for b in M[i]["b"]], 2)
        cand = []
        for j in np.where((cam == "cam2") & (t0 <= t1[i]) & (t0[i] <= t1))[0]:
            tj = np.round([b[0] for b in M[j]["b"]], 2)
            com, ia, ib = np.intersect1d(ti, tj, return_indices=True)
            if len(com) >= 5:
                cand.append((float(np.median(np.linalg.norm(G[i][ia] - G[j][ib], axis=1))), j))
        cand.sort()
        if cand and cand[0][0] <= 1.6 and (len(cand) == 1 or cand[1][0] > 3.0):
            liens.append((cand[0][0], i, cand[0][1]))
    liens = sorted(l for l in liens if D[l[1], l[2]] < 1.3 and not interdit[l[1], l[2]])
    c = {"cle": cle, "M": M, "D": D, "eq": eq, "interdit": interdit, "liens": liens,
         "duree": t1 - t0, "t0": t0}
    with _verrou:
        _cache[sid] = c
    return c


def lire_noms(sid):
    f = seance.dossier(sid) / "regroupement" / "noms.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def lire_separations(sid):
    f = seance.dossier(sid) / "regroupement" / "separations.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def separer(sid, cles):
    """« Ce groupe est mélangé » : on le recoupe plus finement."""
    L = lire_separations(sid)
    L.append(list(cles))
    (_dossier(sid) / "separations.json").write_text(json.dumps(L), encoding="utf-8")
    N = lire_noms(sid)                       # le nom donné au groupe mélangé ne vaut plus pour ses morceaux
    for c in cles:
        if N.get(c, "") and not N[c].startswith("!"):
            N.pop(c)
    ecrire_noms(sid, N)
    return {"ok": True}


def ecrire_noms(sid, N):
    (_dossier(sid) / "noms.json").write_text(json.dumps(N, ensure_ascii=False), encoding="utf-8")


def grouper(sid):
    """Groupes actuels, en tenant compte des noms déjà donnés."""
    B = _base(sid)
    M, D, interdit = B["M"], B["D"].copy(), B["interdit"].copy()
    n = len(M)
    N = lire_noms(sid)
    # groupes déclarés « mélangés » : leurs morceaux paraissent deux fois moins semblables entre eux
    # (à chaque clic), ce qui les recoupe en groupes plus stricts
    ou = {m["cle"]: i for i, m in enumerate(M)}
    douteux = set()                          # liens sûrs remis en question (à l'intérieur d'un groupe mélangé)
    for L in lire_separations(sid):
        I = [ou[c] for c in L if c in ou]
        if len(I) > 1:
            D[np.ix_(I, I)] *= 2.0
            Is = set(I)
            douteux |= {(i, j) for _, i, j in B["liens"] if i in Is and j in Is}
    nom = [N.get(m["cle"], "") for m in M]
    # règles venant des noms : même nom = même personne, noms différents (ou « pas lui ») = différents
    pos = {}
    for i, v in enumerate(nom):
        if v and not v.startswith("!"):
            pos.setdefault(v, []).append(i)
    for i, v in enumerate(nom):
        if v.startswith("!"):
            interdit[i, pos.get(v[1:], [])] = True
            interdit[pos.get(v[1:], []), i] = True
    noms = list(pos)
    for a in range(len(noms)):
        for b in range(a + 1, len(noms)):
            interdit[np.ix_(pos[noms[a]], pos[noms[b]])] = True
            interdit[np.ix_(pos[noms[b]], pos[noms[a]])] = True
    # unités : morceaux reliés par des liens sûrs ou un même nom
    parent = list(range(n))

    def racine(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    membres = {i: [i] for i in range(n)}

    def unir(i, j):
        a, b = racine(i), racine(j)
        if a == b or interdit[np.ix_(membres[a], membres[b])].any():
            return
        parent[b] = a
        membres[a] += membres.pop(b)
    for L in pos.values():
        for j in L[1:]:
            a, b = racine(L[0]), racine(j)
            if a != b:
                parent[b] = a
                membres[a] += membres.pop(b)
    for _, i, j in B["liens"]:
        if (i, j) not in douteux:
            unir(i, j)
    U = list(membres.values())
    k = len(U)
    if k == 1:
        Z = None
        lab = np.array([1])
    else:
        idx = np.zeros(n, int)
        for u, L in enumerate(U):
            idx[L] = u
        # distance moyenne entre unités ; une paire interdite rend la fusion impossible
        Sm = np.zeros((k, n), np.float32)
        Sm[idx, np.arange(n)] = 1
        cnt = Sm.sum(1)
        DU = (Sm @ D @ Sm.T) / np.outer(cnt, cnt)
        IU = (Sm @ interdit.astype(np.float32) @ Sm.T) > 0
        DU[IU] = 1e3
        np.fill_diagonal(DU, 0)
        Z = linkage(squareform(DU, checks=False), "average")
        lab = fcluster(Z, SEUIL, "distance")
    groupes = {}
    for u, L in enumerate(U):
        groupes.setdefault(int(lab[u]), []).extend(L)
    out = []
    for g in groupes.values():
        votes = {}
        for i in g:
            if nom[i] and not nom[i].startswith("!"):
                votes[nom[i]] = votes.get(nom[i], 0) + B["duree"][i]
        out.append({"morceaux": sorted(g, key=lambda i: -B["duree"][i]),
                    "nom": max(votes, key=votes.get) if votes else "",
                    "equipe": "C" if B["eq"][g[0]] else "F",
                    "duree": round(float(sum(B["duree"][i] for i in g)), 1)})
    # groupe pas encore nommé : le nom connu le plus proche, s'il est assez proche
    connus = {}
    for gi, g in enumerate(out):
        if g["nom"] and g["nom"] != PERSONNE:
            connus.setdefault(g["nom"], []).extend(g["morceaux"])
    for g in out:
        if g["nom"] or not connus:
            continue
        best = None
        for v, L in connus.items():
            if interdit[np.ix_(g["morceaux"], L)].any():
                continue
            d = float(D[np.ix_(g["morceaux"], L)].mean())
            if best is None or d < best[0]:
                best = (d, v)
        if best and best[0] < SEUIL * 1.4:
            g["idee"] = best[1]
    out.sort(key=lambda g: (bool(g["nom"]), -g["duree"]))
    return out


def vue(sid):
    """Ce qu'affiche l'écran « Joueurs »."""
    B = _base(sid)
    G = grouper(sid)
    N = lire_noms(sid)
    M = B["M"]
    res = []
    for g in G:
        L = g["morceaux"]
        # photos : les plus longs morceaux, répartis dans le temps
        sel = sorted(L[:40], key=lambda i: B["t0"][i])
        if len(sel) > 8:
            sel = [sel[j] for j in np.linspace(0, len(sel) - 1, 8).round().astype(int)]
        res.append({**{k: v for k, v in g.items() if k != "morceaux"},
                    "photos": [{"i": int(i), "cle": M[i]["cle"], "t": round(M[i]["b"][0][0], 1),
                                "retire": N.get(M[i]["cle"], "").startswith("!")} for i in sel],
                    "cles": [M[i]["cle"] for i in L]})
    noms = sorted({g["nom"] for g in G if g["nom"] and g["nom"] != PERSONNE})
    # joueurs de l'export DiscIQ (s'il y en a un) : proposés dans la liste des noms
    from . import disciq
    d = disciq.lire(sid) or {}
    dq = sorted({n for p in d.get("resume_points", []) for n in (p.get("joueurs") or [])})
    return {"groupes": res, "noms": noms, "disciq": dq, "total": len(M)}


def nommer(sid, cles, nom):
    """Donne un nom à des morceaux (nom vide = oublier, PERSONNE = pas un joueur)."""
    N = lire_noms(sid)
    for c in cles:
        if N.get(c, "").startswith("!"):
            continue                       # photo retirée de ce groupe : on n'y touche pas
        if nom:
            N[c] = nom
        else:
            N.pop(c, None)
    ecrire_noms(sid, N)
    return {"ok": True}


def retirer(sid, cle, nom):
    """« Pas lui » : cette photo n'est pas cette personne."""
    N = lire_noms(sid)
    if nom:
        N[cle] = "!" + nom
    elif N.get(cle, "").startswith("!"):
        N[cle] = N[cle][1:]                # remise dans son groupe
    ecrire_noms(sid, N)
    return {"ok": True}


# ---------- branchement sur le suivi ----------

def propositions(sid, k):
    """Noms proposés pour les joueurs suivis du point k, d'après les groupes nommés.
    Même format que apparence.proposer ; None si aucun groupe n'est nommé."""
    if not pret(sid) or not lire_noms(sid):
        return None
    G = grouper(sid)
    B = _base(sid)
    M = B["M"]
    nom_de = {}
    for g in G:
        if g["nom"] and g["nom"] != PERSONNE:
            for i in g["morceaux"]:
                if not lire_noms(sid).get(M[i]["cle"], "").startswith("!"):
                    nom_de[i] = (g["nom"], g["equipe"])
    fq = suivi.dossier_point(sid, k) / "qq.json"
    if not fq.exists():
        return None
    Q = json.loads(fq.read_text(encoding="utf-8"))
    ech, cp = Q["echelle"], Q["coupure_px"]
    # index des cadres des morceaux nommés : (cam, t arrondi) -> [(x1, y1, i)]
    idx = {}
    for i, (v, _) in nom_de.items():
        for b in M[i]["b"]:
            idx.setdefault((M[i]["cam"], round(b[0], 1)), []).append((b[1], b[2], i))
    votes = {}
    for f in Q["frames"]:
        for b in f["b"]:
            if b[4] <= 0:
                continue
            cam = "cam1" if b[5] == "T" else "cam2"
            x1, y1 = b[0] / ech, b[1] / ech - (cp if cam == "cam2" else 0)
            for (mx, my, i) in idx.get((cam, round(f["t"], 1)), []):
                if abs(mx - x1) < 3 / ech and abs(my - y1) < 3 / ech:
                    v = votes.setdefault(b[4], {})
                    v[nom_de[i]] = v.get(nom_de[i], 0) + 1
                    break
    out, pris = [], {}
    for n, v in votes.items():
        tot = sum(v.values())
        (nm, eq), c = max(v.items(), key=lambda kv: kv[1])
        part = c / tot
        if c < 3:
            continue
        conf = "sûr" if part >= 0.8 and c >= 10 else ("probable" if part >= 0.6 else "à vérifier")
        out.append({"n": n, "nom": nm, "equipe": eq, "votes": c, "part": round(part, 2), "confiance": conf})
    # un nom ne va qu'à un seul joueur du point : on garde le plus soutenu
    out.sort(key=lambda p: -p["votes"])
    final = []
    for p in out:
        if p["nom"] in pris:
            continue
        pris[p["nom"]] = p["n"]
        final.append(p)
    return sorted(final, key=lambda p: p["n"])
