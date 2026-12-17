# Import d'un export DiscIQ Coach (format « discstats-v1 ») : les débuts de points dans la vidéo,
# les joueurs de notre équipe sur chaque point, les passes et les positions du disque.
# Les heures du fichier sont celles de la saisie (pauses comprises) : seul le « videoTimecode »
# de chaque point sert de repère dans la vidéo.
import json
from . import seance, video

# Les heures vidéo DiscIQ sont « automatiques » : c'est l'endroit où en était la vidéo au moment de la saisie,
# environ 5 s avant la fin du point (vérifié par l'utilisateur sur les points 1 et 2 du match contre Saône X).
# Le début se déduit de la durée saisie, puis se cale sur le pull (fin de l'alignement des deux équipes) s'il est trouvé.
APRES_FIN = 5.0      # fin réelle ≈ heure DiscIQ + 5 s
AVANT_PULL = 1.0     # on démarre 1 s avant le pull (joueurs encore alignés : utile au suivi)
DUREE_DOUTEUSE = 75  # au-delà, la durée saisie comprend sans doute des pauses


def secondes(tc):
    """« 12:15 » ou « 1:02:03 » → secondes."""
    s = 0
    for x in str(tc).strip().split(":"):
        s = s * 60 + float(x)
    return s


def matchs(d):
    if d.get("version", "").startswith("discstats") and "matches" in d:
        return d["matches"]
    raise ValueError("Ce fichier n'est pas un export DiscIQ Coach (JSON « discstats »)")


def choisir_match(d, duree_video):
    """Le match dont les débuts de points tiennent dans la vidéo (le plus de points s'il y en a plusieurs)."""
    M = [m for m in matchs(d) if any(p.get("videoTimecode") for p in m.get("points", []))]
    if not M:
        raise ValueError("Aucun match de ce fichier n'a de repères vidéo (« videoTimecode »)")
    def note(m):
        tcs = [secondes(p["videoTimecode"]) for p in m["points"] if p.get("videoTimecode")]
        return (sum(1 for t in tcs if t <= duree_video + 1), len(tcs))
    return max(M, key=note)


def points_du_match(m, duree_video, cherche=None):
    """cherche(t0, a, b, penalite) → instant du pull vu dans la vidéo entre a et b, de préférence près de t0, ou None."""
    P = sorted((p for p in m["points"] if p.get("videoTimecode")), key=lambda p: secondes(p["videoTimecode"]))
    out, fin_prec = [], 0.0
    for p in P:
        t = secondes(p["videoTimecode"])
        if t > duree_video + 10:
            continue
        dur = p.get("durationMs", 60000) / 1000
        fin = min(t + APRES_FIN, duree_video)
        douteux = dur > DUREE_DOUTEUSE
        deb0 = fin - dur - 3
        pull = None
        if cherche:
            # la durée saisie est parfois trop longue (pauses), parfois trop courte : on cherche dans tout
            # l'intervalle depuis la fin du point précédent, en préférant les instants proches de l'estimation
            # (durée douteuse : aucune préférence, le meilleur alignement depuis le point précédent)
            a, b = (fin_prec if douteux else max(fin_prec, fin - 150)), fin - 8
            if b > a:
                pull = cherche(min(max(deb0, a), b), a, b, 0.0 if douteux else 0.002)
            if pull is not None and not (fin_prec - 1 <= pull <= fin - 3):
                pull = None
        if pull is not None:
            deb = pull - AVANT_PULL
        else:
            deb = max(deb0, fin - 60) if douteux else deb0 - AVANT_PULL
        deb = max(0.0, deb, fin_prec)
        if fin <= deb + 3:
            continue
        fin_prec = fin
        passes = [e for e in p.get("events", []) if e.get("type") == "pass"]
        out.append({"debut": round(deb, 1), "fin": round(fin, 1), "disciq": {
            "numero": p.get("number"), "attaque": bool(p.get("isAttack")),
            "gagnant": "nous" if p.get("winner") == "us" else "eux",
            "joueurs": list(p.get("onField", [])), "passes": len(passes),
            "pertes": len(p.get("turnovers", [])), "debut_video": t,
            "pull_trouve": pull is not None}})
    return out


def plage_detectee(sid):
    """Début et fin de la partie de la vidéo déjà analysée (détection), ou None."""
    f = seance.fichier(sid, "detections_cam1.json")
    if not f.exists():
        return None
    L = json.loads(f.read_text(encoding="utf-8"))
    return (L[0][0], L[-1][0]) if L else None


def importer(sid, chemin):
    s = seance.lire(sid)
    if not s.get("video"):
        raise ValueError("Choisis d'abord la vidéo")
    d = json.loads(open(chemin, encoding="utf-8").read())
    duree = video.infos(s["video"])["duree"]
    m = choisir_match(d, duree)
    from . import points
    cherche, diag = None, None
    if plage_detectee(sid):
        try:
            B = points.bords_par_instant(sid)
            cherche = lambda t0, a, b, pen: points.pull_proche(B, t0, penalite=pen, bornes=(a, b))
            if B:
                v = [B[t][0] for t in B if B[t][1] >= 4]
                diag = (f"repérage du pull : {len(B)} instants, {len(v)} avec au moins 4 personnes sur le terrain, "
                        f"part près des en-buts {min(v):.0%} à {max(v):.0%}" if v else
                        f"repérage du pull : {len(B)} instants mais jamais 4 personnes sur le terrain (calage ?)")
            else:
                diag = "repérage du pull : personne sur le terrain (calage ?)"
        except Exception as e:
            diag = f"repérage du pull impossible : {e}"
    else:
        diag = "repérage du pull : détection pas encore faite"
    pts = points_du_match(m, duree, cherche)
    if not pts:
        raise ValueError("Les points de ce match tombent après la fin de la vidéo : est-ce bien la même vidéo ?")
    if not any(p["disciq"]["joueurs"] for p in pts):
        raise ValueError("Ce match n'a pas les joueurs de chaque point")
    garde = {k: v for k, v in m.items() if k != "playerStats"}
    garde["resume_points"] = [p["disciq"] for p in pts]
    seance.fichier(sid, "disciq.json").write_text(json.dumps(garde, ensure_ascii=False), encoding="utf-8")
    plage, hors = plage_detectee(sid), 0
    if plage:                 # seulement les points de la partie déjà analysée
        dedans = [p for p in pts if p["fin"] > plage[0] + 3 and p["debut"] < plage[1] - 3]
        for p in dedans:
            p["debut"], p["fin"] = max(p["debut"], plage[0]), min(p["fin"], plage[1])
        hors, pts = len(pts) - len(dedans), [p for p in dedans if p["fin"] > p["debut"] + 3]
    if pts:
        points.ecrire(sid, pts)   # ne garde que début et fin : le lien se refait par l'heure (voir du_point)
    noms = sorted({n for p in pts for n in p["disciq"]["joueurs"]})
    return {"match": f"{m.get('teamUs') or 'Nous'} – {m.get('teamThem', '')} ({m.get('date', '')})",
            "points": len(pts), "hors_analyse": hors, "plage": plage,
            "pulls_trouves": sum(p["disciq"]["pull_trouve"] for p in pts), "diagnostic": diag, "joueurs": noms,
            "score": f"{m.get('scoreUs', '?')}–{m.get('scoreThem', '?')}"}


def lire(sid):
    f = seance.fichier(sid, "disciq.json")
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def du_point(sid, k):
    """Les infos DiscIQ du point k : celui dont l'heure vidéo DiscIQ tombe dans ce point (ou None).
    Le lien se fait par l'heure, donc il tient même si l'utilisateur retouche les points."""
    from . import points
    d, P = lire(sid), points.lire(sid) or []
    if not d or k >= len(P):
        return None
    deb, fin = P[k]["debut"], P[k]["fin"]
    # l'heure DiscIQ (« debut_video », nom historique) tombe vers la fin du point
    cands = [r for r in d.get("resume_points", []) if deb <= r["debut_video"] <= fin + 8]
    return min(cands, key=lambda r: abs(r["debut_video"] - (fin - APRES_FIN))) if cands else None
