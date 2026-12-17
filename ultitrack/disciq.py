# Import d'un export DiscIQ Coach (format « discstats-v1 ») : les débuts de points dans la vidéo,
# les joueurs de notre équipe sur chaque point, les passes et les positions du disque.
# Les heures du fichier sont celles de la saisie (pauses comprises) : seul le « videoTimecode »
# de chaque point sert de repère dans la vidéo.
import json
from . import seance, video

AVANT = 2.0          # on commence le point un peu avant le pull
ECART = 2.0          # et on le finit un peu avant le point suivant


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


def points_du_match(m, duree_video):
    P = sorted((p for p in m["points"] if p.get("videoTimecode")), key=lambda p: secondes(p["videoTimecode"]))
    out = []
    for i, p in enumerate(P):
        t = secondes(p["videoTimecode"])
        if t > duree_video:
            continue
        # la durée DiscIQ est celle de la saisie (souvent plus longue que le vrai point)
        fin = t + max(p.get("durationMs", 60000) / 1000, 30) + 10
        if i + 1 < len(P):
            fin = min(fin, secondes(P[i + 1]["videoTimecode"]) - ECART)
        fin = min(fin, duree_video)
        deb = max(0.0, t - AVANT)
        if fin <= deb + 3:
            fin = deb + 3
        passes = [{"de": e.get("from"), "a": e.get("to"), "lancer": e.get("throwType"), "longueur": e.get("passLength")}
                  for e in sorted(p.get("events", []), key=lambda e: e.get("time", 0)) if e.get("type") == "pass"]
        out.append({"debut": round(deb, 1), "fin": round(fin, 1), "disciq": {
            "numero": p.get("number"), "attaque": bool(p.get("isAttack")),
            "gagnant": "nous" if p.get("winner") == "us" else "eux",
            "joueurs": list(p.get("onField", [])), "passes": len(passes),
            "pertes": len(p.get("turnovers", [])), "debut_video": t}})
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
    pts = points_du_match(m, duree)
    if not pts:
        raise ValueError("Les points de ce match tombent après la fin de la vidéo : est-ce bien la même vidéo ?")
    if not any(p["disciq"]["joueurs"] for p in pts):
        raise ValueError("Ce match n'a pas les joueurs de chaque point")
    garde = {k: v for k, v in m.items() if k != "playerStats"}
    garde["resume_points"] = [p["disciq"] for p in pts]
    seance.fichier(sid, "disciq.json").write_text(json.dumps(garde, ensure_ascii=False), encoding="utf-8")
    from . import points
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
            "points": len(pts), "hors_analyse": hors, "plage": plage, "joueurs": noms,
            "score": f"{m.get('scoreUs', '?')}–{m.get('scoreThem', '?')}"}


def lire(sid):
    f = seance.fichier(sid, "disciq.json")
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def du_point(sid, k):
    """Les infos DiscIQ du point k : celui dont le début vidéo tombe dans ce point (ou None).
    Le lien se fait par l'heure, donc il tient même si l'utilisateur retouche les points."""
    from . import points
    d, P = lire(sid), points.lire(sid) or []
    if not d or k >= len(P):
        return None
    deb, fin = P[k]["debut"], P[k]["fin"]
    cands = [r for r in d.get("resume_points", []) if deb - 5 <= r["debut_video"] <= fin]
    return min(cands, key=lambda r: abs(r["debut_video"] - deb - 2)) if cands else None
