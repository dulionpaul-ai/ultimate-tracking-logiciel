# Petit serveur local : la page du logiciel s'ouvre dans le navigateur (http://localhost:8765),
# et tous les calculs se font sur le PC. Rien ne part sur Internet.
import time
import json, mimetypes, threading, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
import json, os, sys, subprocess
import numpy as np
from collections import OrderedDict
from . import apparence, recalage, maj, disciq, seance, taches, video, detection, calage, sol, points, suivi, qq, export, regroupement

WEB = Path(__file__).parent / "web"
PORT = 8765


_cache = OrderedDict()


def image_jpeg(chemin, t, l, cam=None, coupure=None, grille=None):
    cle = (chemin, round(t, 2), l, cam, grille is not None)
    if cle in _cache:
        _cache.move_to_end(cle)
        return _cache[cle]
    fr = video.image(chemin, t)
    if cam:
        fr = video.vues(fr, coupure)[cam][0]
        if grille is not None:
            fr = calage.dessiner_grille(fr, *grille)
    j = video.jpeg(fr, l)
    _cache[cle] = j
    if len(_cache) > 300:
        _cache.popitem(last=False)
    return j


def ouvrir(chemin):
    """Ouvre un dossier ou un fichier avec le programme habituel du PC."""
    if sys.platform.startswith("win"):
        os.startfile(str(chemin))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(chemin)])
    else:
        subprocess.Popen(["xdg-open", str(chemin)])


def oublier_sol(sid):
    f = seance.fichier(sid, "sol.json")
    if f.exists():
        f.unlink()


def choisir_fichier(titre, filtre=("Vidéos", "*.mp4 *.mov *.mkv *.avi")):
    """Fenêtre Windows « Ouvrir » pour choisir la vidéo (le navigateur ne donne pas le chemin)."""
    if sys.platform == "win32":
        # la fenêtre de Windows elle-même, via PowerShell (pas besoin de tkinter)
        ps = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
              "Add-Type -AssemblyName System.Windows.Forms;"
              "$d=New-Object System.Windows.Forms.OpenFileDialog;"
              "$d.Title=$env:UT_TITRE;$d.Filter=$env:UT_FILTRE;"
              "$f=New-Object System.Windows.Forms.Form -Property @{TopMost=$true};"
              "if($d.ShowDialog($f) -eq 'OK'){$d.FileName}")
        env = {**os.environ, "UT_TITRE": titre, "UT_FILTRE": f"{filtre[0]}|{filtre[1].replace(' ', ';')}|Tous les fichiers|*.*"}
        r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, env=env,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        f = r.stdout.decode("utf-8", "replace").strip().lstrip("\ufeff")
        return f or None
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    f = filedialog.askopenfilename(title=titre, filetypes=[filtre, ("Tous", "*.*")])
    root.destroy()
    return f or None


class Gestion(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def envoyer(self, code, corps, type_="application/json; charset=utf-8"):
        if not isinstance(corps, bytes):
            corps = json.dumps(corps, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", type_)
        self.send_header("Content-Length", str(len(corps)))
        # les images de la vidéo peuvent rester en mémoire du navigateur (lecture plus fluide)
        self.send_header("Cache-Control", "private, max-age=600" if type_ == "image/jpeg" else "no-store")
        self.end_headers()
        self.wfile.write(corps)

    def corps(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        self.traiter("GET")

    def do_POST(self):
        self.traiter("POST")

    def traiter(self, meth):
        u = urlparse(self.path)
        p = [unquote(x) for x in u.path.strip("/").split("/") if x]
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if not p or p[0] != "api":
                return self.statique(u.path)
            r = self.api(meth, p[1:], q)
            if isinstance(r, tuple):
                return self.envoyer(200, r[0], r[1])
            self.envoyer(200, r)
        except KeyError as e:
            self.envoyer(404, {"erreur": f"Introuvable : {e}"})
        except Exception as e:
            self.envoyer(400, {"erreur": str(e)})

    def statique(self, chemin):
        f = (WEB / (chemin.strip("/") or "index.html")).resolve()
        if WEB.resolve() not in f.parents or not f.is_file():
            return self.envoyer(404, {"erreur": "page introuvable"})
        self.envoyer(200, f.read_bytes(), (mimetypes.guess_type(f.name)[0] or "application/octet-stream"))

    def calage_main(self, sid, s, cam, b):
        """Calage à la main : départ d'après la caméra posée sur le plan, recalage par poignées, validation."""
        inf = video.infos(s["video"])
        cpx = int(round(s["coupure"] * inf["hauteur"]))
        hv = cpx if cam == "cam1" else inf["hauteur"] - cpx
        W, T, op = inf["largeur"], s["terrain"], b.get("op")
        base, corr, ec = b.get("base"), None, []
        anc, epi = b.get("ancres", []), b.get("epingles", [])
        if op == "defaut":                      # quadrillage de départ sans passer par le plan
            base, pr = calage.depart_defaut(W, hv, cam, T, float(s.get("hauteur_cam", 2.0)))
        elif op == "depart":
            seance.modifier(sid, hauteur_cam=float(base["h"]))
            pr = calage.depart(W, hv, base["camera"], base["vise"], float(base["h"]))
        elif op == "voir":                      # réafficher tel quel (sans recalculer la caméra)
            pr = b["p"]
            corr = calage.correction(W, pr, anc, epi, T)
        else:
            pr = b["p"]
            if anc or epi:
                pr, ec, corr = calage.recaler(W, hv, b["p"], base, anc, epi, T)
        if op == "valider":
            med = float(np.median(ec)) if ec else 0.0
            n = len(anc) + len(epi)
            rap = {"ecart_moyen_px4k": round(med, 1), "douteux": [], "douteux_noms": [], "incertitude_m": None,
                   "hauteur_annoncee": base["h"], "ecart_lignes_px4k": None, "ecart_max_px4k": max(ec) if ec else None,
                   "camera": {"x": round(pr[0], 1), "y": round(pr[1], 1), "hauteur": round(pr[2], 2)},
                   "ecarts": ec, "methode": "poignees", "reperes": n}
            seance.fichier(sid, f"calage_{cam}.json").write_text(json.dumps(
                {"p": pr, "u0": W / 2, "largeur": W, "hauteur": hv, "rapport": rap, "qualite": "validé à l'œil",
                 "main": {"base": base, "ancres": anc, "epingles": epi}, "correction": corr,
                 "clics": {"points": [], "lignes": []}}), encoding="utf-8")
            oublier_sol(sid)
            _cache.clear()
        return {"p": pr, "base": base, "ecarts": ec, "largeur": W, "hauteur": hv, **calage.dessin(W, hv, pr, T, corr)}

    def api(self, meth, p, q):
        if p == ["seances"]:
            if meth == "POST":
                return seance.creer(self.corps().get("nom", ""))
            return seance.liste()
        if p == ["maj"]:
            if meth == "POST":
                return taches.lancer("maj", "Mise à jour du logiciel", maj.installer).vue()
            return maj.etat()
        if p == ["maj", "redemarrer"] and meth == "POST":
            maj.redemarrer_bientot(SERVEUR.get("srv"))
            return {"ok": True}
        if p == ["version"]:
            from . import __version__
            return {"version": __version__}
        if p == ["taches"]:
            return taches.toutes(q.get("seance", ""))
        if p[0] == "seance":
            sid = p[1]
            s = seance.lire(sid)
            action = p[2] if len(p) > 2 else ""
            if action == "":
                return {**s, "etapes": seance.etapes(sid),
                        "infos": video.infos(s["video"]) if s.get("video") else None}
            if action == "choisir-video" and meth == "POST":
                f = choisir_fichier("Choisir la vidéo montée (caméra 1 en haut, caméra 2 en bas)")
                if f:
                    video.infos(f)
                    s = seance.modifier(sid, video=f, coupure=None)
                return s
            if action == "coupure":
                if meth == "POST":
                    c = float(self.corps()["coupure"])
                    if not 0.05 < c < 0.95:
                        raise ValueError("Ligne de coupure impossible")
                    return seance.modifier(sid, coupure=round(c, 4))
                return {"proposition": video.trouver_coupure(s["video"])}
            if action == "reglages" and meth == "POST":
                b = self.corps()
                champs = {k: b[k] for k in ("nom", "joueurs_par_equipe", "terrain", "hauteur_cam", "mon_equipe") if k in b}
                if "terrain" in champs:
                    oublier_sol(sid)
                return seance.modifier(sid, **champs)
            if action == "image":
                return image_jpeg(s["video"], float(q.get("t", 0)), int(q.get("l", 1280))), "image/jpeg"
            if action == "vue":
                cam = q["cam"]
                g = None
                if q.get("grille") and seance.fichier(sid, f"calage_{cam}.json").exists():
                    d = json.loads(seance.fichier(sid, f"calage_{cam}.json").read_text(encoding="utf-8"))
                    from .modele import Camera
                    g = (Camera.depuis(d), s["terrain"])
                return image_jpeg(s["video"], float(q.get("t", 0)), int(q.get("l", 1280)), cam, s["coupure"], g), "image/jpeg"
            if action == "calage" and len(p) > 4 and p[4] == "main" and meth == "POST":
                return self.calage_main(sid, s, p[3], self.corps())
            if action == "calage":
                if meth == "POST":
                    cam = p[3]
                    b = self.corps()
                    h = float(b.get("hauteur_cam", s.get("hauteur_cam", 4.0)))
                    seance.modifier(sid, hauteur_cam=h)
                    inf = video.infos(s["video"])
                    cpx = int(round(s["coupure"] * inf["hauteur"]))
                    hv = cpx if cam == "cam1" else inf["hauteur"] - cpx

                    def caler(tache):
                        pr, rap = calage.ajuster(inf["largeur"], hv, b["points"], b["lignes"], s["terrain"], h, tache)
                        seance.fichier(sid, f"calage_{cam}.json").write_text(json.dumps(
                            {"p": pr, "u0": inf["largeur"] / 2, "largeur": inf["largeur"], "hauteur": hv, "rapport": rap,
                             "qualite": calage.qualite(rap), "clics": {"points": b["points"], "lignes": b["lignes"]}}), encoding="utf-8")
                        oublier_sol(sid)
                        _cache.clear()
                        tache.message = f"Calage {calage.qualite(rap)} (écart moyen {rap['ecart_moyen_px4k']} pixels)"
                        return rap
                    return taches.lancer(f"{sid}/calage_{cam}", "Calage", caler).vue()
                out = {"reperes": calage.repere_terrain(s["terrain"]), "hauteur_cam": s.get("hauteur_cam", 4.0)}
                for cam in sol.CAMS:
                    f = seance.fichier(sid, f"calage_{cam}.json")
                    out[cam] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
                return out
            if action == "disciq-choisir" and meth == "POST":
                f = choisir_fichier("Choisir l'export DiscIQ Coach (fichier .json)", ("Export DiscIQ", "*.json"))
                if not f:
                    return {"annule": True}
                json.loads(open(f, encoding="utf-8").read())          # lisible ?
                return seance.modifier(sid, disciq_fichier=str(f))
            if action == "disciq-auto" and meth == "POST":
                return disciq.importer(sid, s["disciq_fichier"])
            if action == "disciq":
                if meth == "POST":
                    f = choisir_fichier("Choisir l'export DiscIQ Coach (fichier .json)", ("Export DiscIQ", "*.json"))
                    if not f:
                        return {"annule": True}
                    return disciq.importer(sid, f)
                d = disciq.lire(sid)
                return {"disciq": None if not d else {"match": f"{d.get('teamUs')} – {d.get('teamThem')}",
                                                      "points": len(d.get("resume_points", []))}}
            if action == "points":
                if len(p) > 3 and p[3] == "proposer" and meth == "POST":
                    def prop(tache):
                        tache.progres(0.1, "Projection des joueurs sur le terrain…")
                        sol.charger(sid)
                        tache.progres(0.6, "Recherche des débuts de point…")
                        pts = points.proposer(sid)
                        tache.message = f"{len(pts)} point(s) trouvé(s)"
                        return pts
                    return taches.lancer(f"{sid}/points", "Découpage en points", prop).vue()
                if meth == "POST":
                    return points.ecrire(sid, self.corps()["points"])
                P = points.lire(sid)
                return {"points": P, "disciq": [disciq.du_point(sid, k) for k in range(len(P or []))]}
            if action == "joueurs":
                quoi = p[3] if len(p) > 3 else ""
                if quoi == "preparer" and meth == "POST":
                    return taches.lancer(f"{sid}/joueurs", "Photos des joueurs", regroupement.preparer, sid).vue()
                if quoi == "nommer" and meth == "POST":
                    b = self.corps()
                    return regroupement.nommer(sid, b["cles"], (b.get("nom") or "").strip())
                if quoi == "separer" and meth == "POST":
                    return regroupement.separer(sid, self.corps()["cles"])
                if quoi == "retirer" and meth == "POST":
                    b = self.corps()
                    return regroupement.retirer(sid, b["cle"], (b.get("nom") or "").strip())
                if quoi == "photos":
                    return regroupement.planche(sid, int(q.get("n", 0))), "image/jpeg"
                if not regroupement.pret(sid):
                    return {"pret": False}
                return {"pret": True, **regroupement.vue(sid)}
            if action == "point":
                k = int(p[3])
                quoi = p[4] if len(p) > 4 else ""
                d = suivi.dossier_point(sid, k)
                if quoi == "suivi" and meth == "POST":
                    return taches.lancer(f"{sid}/suivi_{k}", "Suivi des joueurs", suivi.suivre, sid, k).vue()
                if quoi == "qq":
                    f = d / "qq.json"
                    return {"qq": json.loads(f.read_text(encoding="utf-8")) if f.exists() else None, "saisies": suivi.saisies(sid, k),
                            "seance": s["nom"], "point": k + 1, "disciq": disciq.du_point(sid, k),
                            "propagation": json.loads((d / "propagation.json").read_text(encoding="utf-8"))
                            if (d / "propagation.json").exists() else []}
                if quoi == "photos":
                    return apparence.photos_point(sid, k) or {"joueurs": []}
                if quoi == "photos.jpg":
                    return (d / "joueurs_photos.jpg").read_bytes(), "image/jpeg"
                if quoi == "noms" and meth == "POST":
                    return taches.lancer(f"{sid}/noms_{k}", "Reconnaissance des joueurs", apparence.proposer, sid, k).vue()
                if quoi == "saisie" and meth == "POST":
                    b = self.corps()
                    S = suivi.saisies(sid, k)
                    col, _, cle = b["chemin"].partition("/")
                    if col == "config":
                        S["equipes"] = b["valeur"]
                    elif col in ("joueurs", "corrections", "points"):
                        if b["valeur"] is None:
                            S[col].pop(cle, None)
                        else:
                            S[col][cle] = b["valeur"]
                    else:
                        raise ValueError("saisie inconnue")
                    (d / "saisies.json").write_text(json.dumps(S, ensure_ascii=False), encoding="utf-8")
                    return {"ok": True}
                if quoi == "export" and meth == "POST":
                    typ = self.corps()["type"]
                    if typ == "donnees":
                        return export.export_donnees(sid, k)
                    f = {"plan": export.export_plan, "presentation": export.export_presentation}[typ]
                    return taches.lancer(f"{sid}/export_{typ}_{k}", "Export", f, sid, k).vue()
                if quoi == "etat":
                    S = suivi.saisies(sid, k)
                    return {**{f: (d / f).exists() for f in ("suivi.json", "plan.mp4", "presentation.mp4", "positions.csv")},
                            "nommes": sum(1 for v in S["joueurs"].values() if (v.get("name") or "").strip())}
            if action == "ouvrir" and meth == "POST":
                b = self.corps()
                cible = seance.dossier(sid) / b.get("chemin", "")
                if seance.dossier(sid).resolve() not in [cible.resolve(), *cible.resolve().parents]:
                    raise ValueError("chemin interdit")
                ouvrir(cible)
                return {"ok": True}
            if action == "detection" and meth == "POST":
                b = self.corps()
                oublier_sol(sid)
                t = taches.lancer(f"{sid}/detection", "Détection des joueurs", detection.detecter, sid,
                                  int(b.get("ips", 10)), int(b.get("taille", 1920)),
                                  float(b.get("debut", 0)), b.get("fin"))
                return t.vue()
            if action == "affinage":
                if len(p) > 3 and p[3] == "annuler" and meth == "POST":
                    r = recalage.annuler(sid)
                    oublier_sol(sid)
                    _cache.clear()
                    return r
                if meth == "POST":
                    def aff(tache):
                        r = recalage.affiner(tache, sid)
                        oublier_sol(sid)
                        _cache.clear()
                        return r
                    return taches.lancer(f"{sid}/affinage", "Affinage du calage", aff).vue()
                f = seance.fichier(sid, "calage_cam1.json")
                d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
                return {"annulable": seance.fichier(sid, "calage_cam1_avant_affinage.json").exists(),
                        "info": d.get("affinage")}
            if action == "arreter" and meth == "POST":
                taches.arreter(f"{sid}/{self.corps()['tache']}")
                return {"ok": True}
            if action == "materiel":
                return {"appareil": detection.appareil()[1]}
        raise KeyError("/".join(p))


SERVEUR = {}


def demarrer(ouvrir=True, relance=False):
    url = f"http://localhost:{PORT}"
    srv = None
    for essai in range(40 if relance else 1):          # après une mise à jour, l'ancien met un instant à libérer le port
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", PORT), Gestion)
            break
        except OSError:
            if relance:
                time.sleep(0.5)
    SERVEUR["srv"] = srv
    if srv is None:                       # déjà lancé (deuxième double-clic) : on rouvre juste la page
        print("Ultimate tracking tourne déjà : j'ouvre la page dans le navigateur.")
        webbrowser.open(url)
        return
    print(f"Ultimate tracking est lancé : {url}")
    print("Laisse cette fenêtre ouverte pendant que tu utilises le logiciel.")
    if ouvrir:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
