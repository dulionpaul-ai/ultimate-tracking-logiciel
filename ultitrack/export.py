# Exports d'un point :
#  - vidéo du plan vu de dessus (courses, traînée d'une seconde, couleur = vitesse)
#  - vidéo de présentation (les deux caméras avec quadrillage et cadres discrets + le plan en grand)
#  - données des positions (CSV et JSON, 10 par seconde) pour d'autres outils (ex. DiscIQ Coach)
import csv, json, re, subprocess, numpy as np, cv2
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicSpline
from scipy.optimize import linear_sum_assignment
from . import seance, sol, video, suivi, calage

POLICES = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
           "/usr/share/fonts/opentype/inter/Inter-Bold.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
POLICES_N = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
             "/usr/share/fonts/opentype/inter/Inter-Regular.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
_pol = {}


def police(taille, gras=True):
    cle = (taille, gras)
    if cle not in _pol:
        for f in (POLICES if gras else POLICES_N):
            try:
                _pol[cle] = ImageFont.truetype(f, taille)
                break
            except OSError:
                continue
        else:
            _pol[cle] = ImageFont.load_default()
    return _pol[cle]


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


class Ecrivain:
    """Écrit une vidéo MP4 (H.264) image par image."""
    def __init__(self, chemin, w, h, ips):
        self.p = subprocess.Popen([ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{w}x{h}", "-r", str(ips), "-i", "-", "-c:v", "libx264", "-crf", "20",
                                   "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(chemin)],
                                  stdin=subprocess.PIPE)

    def ecrire(self, im):
        self.p.stdin.write(np.ascontiguousarray(im).tobytes())

    def fermer(self):
        self.p.stdin.close()
        self.p.wait()


def majuscules(v):
    """« jean-marc » → « Jean-Marc » (on ne touche pas au reste du nom)."""
    return re.sub(r"(^|[\s'’-])([^\W\d_])", lambda m: m.group(1) + m.group(2).upper(), v or "")


def charger(sid, k):
    s = seance.lire(sid)
    J = json.loads((suivi.dossier_point(sid, k) / "suivi.json").read_text(encoding="utf-8"))
    S = suivi.saisies(sid, k)
    noms = {int(n): majuscules(v.get("name", "")) for n, v in S["joueurs"].items()}
    equipe = {j["joueur"]: (S["joueurs"].get(str(j["joueur"]), {}).get("team") or ("C" if j["team"] == "clair" else "F")) for j in J}
    return s, J, noms, equipe, S["equipes"]


# ---------------------------------------------------------------- courses à 60 i/s
def courses(J, ips):
    tt = J[0]["t0"] + np.arange(len(J[0]["x"])) * J[0]["dt"]
    tv = np.arange(tt[0], tt[-1], 1 / ips)
    P, V = {}, {}
    for j in J:
        cx, cy = CubicSpline(tt, j["x"]), CubicSpline(tt, j["y"])
        P[j["joueur"]] = np.c_[cx(tv), cy(tv)]
        V[j["joueur"]] = np.clip(np.hypot(cx(tv, 1), cy(tv, 1)), 0, 9)
    return tv, P, V


ST = [(0, (80, 200, 60)), (2.5, (60, 215, 120)), (3.5, (40, 220, 230)), (5, (30, 140, 255)), (6.5, (50, 50, 235))]


def couleur_vitesse(v):
    for (a, ca), (b, cb) in zip(ST, ST[1:]):
        if v <= b:
            f = (v - a) / (b - a) if b > a else 0
            return tuple(int(ca[i] + (cb[i] - ca[i]) * max(0, f)) for i in range(3))
    return ST[-1][1]


class Plan:
    """Dessin du plan vu de dessus, dans un rectangle de w × h pixels."""
    GR, GR2, FOND = (58, 125, 52), (52, 113, 47), (28, 52, 30)

    def __init__(self, terrain, w, h, noms, equipe, equipes, focus="C", titre=None):
        self.T, self.w, self.h = terrain, w, h
        L, l = terrain["longueur"], terrain["largeur"]
        marge_h = 60 if titre else 30
        self.S = min((w - 60) / L, (h - marge_h - 40) / l)
        self.M = (w - L * self.S) / 2
        self.OY = marge_h + (h - marge_h - 40 - l * self.S) / 2
        self.noms, self.equipe, self.equipes, self.focus, self.titre = noms, equipe, equipes, focus, titre
        self.fond = self._fond()

    def X(self, x):
        return int(round((self.M + x * self.S) * 4))

    def Y(self, y):
        return int(round((self.OY + (self.T["largeur"] - y) * self.S) * 4))

    def _fond(self):
        L, l, e = self.T["longueur"], self.T["largeur"], self.T["en_but"]
        im = np.full((self.h, self.w, 3), self.FOND, np.uint8)
        nb = max(1, int(round(L / 4)))
        for i in range(nb):                                  # bandes de tonte
            x1 = self.M + i * L / nb * self.S
            cv2.rectangle(im, (int(x1), int(self.OY)), (int(x1 + L / nb * self.S), int(self.OY + l * self.S)), self.GR if i % 2 else self.GR2, -1)
        for a, b in [((0, 0), (L, 0)), ((0, l), (L, l)), ((0, 0), (0, l)), ((L, 0), (L, l)), ((e, 0), (e, l)), ((L - e, 0), (L - e, l))]:
            cv2.line(im, (self.X(a[0]), self.Y(a[1])), (self.X(b[0]), self.Y(b[1])), (235, 240, 235), 3, cv2.LINE_AA, 2)
        for y in np.arange(0, l, 1.0):
            cv2.line(im, (self.X(L / 2), self.Y(y)), (self.X(L / 2), self.Y(y + 0.5)), (200, 215, 200), 2, cv2.LINE_AA, 2)
        pil = Image.fromarray(im[..., ::-1])
        d = ImageDraw.Draw(pil)
        f = police(max(14, int(self.S * 0.9)), False)
        for txt, x, ang in ((self.equipes.get("F", ""), e / 2, 90), (self.equipes.get("C", ""), L - e / 2, -90)):
            if not txt:
                continue
            tw = int(d.textlength(txt, font=f)) + 10
            tmp = Image.new("RGBA", (tw, f.size + 12), (0, 0, 0, 0))
            ImageDraw.Draw(tmp).text((5, 2), txt, font=f, fill=(255, 255, 255, 150))
            tmp = tmp.rotate(ang, expand=True)
            pil.paste(tmp, (int(self.M + x * self.S - tmp.width / 2), int(self.OY + l / 2 * self.S - tmp.height / 2)), tmp)
        d.text((self.w / 2, self.OY + l * self.S + 8), "côté caméras", font=police(15, False), fill=(170, 200, 170), anchor="ma")
        if self.titre:
            d.text((self.M, 14), self.titre, font=police(30), fill=(255, 255, 255))
        lx, ly = self.w - self.M - 330, 18                    # légende des vitesses
        for i in range(260):
            c = couleur_vitesse(i / 260 * 7)
            d.line([(lx + i, ly), (lx + i, ly + 14)], fill=c[::-1])
        d.text((lx - 8, ly + 7), "trottine", font=police(14, False), fill=(120, 220, 120), anchor="rm")
        d.text((lx + 268, ly + 7), "sprint", font=police(14, False), fill=(240, 90, 90), anchor="lm")
        return np.array(pil)[..., ::-1].copy()

    def image(self, k, tv, P, V, trainee=1.0, ips=60, temps=True):
        im = self.fond.copy()
        L_ = int(trainee * ips)
        ordre = sorted(P, key=lambda p: self.equipe[p] == self.focus)
        for p in ordre:                                        # traînées
            foc = self.equipe[p] == self.focus
            a, pp = max(0, k - L_), P[p]
            for q in range(a, k):
                age = (k - q) / L_
                c = couleur_vitesse(V[p][q]) if foc else (150, 160, 150)
                mix = 0.15 + 0.85 * (1 - age) if foc else 0.5 * (1 - age)
                cc = tuple(int(self.GR[z] + (c[z] - self.GR[z]) * mix) for z in range(3))
                th = max(1, int((12 if foc else 5) * (1 - age * 0.6) * self.S / 39))
                cv2.line(im, (self.X(pp[q, 0]), self.Y(pp[q, 1])), (self.X(pp[q + 1, 0]), self.Y(pp[q + 1, 1])), cc, th, cv2.LINE_AA, 2)
        r = int(self.S * 0.42 * 4)
        etiquettes = []
        for p in ordre:                                        # pastilles
            foc = self.equipe[p] == self.focus
            x, y = P[p][k]
            c = (self.X(x), self.Y(y))
            fill = (245, 245, 245) if self.equipe[p] == "C" else (70, 45, 30)
            if not foc:
                fill = tuple(int(v * 0.7 + 18) for v in fill)
            cv2.circle(im, c, r + 8, (20, 20, 20), -1, cv2.LINE_AA, 2)
            cv2.circle(im, c, r, fill, -1, cv2.LINE_AA, 2)
            if foc:
                cv2.circle(im, c, r + 8, couleur_vitesse(V[p][k]), 6, cv2.LINE_AA, 2)
            etiquettes.append((p, c, foc))
        pil = Image.fromarray(im[..., ::-1])
        d = ImageDraw.Draw(pil)
        fn, fl = police(max(11, int(self.S * 0.38))), police(max(13, int(self.S * 0.5)))
        for p, c, foc in etiquettes:
            cx, cy = c[0] / 4, c[1] / 4
            d.text((cx, cy), str(p), font=fn, fill=(20, 20, 20) if self.equipe[p] == "C" else (230, 230, 230), anchor="mm")
            if foc:
                d.text((cx + self.S * 0.75, cy), self.noms.get(p) or f"Joueur {p}", font=fl, fill=(255, 255, 255),
                       anchor="lm", stroke_width=3, stroke_fill=(15, 30, 15))
        if temps:
            d.text((self.w - self.M, self.OY + self.T["largeur"] * self.S + 8), f"{tv[k]:.1f} s".replace(".", ","),
                   font=police(26), fill=(255, 255, 255), anchor="ra")
        return np.array(pil)[..., ::-1]


def export_plan(tache, sid, k, ips=60):
    s, J, noms, equipe, equipes = charger(sid, k)
    tv, P, V = courses(J, ips)
    pl = Plan(s["terrain"], 1920, 1080, noms, equipe, equipes, titre=f"{s['nom']} – point {k + 1}")
    out = suivi.dossier_point(sid, k) / "plan.mp4"
    ec = Ecrivain(out, 1920, 1080, ips)
    for i in range(len(tv)):
        ec.ecrire(pl.image(i, tv, P, V, ips=ips))
        if i % 60 == 0:
            tache.progres(i / len(tv), f"Vidéo du plan : {tv[i] - tv[0]:.0f} s sur {tv[-1] - tv[0]:.0f} s")
    ec.fermer()
    tache.message = f"Vidéo enregistrée : {out}"
    return {"fichier": str(out)}


# ---------------------------------------------------------------- vidéo de présentation
def export_presentation(tache, sid, k, ips=30):
    s, J, noms, equipe, equipes = charger(sid, k)
    T = s["terrain"]
    inf = video.infos(s["video"])
    W, H = 1920, 1080
    cpx = int(round(s["coupure"] * inf["hauteur"]))
    cams = sol.cameras(sid)
    poscams = {c: cam.C[:2] for c, cam in cams.items()}
    # deux vues côte à côte en haut, chacune 950 de large
    vues = {"cam1": dict(off=0, h=cpx), "cam2": dict(off=cpx, h=inf["hauteur"] - cpx)}
    for v in vues.values():
        v["s"] = 950 / inf["largeur"]
        v["hh"] = int(round(v["h"] * v["s"]))
    hmax = max(v["hh"] for v in vues.values())
    for (c, v), x in zip(vues.items(), (8, 962)):
        v["x"], v["y"] = x, 64 + (hmax - v["hh"]) // 2
    # quadrillage léger, sur la partie du terrain que chaque caméra compte
    grilles = {}
    for c, v in vues.items():
        col = np.zeros((v["hh"], 950, 3), np.uint8)
        a = np.zeros((v["hh"], 950), np.float32)
        def trait(world, rgb, alpha):
            uv = cams[c].sol_vers_pixel(world) * v["s"]
            m = np.zeros_like(a, dtype=np.uint8)
            for p, q in zip(uv[:-1], uv[1:]):
                if np.all(np.isfinite([*p, *q])) and np.abs([*p, *q]).max() < 5000:
                    cv2.line(m, tuple(int(z * 8) for z in p), tuple(int(z * 8) for z in q), 255, 1, cv2.LINE_AA, 3)
            f = m / 255 * alpha
            col[f > 0.01] = rgb
            np.maximum(a, f, out=a)
        X = np.linspace(0, T["longueur"], 200)
        garde = np.array([sol.garder(c, x, T["largeur"] / 2, poscams, T) for x in X])
        lo, hi = (X[garde].min(), X[garde].max()) if garde.any() else (0, T["longueur"])
        for x in np.arange(0, T["longueur"] + .01, 2):
            if lo - 1 <= x <= hi + 1:
                trait(np.c_[np.full(60, x), np.linspace(0, T["largeur"], 60)], (160, 255, 255), .16)
        for y in np.arange(0, T["largeur"] + .01, 2):
            trait(np.c_[np.linspace(lo, hi, 120), np.full(120, y)], (160, 255, 255), .16)
        for x in (0, T["en_but"], T["longueur"] / 2, T["longueur"] - T["en_but"], T["longueur"]):
            if lo - 1 <= x <= hi + 1:
                trait(np.c_[np.full(60, x), np.linspace(0, T["largeur"], 60)], (90, 235, 255), .38)
        for y in (0, T["largeur"]):
            trait(np.c_[np.linspace(lo, hi, 120), np.full(120, y)], (90, 235, 255), .38)
        grilles[c] = (col, a[..., None])
    # cadres des joueurs toutes les 0,1 s
    G = {}
    for g in sol.charger(sid):
        G.setdefault(round(g[1], 1), []).append(g)
    n = len(J[0]["x"])
    CAD = {c: {} for c in vues}
    for i in range(n):
        t = round(J[0]["t0"] + i * J[0]["dt"], 1)
        Pp = np.array([[j["x"][i], j["y"][i]] for j in J])
        for c in vues:
            L = [g for g in G.get(t, []) if g[0] == c]
            if not L:
                continue
            C = np.array([[np.hypot(p[0] - g[2], p[1] - g[3]) for g in L] for p in Pp])
            tol = np.array([1.5 + 0.2 * max(0, np.hypot(g[2] - poscams[c][0], g[3] - poscams[c][1]) - 14) for g in L])
            A, B = linear_sum_assignment(np.where(C < tol[None], C, 1e3))
            for p, q in zip(A, B):
                if C[p, q] < tol[q]:
                    CAD[c][(J[p]["joueur"], i)] = L[q][8:12]
    tv, P, V = courses(J, ips)
    pl = Plan(T, 1360, 714, noms, equipe, equipes)
    fond = Image.new("RGB", (W, H), Plan.FOND)
    d = ImageDraw.Draw(fond)
    d.text((16, 14), "Ultimate tracking", font=police(30), fill=(255, 255, 255))
    d.text((310, 24), f"{s['nom']}  ·  point {k + 1}", font=police(18, False), fill=(190, 220, 195))
    for c, lab in (("cam1", "Caméra 1"), ("cam2", "Caméra 2")):
        v = vues[c]
        d.rounded_rectangle((v["x"] + 8, v["y"] + 8, v["x"] + 112, v["y"] + 34), 6, fill=(20, 30, 22))
        d.text((v["x"] + 18, v["y"] + 11), lab, font=police(16), fill=(255, 230, 0))
    fond = np.array(fond)[..., ::-1].copy()
    cap = cv2.VideoCapture(str(s["video"]))
    cap.set(cv2.CAP_PROP_POS_MSEC, tv[0] * 1000)
    vf = inf["fps"]
    out = suivi.dossier_point(sid, k) / "presentation.mp4"
    ec = Ecrivain(out, W, H, ips)
    t_lu, fr = -1, None
    for kk in range(len(tv)):
        t = tv[kk]
        while t_lu < t - 0.5 / vf:                          # on avance dans la vidéo jusqu'à l'instant t
            ok, fr2 = cap.read()
            if not ok:
                break
            fr, t_lu = fr2, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if fr is None:
            break
        im = fond.copy()
        f = (t - J[0]["t0"]) / J[0]["dt"]
        i = int(np.floor(f)); r = f - i
        for c, v in vues.items():
            vue = cv2.resize(fr[v["off"]:v["off"] + v["h"]], (950, v["hh"]), interpolation=cv2.INTER_AREA).astype(np.float32)
            col, a = grilles[c]
            vue = (vue * (1 - a) + col[..., ::-1] * a).astype(np.uint8)
            cal = vue.copy()
            for j in J:
                p = j["joueur"]
                A_, B_ = CAD[c].get((p, i)), CAD[c].get((p, i + 1))
                b = [x + (y - x) * r for x, y in zip(A_, B_)] if A_ and B_ else (A_ if A_ and r < .5 else (B_ if B_ and r >= .5 else None))
                if not b:
                    continue
                x1, y1, x2, y2 = [int(round(z * v["s"])) for z in b]
                cl = equipe[p] == "C"
                cv2.rectangle(cal, (x1, y1), (x2, y2), (255, 255, 255) if cl else (40, 30, 25), 1, cv2.LINE_AA)
            vue = cv2.addWeighted(cal, .55, vue, .45, 0)
            im[v["y"]:v["y"] + v["hh"], v["x"]:v["x"] + 950] = vue
        im[362:362 + 714, 280:280 + 1360] = pl.image(kk, tv, P, V, ips=ips, temps=False)
        cv2.putText(im, f"{t:.1f} s".replace(".", ","), (1790, 44), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        ec.ecrire(im)
        if kk % 30 == 0:
            tache.progres(kk / len(tv), f"Vidéo de présentation : {t - tv[0]:.0f} s sur {tv[-1] - tv[0]:.0f} s")
    ec.fermer()
    tache.message = f"Vidéo enregistrée : {out}"
    return {"fichier": str(out)}


# ---------------------------------------------------------------- données
def export_donnees(sid, k):
    s, J, noms, equipe, equipes = charger(sid, k)
    tt = J[0]["t0"] + np.arange(len(J[0]["x"])) * J[0]["dt"]
    lignes = []
    for j in J:
        x, y = np.array(j["x"]), np.array(j["y"])
        v = np.r_[0, np.hypot(np.diff(x), np.diff(y)) / j["dt"]] * 3.6
        for i, t in enumerate(tt):
            lignes.append({"temps_video_s": round(float(t), 1), "point": k + 1, "joueur": j["joueur"],
                           "nom": noms.get(j["joueur"], ""), "equipe": equipes.get(equipe[j["joueur"]], equipe[j["joueur"]]),
                           "x_m": round(float(x[i]), 2), "y_m": round(float(y[i]), 2),
                           "vitesse_kmh": round(float(v[i]), 1), "vu": j["vu"][i]})
    lignes.sort(key=lambda l: (l["temps_video_s"], l["joueur"]))
    d = suivi.dossier_point(sid, k)
    with open(d / "positions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]), delimiter=";")
        w.writeheader()
        w.writerows(lignes)
    resume = [{"joueur": j["joueur"], "nom": noms.get(j["joueur"], ""), "equipe": equipes.get(equipe[j["joueur"]], ""),
               "distance_m": j["dist"]} for j in J]
    (d / "positions.json").write_text(json.dumps({"seance": s["nom"], "point": k + 1, "terrain": s["terrain"],
                                                  "repere": "X le long du terrain (0 → longueur), Y en travers (0 = touche côté caméras), en mètres",
                                                  "joueurs": resume, "positions": lignes}, ensure_ascii=False), encoding="utf-8")
    return {"csv": str(d / "positions.csv"), "json": str(d / "positions.json")}
