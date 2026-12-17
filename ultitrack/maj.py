# Mise à jour en un clic : le programme est publié sur un dépôt GitHub public
# (sans vidéo ni données de match). Le logiciel compare sa version à celle du dépôt,
# télécharge le programme, remplace son dossier ultitrack/ et redémarre.
import io, re, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

from . import __version__

DEPOT = "dulionpaul-ai/ultimate-tracking-logiciel"
BRUT = f"https://raw.githubusercontent.com/{DEPOT}/main/"
ZIP = f"https://codeload.github.com/{DEPOT}/zip/refs/heads/main"
API = f"https://api.github.com/repos/{DEPOT}/contents/"   # sans la mémoire de 5 min de raw.githubusercontent
ATTENTE = 100                                  # GitHub accepte 60 questions par heure : on ne redemande pas avant 100 s
_dernier = {"t": 0.0, "r": None}
ICI = Path(__file__).resolve().parent          # …/programme/ultitrack
PROGRAMME = ICI.parent                         # …/programme
CODE_REDEMARRER = 42                           # le lanceur relance le logiciel quand il voit ce code


def dev():
    """Version de travail (dossier git de Claude) : pas de mise à jour automatique."""
    return any((p / ".git").exists() for p in ICI.parents)


def num(v):
    return tuple(int(x) for x in re.findall(r"\d+", v))


def _lire(url, delai=8, entetes=None):
    req = urllib.request.Request(url, headers={"User-Agent": "ultimate-tracking", "Cache-Control": "no-cache", **(entetes or {})})
    with urllib.request.urlopen(req, timeout=delai) as r:
        return r.read()


def nouveautes(texte, depuis):
    """Lignes « 0.5.1 : … » plus récentes que la version installée."""
    out = []
    for l in texte.splitlines():
        m = re.match(r"\s*(\d+(?:\.\d+)+)\s*:\s*(.+)", l)
        if m and num(m.group(1)) > num(depuis):
            out.append(f"{m.group(1)} : {m.group(2).strip()}")
    return out


def _fichier(chemin):
    """Un fichier du dépôt public : d'abord par l'API (toujours à jour), sinon par raw (peut dater de 5 min)."""
    try:
        return _lire(API + chemin + "?ref=main", entetes={"Accept": "application/vnd.github.raw"})
    except Exception:
        return _lire(BRUT + chemin)


def etat():
    if _dernier["r"] and time.time() - _dernier["t"] < ATTENTE:
        return _dernier["r"]
    r = _etat()
    _dernier.update(t=time.time(), r=r)
    return r


def _etat():
    r = {"actuelle": __version__, "dev": dev()}
    try:
        init = _fichier("ultitrack/__init__.py").decode("utf-8")
        derniere = re.search(r'__version__\s*=\s*"([^"]+)"', init).group(1)
        r["derniere"] = derniere
        r["dispo"] = num(derniere) > num(__version__)
        if r["dispo"]:
            try:
                r["nouveautes"] = nouveautes(_fichier("ultitrack/nouveautes.txt").decode("utf-8"), __version__)
            except Exception:
                r["nouveautes"] = []
    except Exception as e:
        r["dispo"], r["erreur"] = False, f"Pas de connexion au dépôt ({e.__class__.__name__})"
    return r


def installer(tache):
    if dev():
        raise RuntimeError("Version de travail : mise à jour désactivée")
    tache.progres(0.05, "Téléchargement de la nouvelle version…")
    z = zipfile.ZipFile(io.BytesIO(_lire(ZIP, delai=60)))
    racine = z.namelist()[0].split("/")[0]
    tmp = PROGRAMME / "_maj"
    shutil.rmtree(tmp, ignore_errors=True)
    tache.progres(0.4, "Décompression…")
    for i in z.infolist():
        rel = i.filename[len(racine) + 1:]
        if not rel or i.is_dir() or not (rel.startswith("ultitrack/") or rel == "requirements.txt"):
            continue
        f = tmp / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(z.read(i))
    neuf = tmp / "ultitrack"
    m = re.search(r'__version__\s*=\s*"([^"]+)"', (neuf / "__init__.py").read_text("utf-8"))
    if not m or not (neuf / "serveur.py").exists() or not (neuf / "web" / "index.html").exists():
        raise RuntimeError("Paquet téléchargé incomplet : rien n'a été changé")
    version = m.group(1)

    # outils de calcul : seulement si la liste a changé (même règle que l'installateur)
    req_neuf = tmp / "requirements.txt"
    installe = Path(sys.executable).parent / "installe.txt"
    if req_neuf.exists() and (not installe.exists() or installe.read_bytes() != req_neuf.read_bytes()):
        tache.progres(0.5, "Installation de nouveaux outils de calcul (quelques minutes)…")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-warn-script-location",
                        "--disable-pip-version-check", "-q", "-r", str(req_neuf)], check=True)
        shutil.copyfile(req_neuf, installe)

    tache.progres(0.9, "Remplacement du programme…")
    ancien = PROGRAMME / "_ultitrack_ancien"
    shutil.rmtree(ancien, ignore_errors=True)
    try:
        ICI.rename(ancien)
    except OSError:                             # Windows refuse parfois de renommer un dossier utilisé :
        shutil.copytree(neuf, ICI, dirs_exist_ok=True)   # on écrase alors les fichiers un par un
    else:
        try:
            neuf.rename(ICI)
        except Exception:
            ancien.rename(ICI)                  # on remet l'ancienne version
            raise
    if req_neuf.exists():
        shutil.copyfile(req_neuf, PROGRAMME / "requirements.txt")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(ancien, ignore_errors=True)
    tache.message = f"Version {version} installée, redémarrage…"
    return {"version": version}


def redemarrer_bientot(srv=None):
    """Quitte le logiciel avec le code 42 : le lanceur le relance aussitôt (sans rouvrir le navigateur)."""
    import os, threading

    def fin():
        time.sleep(1.0)
        if srv:
            try:
                srv.server_close()
            except Exception:
                pass
        if os.environ.get("UT_BOUCLE") == "1":
            os._exit(CODE_REDEMARRER)
        # lancé autrement (ancien lanceur) : on démarre soi-même la nouvelle version dans une nouvelle fenêtre
        drapeaux = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen([sys.executable, "-X", "utf8", "-m", "ultitrack", "--sans-navigateur", "--relance"],
                         cwd=str(PROGRAMME), creationflags=drapeaux)
        os._exit(0)
    threading.Thread(target=fin, daemon=True).start()
