"""Fabrique le paquet Windows tout-en-un : Python 3.12 (NuGet) + le programme + l'installateur.
Usage : python3 construire.py [dossier_de_sortie]   → UltimateTracking-<version>.zip
Le ZIP n'est jamais mis dans le dépôt (trop gros) : il est publié comme « release » GitHub."""
import io, shutil, sys, urllib.request, zipfile
from pathlib import Path

ICI = Path(__file__).resolve().parent
LOGICIEL = ICI.parent
PY_VERSION = "3.12.10"
URL = f"https://api.nuget.org/v3-flatcontainer/python/{PY_VERSION}/python.{PY_VERSION}.nupkg"


def crlf(texte):
    return texte.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


def main():
    sortie = Path(sys.argv[1] if len(sys.argv) > 1 else LOGICIEL.parent / "apercu").resolve()
    sortie.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(LOGICIEL))
    from ultitrack import __version__
    cache = sortie / f"python.{PY_VERSION}.nupkg"
    if not cache.exists():
        print("Téléchargement de Python", PY_VERSION, "pour Windows…")
        urllib.request.urlretrieve(URL, cache)
    nom = f"UltimateTracking-{__version__}"
    zf = sortie / f"{nom}.zip"
    with zipfile.ZipFile(cache) as src, zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for i in src.infolist():                        # Python complet (dossier tools/ du paquet NuGet)
            if i.filename.startswith("tools/") and not i.is_dir():
                z.writestr(f"{nom}/python/{i.filename[6:]}", src.read(i))
        for f in sorted((LOGICIEL / "ultitrack").rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f"{nom}/programme/{f.relative_to(LOGICIEL).as_posix()}")
        z.write(LOGICIEL / "requirements.txt", f"{nom}/programme/requirements.txt")
        z.writestr(f"{nom}/programme/Ultimate tracking.bat", crlf((ICI / "lanceur.bat").read_text("utf-8")))
        z.writestr(f"{nom}/Installer Ultimate tracking.bat", crlf((ICI / "installer.bat").read_text("utf-8")))
        z.writestr(f"{nom}/LISEZMOI.txt", crlf((ICI / "LISEZMOI.txt").read_text("utf-8")))
    print(zf, round(zf.stat().st_size / 1e6, 1), "Mo")


if __name__ == "__main__":
    main()
