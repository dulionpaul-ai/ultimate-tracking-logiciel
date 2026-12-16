"""Publie le programme sur le dépôt public (mise à jour en un clic chez l'utilisateur).
Usage : python3 publier.py [dossier_du_depot_public]   (par défaut ../../../ultimate-tracking-logiciel)
Ne copie que le code : ni vidéo, ni données de match, ni prénoms."""
import re, shutil, subprocess, sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
LOGICIEL = ICI.parent
PUBLIC = Path(sys.argv[1] if len(sys.argv) > 1 else LOGICIEL.parent.parent / "ultimate-tracking-logiciel").resolve()
SIGNATURE = ("Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
             "Claude-Session: https://claude.ai/code/session_016cnb79q2YwX8iHJmqcPy5R")
TEXTE = {".py", ".html", ".txt", ".bat", ".md", ".js", ".css"}


def anonyme(t):
    return re.sub(r"\bPaul\b", "l'utilisateur", t)


def copier(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in TEXTE:
        dst.write_text(anonyme(src.read_text("utf-8")), encoding="utf-8", newline="")
    else:
        shutil.copyfile(src, dst)


def main():
    if not (PUBLIC / ".git").exists():
        sys.exit(f"Dépôt public introuvable : {PUBLIC}")
    for d in ("ultitrack", "paquet"):
        shutil.rmtree(PUBLIC / d, ignore_errors=True)
    for f in sorted((LOGICIEL / "ultitrack").rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            copier(f, PUBLIC / f.relative_to(LOGICIEL))
    for f in ("lanceur.bat", "installer.bat", "LISEZMOI.txt", "construire.py", "publier.py"):
        copier(ICI / f, PUBLIC / "paquet" / f)
    copier(LOGICIEL / "requirements.txt", PUBLIC / "requirements.txt")
    copier(LOGICIEL / "lancer.bat", PUBLIC / "lancer.bat")
    copier(LOGICIEL / "LISEZMOI.md", PUBLIC / "README.md")
    for f in PUBLIC.rglob("*"):
        if f.is_file() and ".git" not in f.parts and f.suffix in TEXTE and re.search(r"\bPaul\b", f.read_text("utf-8", "ignore")):
            sys.exit(f"Prénom resté dans {f}")
    sys.path.insert(0, str(LOGICIEL))
    from ultitrack import __version__
    git = lambda *a: subprocess.run(["git", "-C", str(PUBLIC), *a], check=True, capture_output=True, text=True).stdout
    git("add", "-A")
    if not git("status", "--porcelain").strip():
        print("Rien de nouveau à publier.")
        return
    git("commit", "-q", "-m", f"Version {__version__}\n\n" + SIGNATURE)
    print(f"Version {__version__} prête dans {PUBLIC} (reste à pousser).")


if __name__ == "__main__":
    main()
