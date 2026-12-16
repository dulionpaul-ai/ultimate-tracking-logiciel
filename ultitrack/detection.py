# Détection des personnes sur chaque vue avec YOLO (modèle gratuit d'Ultralytics).
# Sur une carte graphique NVIDIA, c'est 10 à 30 fois plus rapide que sur le processeur.
# Sortie par caméra : [t, x1, y1, x2, y2, confiance, b, g, r]
#   coordonnées en pixels de la vue (pleine résolution), couleur moyenne du torse.
import json, cv2
from . import seance, video

MODELE = "yolo11m.pt"


def appareil():
    try:
        import torch
        if torch.cuda.is_available():
            return 0, f"carte graphique ({torch.cuda.get_device_name(0)})"
    except Exception:
        pass
    return "cpu", "processeur (lent)"


def charger_modele():
    from ultralytics import YOLO
    dossier = seance.racine() / "modeles"
    dossier.mkdir(exist_ok=True)
    chemin = dossier / MODELE
    if chemin.exists():
        return YOLO(str(chemin))
    m = YOLO(MODELE)                       # téléchargé automatiquement la première fois
    try:
        import shutil
        shutil.copy(m.ckpt_path, chemin)
    except Exception:
        pass
    return m


def couleur_torse(im, x1, y1, x2, y2):
    cx1, cx2 = int(x1 + (x2 - x1) * .3), int(x1 + (x2 - x1) * .7)
    ty1, ty2 = int(y1 + (y2 - y1) * .2), int(y1 + (y2 - y1) * .45)
    if ty2 <= ty1 or cx2 <= cx1:
        return [0, 0, 0]
    return [round(v) for v in im[ty1:ty2, cx1:cx2].reshape(-1, 3).mean(0)]


def detecter(tache, sid, ips=10, taille=1920, debut=0.0, fin=None):
    s = seance.lire(sid)
    chemin, coupure = s["video"], s["coupure"]
    dev, nom_dev = appareil()
    tache.progres(0, f"Chargement du modèle ({nom_dev})…")
    m = charger_modele()
    inf = video.infos(chemin)
    fin = min(fin or inf["duree"], inf["duree"])
    cap = cv2.VideoCapture(str(chemin))
    vf = inf["fps"]
    pas = max(1, round(vf / ips))
    i0 = int(debut * vf)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    out = {"cam1": [], "cam2": []}
    i = i0
    while i < fin * vf and cap.grab():
        if (i - i0) % pas == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            t = round(i / vf, 3)
            for cam, (im, _) in video.vues(fr, coupure).items():
                r = m.predict(im, imgsz=taille, classes=[0], conf=0.15, device=dev, verbose=False)[0]
                for bx in r.boxes:
                    x1, y1, x2, y2 = [float(v) for v in bx.xyxy[0]]
                    out[cam].append([t, round(x1), round(y1), round(x2), round(y2),
                                     round(float(bx.conf), 2)] + couleur_torse(im, x1, y1, x2, y2))
            tache.progres((t - debut) / max(1e-6, fin - debut),
                          f"Détection des joueurs : {t:.0f} s sur {fin:.0f} s ({nom_dev})")
        i += 1
    cap.release()
    for cam, L in out.items():
        seance.fichier(sid, f"detections_{cam}.json").write_text(json.dumps(L, separators=(",", ":")), encoding="utf-8")
    n = sum(len(L) for L in out.values())
    tache.message = f"{n} personnes repérées"
    return {"detections": n}
