# Lecture de la vidéo montée : caméra 1 en haut, caméra 2 en bas.
import cv2, numpy as np, threading

_caps, _verrou = {}, threading.Lock()
_pos, _der = {}, {}


def infos(chemin):
    cap = cv2.VideoCapture(str(chemin))
    if not cap.isOpened():
        raise ValueError("Vidéo illisible")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "images": n, "duree": n / fps if fps else 0, "largeur": w, "hauteur": h}


def image(chemin, t):
    """Image entière de la vidéo à l'instant t (secondes).
    Pendant la lecture, les images suivantes sont lues à la suite (bien plus rapide que de chercher chaque image)."""
    with _verrou:
        cap = _caps.get(str(chemin))
        if cap is None:
            cap = cv2.VideoCapture(str(chemin))
            _caps[str(chemin)] = cap
            _pos[str(chemin)] = -10 ** 9
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        f = int(round(max(0.0, t) * fps))
        dernier = _pos[str(chemin)]                  # numéro de la dernière image lue
        if 0 < f - dernier <= 2 * fps:
            for _ in range(f - dernier - 1):
                cap.grab()
        elif f != dernier:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        if f == dernier and str(chemin) in _der:
            return _der[str(chemin)]
        ok, fr = cap.read()
        _pos[str(chemin)] = f if ok else -10 ** 9
        if ok:
            _der[str(chemin)] = fr
    if not ok:
        raise ValueError(f"Pas d'image à {t:.1f} s")
    return fr


def vues(fr, coupure):
    """Coupe l'image montée en deux vues : (haut = caméra 1, bas = caméra 2)."""
    y = int(round(coupure * fr.shape[0]))
    return {"cam1": (fr[:y], 0), "cam2": (fr[y:], y)}


def jpeg(fr, largeur=1280, qualite=80):
    h = int(round(fr.shape[0] * largeur / fr.shape[1]))
    im = cv2.resize(fr, (largeur, h), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, qualite])[1].tobytes()


def trouver_coupure(chemin):
    """Propose la ligne entre les deux vues : là où deux lignes voisines de l'image
    diffèrent le plus, en moyenne sur plusieurs instants (c'est le raccord du montage)."""
    inf = infos(chemin)
    H = inf["hauteur"]
    score = np.zeros(H - 1)
    for k in range(1, 6):
        fr = image(chemin, inf["duree"] * k / 6)
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(float)
        score += np.abs(np.diff(g, axis=0)).mean(1)
    a, b = int(H * 0.2), int(H * 0.8)       # le raccord n'est pas tout en haut ni tout en bas
    y = a + int(np.argmax(score[a:b])) + 1
    return round(y / H, 4)
