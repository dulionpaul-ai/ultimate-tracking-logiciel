# Nettoyage des trajectoires, après le suivi :
# 1. Anti-sauts : en Ultimate on saute beaucoup. Quand un joueur saute, ses pieds montent dans
#    l'image et, pour la caméra, il a l'air de s'éloigner. Un saut donne donc toujours un
#    aller-retour court « plus loin de la caméra ». On l'efface avec une « ouverture » :
#    minimum glissant puis maximum glissant de la distance à la caméra, sur 0,7 s.
#    Les vraies courses (plus longues) passent sans être modifiées.
# 2. Lissage selon la confiance : loin des caméras, la mesure est moins précise. Un filtre de
#    Kalman (aller-retour) suit un mouvement réaliste de joueur et pèse chaque mesure selon
#    sa précision : il ne « croit » pas un déplacement de 3 m en 0,2 s à 25 m de la caméra.
import numpy as np
from scipy.ndimage import minimum_filter1d, maximum_filter1d


def anti_sauts(x, y, cams, duree=0.7, dt=0.1):
    x, y = np.asarray(x, float).copy(), np.asarray(y, float).copy()
    n = len(x)
    if n < 3:
        return x, y
    C = np.array(cams, float)
    proche = np.argmin([[np.hypot(xi - c[0], yi - c[1]) for c in C] for xi, yi in zip(x, y)], axis=1)
    w = max(3, int(round(duree / dt)) | 1)
    debut = 0
    for i in range(1, n + 1):                       # par morceaux où la même caméra est la plus proche
        if i == n or proche[i] != proche[debut]:
            c = C[proche[debut]]
            sl = slice(debut, i)
            dx, dy = x[sl] - c[0], y[sl] - c[1]
            r = np.hypot(dx, dy)
            if len(r) >= w:
                r2 = maximum_filter1d(minimum_filter1d(r, w, mode="nearest"), w, mode="nearest")
                k = r2 / np.maximum(r, 1e-6)
                x[sl], y[sl] = c[0] + dx * k, c[1] + dy * k
            debut = i
    return x, y


def kalman(x, y, vu, cams, dt=0.1, acc=3.0):
    """Lissage aller-retour (Rauch-Tung-Striebel), vitesse constante + accélérations limitées."""
    n = len(x)
    C = np.array(cams, float)
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
    q = acc ** 2
    Q = q * np.array([[dt**4 / 4, 0, dt**3 / 2, 0], [0, dt**4 / 4, 0, dt**3 / 2],
                      [dt**3 / 2, 0, dt**2, 0], [0, dt**3 / 2, 0, dt**2]])
    Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
    xs = np.zeros((n, 4)); Ps = np.zeros((n, 4, 4)); xp = np.zeros((n, 4)); Pp = np.zeros((n, 4, 4))
    s = np.array([x[0], y[0], 0, 0]); P = np.diag([1, 1, 4, 4])
    for i in range(n):
        if i:
            s, P = F @ s, F @ P @ F.T + Q
        xp[i], Pp[i] = s, P
        d = min(np.hypot(x[i] - c[0], y[i] - c[1]) for c in C)
        sig = (0.25 + 0.035 * d + 0.0012 * d * d) * (1 if vu[i] else 4)   # précision de la mesure (m)
        z = np.array([x[i], y[i]])
        Sm = Hm @ P @ Hm.T + np.eye(2) * sig ** 2
        K = P @ Hm.T @ np.linalg.inv(Sm)
        s = s + K @ (z - Hm @ s)
        P = (np.eye(4) - K @ Hm) @ P
        xs[i], Ps[i] = s, P
    for i in range(n - 2, -1, -1):                   # retour : on profite aussi du futur
        G = Ps[i] @ F.T @ np.linalg.inv(Pp[i + 1])
        xs[i] = xs[i] + G @ (xs[i + 1] - xp[i + 1])
        Ps[i] = Ps[i] + G @ (Ps[i + 1] - Pp[i + 1]) @ G.T
    return xs[:, 0], xs[:, 1]


def nettoyer(x, y, vu, cams, dt=0.1):
    x2, y2 = anti_sauts(x, y, cams, dt=dt)
    return kalman(x2, y2, vu, cams, dt=dt)
