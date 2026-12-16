# Modèle de caméra grand angle (fisheye) : passe d'un point du terrain (mètres) à un pixel de la vue,
# et inversement. Paramètres p = [cx, cy, hauteur, cap, inclinaison, roulis, focale, v0, k1, k2] ;
# le centre horizontal de l'image u0 est le milieu de la vue.
# Terrain : X le long (0 → longueur), Y en travers (0 = touche côté caméras), sol à Z = 0.
import numpy as np


def rot(cap, incl, roulis):
    cy, sy = np.cos(cap), np.sin(cap)
    cp, sp = np.cos(incl), np.sin(incl)
    cr, sr = np.cos(roulis), np.sin(roulis)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    B = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])          # caméra de base regardant le long de +X
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rr = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rr @ Rp @ B @ Rz.T                                  # monde → caméra


class Camera:
    def __init__(self, p, u0):
        self.p = [float(v) for v in p]
        self.C = np.array(p[0:3], float)
        self.R = rot(p[3], p[4], p[5])
        self.f, self.v0, self.k1, self.k2, self.u0 = p[6], p[7], p[8], p[9], u0

    def sol_vers_pixel(self, g):
        g = np.asarray(g, float).reshape(-1, 2)
        c = (np.c_[g, np.zeros(len(g))] - self.C) @ self.R.T
        r = np.hypot(c[:, 0], c[:, 1])
        th = np.arctan2(r, c[:, 2])
        td = th * (1 + self.k1 * th ** 2 + self.k2 * th ** 4)
        s = np.where(r > 1e-9, td / np.maximum(r, 1e-9), 0)
        uv = np.stack([self.u0 + self.f * c[:, 0] * s, self.v0 + self.f * c[:, 1] * s], 1)
        uv[th > 1.45] = np.nan                                  # derrière la caméra ou trop au bord
        return uv

    def pixel_vers_sol(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        x = (uv[:, 0] - self.u0) / self.f
        y = (uv[:, 1] - self.v0) / self.f
        td = np.hypot(x, y)
        th = td.copy()
        for _ in range(20):                                     # on inverse la déformation (Newton)
            fth = th * (1 + self.k1 * th ** 2 + self.k2 * th ** 4) - td
            d = 1 + 3 * self.k1 * th ** 2 + 5 * self.k2 * th ** 4
            th = th - fth / d
        r = np.tan(np.clip(th, 0, 1.5))
        s = np.where(td > 1e-9, r / np.maximum(td, 1e-9), 1)
        d = np.stack([x * s, y * s, np.ones_like(x)], 1) @ self.R
        t = -self.C[2] / d[:, 2]
        g = self.C[None, :2] + t[:, None] * d[:, :2]
        g[t <= 0] = 1e3                                         # regard au-dessus de l'horizon
        return g
