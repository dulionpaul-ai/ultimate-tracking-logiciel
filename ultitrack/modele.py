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


def correction_locale(src, cible, sigma, seuil=0.0, lam=1e-6):
    """Petite déformation de l'image qui amène exactement chaque point src (pixels) sur sa cible,
    et s'efface en s'éloignant (cloches de largeur sigma). Renvoie {centres, coefs, sigma} ou None."""
    src, cible = np.asarray(src, float).reshape(-1, 2), np.asarray(cible, float).reshape(-1, 2)
    if not len(src):
        return None
    d2 = ((src[:, None, :] - src[None, :, :]) ** 2).sum(-1)
    r = cible - src
    n = np.linalg.norm(r, axis=1, keepdims=True)
    r = r * np.clip(1 - seuil / np.maximum(n, 1e-9), 0, 1)     # les petits écarts (imprécision du geste) sont ignorés
    phi = np.exp(-d2 / (2 * sigma ** 2)) + lam * np.eye(len(src))
    a = np.linalg.solve(phi, r)
    return {"centres": src.round(2).tolist(), "coefs": a.round(3).tolist(), "sigma": float(sigma)}


class Camera:
    @classmethod
    def depuis(cls, d):
        """Caméra d'un fichier de calage (avec sa correction locale s'il y en a une)."""
        return cls(d["p"], d["u0"], d.get("correction"))

    def __init__(self, p, u0, correction=None):
        self.corr = None
        if correction:
            self.corr = (np.array(correction["centres"], float).reshape(-1, 2),
                         np.array(correction["coefs"], float).reshape(-1, 2), float(correction["sigma"]))
        self.p = [float(v) for v in p]
        self.C = np.array(p[0:3], float)
        self.R = rot(p[3], p[4], p[5])
        # 11e paramètre (facultatif) : décalage horizontal du centre de l'objectif (image recadrée)
        self.f, self.v0, self.k1, self.k2 = p[6], p[7], p[8], p[9]
        self.u0 = u0 + (float(p[10]) if len(p) > 10 else 0.0)

    def _dep(self, uv):
        c, a, s = self.corr
        d2 = ((uv[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2 / (2 * s ** 2)) @ a

    def sol_vers_pixel(self, g):
        uv = self._modele_vers_pixel(g)
        if self.corr is not None:
            ok = np.all(np.isfinite(uv), 1)
            uv[ok] = uv[ok] + self._dep(uv[ok])
        return uv

    def _modele_vers_pixel(self, g):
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
        if self.corr is not None:                               # on retire la correction locale (point fixe)
            q = uv.copy()
            for _ in range(8):
                q = uv - self._dep(q)
            uv = q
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
