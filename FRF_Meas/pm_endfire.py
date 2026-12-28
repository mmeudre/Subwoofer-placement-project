"""Pressure matching sur l'end-fire 10 boites : modele monopole et FRF mesurees.

Config (maquette 1:10) : 5 rangees de 2 boites empilees, pas de 10,7 cm entre
faces avant ; sorties 1-2 = rangee avant (cote public), 9-10 = rangee arriere ;
sortie impaire = boite du bas, sortie paire = boite du haut. Mesures : maillage
de 7 x 7 cases de 43 cm devant l'array, pied a 4 micros au centre de chaque case
(196 points), fichiers meas_pointX.npz ecrits par meas_sweep.py.

Le PM remplace le preset end-fire : il calcule ses propres poids (gain et phase
par boite et par frequence), les retards de l'end-fire ne sont pas utilises.

1) Mesures / modele : pour chaque boite j et chaque frequence, ajustement d'un
   facteur complexe alpha_j(f) commun a tous les points, puis ecart entre H et
   alpha_j G_monopole (console).
2) Pressure matching, frequence par frequence, sur les 196 points (bright zone) :
   cible de module constant et de phase libre (pm.uniform_level_target), avec
   comme matrice de transfert
     - les FRF du modele monopole + image (boites identiques) ;
     - les FRF mesurees H (PM force).
   Chaque cas est resolu sans regularisation, puis avec un effort limite a
   effort_reg (eq. 16, pm.solve).
3) Deux fenetres, modele puis mesures, de 2 x 2 cartes :
     colonnes : PM sans regularisation | PM regularise
     ligne 1  : SPL moyennee sur la bande, relative a la mediane de la zone
     ligne 2  : couverture moyenne sur la bande, point par point = part de la
                bande (ponderee 1/f) ou le point est a +/- tolerance de la
                mediane ; sa moyenne sur les points est la couverture moyenne.
   Le titre donne la pire couverture et sa frequence.
4) Desactive pour l'instant (bloc commente en fin de script) : filtres du PM (module et phase de q_j(f) pour chaque
   boite), sans et avec regularisation, pour la matrice choisie par
   filter_basis. Module en dB par rapport au gain des caisses en phase
   (q = 1) ; phase relative a la sortie 1, la phase commune du PM etant libre.

Les poids sont calcules et evalues sur les memes 196 points : il n'y a pas de
points de validation independants. Les statistiques portent sur ces points ;
la carte continue du modele montre aussi le champ entre les points.
"""
import os
import sys
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'Configs of Interest', 'Algorithms'))
import pressure_matching as pm          # transfer_matrix, uniform_level_target, effort
import metrics as met                   # spatial_variance, coverage, band_average

plt.close('all')


""" Parametres """
data_dir = r'C:\Users\marti\Desktop\IMDEA\PFE\Subwoofer-placement-project\FRF_Meas\measurements\End-Fire ColRow'
config = os.path.basename(os.path.normpath(data_dir))   # nom du dossier, repris dans les titres
band = (300, 1200)                      # plage de travail [Hz] (30-120 Hz a l'echelle 1)
tolerance = 3.0                         # couverture : +/- tolerance [dB] autour de la mediane
effort_reg = 7.0                        # PM regularise : effort maximal [dB] (eq. 16), a chaque frequence
n_iter = 30                             # iterations de la cible de module constant
f_step = 1                              # une frequence sur f_step (1 : toutes, pas de 1 Hz)
reflection = 1.0                        # sol rigide
x_start_reel = 0.20                     # face avant de la rangee avant -> bord du maillage [m] (None : valeur des fichiers)

# Geometrie de la maquette (x = 0 sur la face avant de la rangee avant, y = 0 sur l'axe)
c = 343.0
n_rows = 5                              # 5 rangees de 2 boites empilees
z_hp1 = 0.04                            # centre du HP de la boite du bas [m]
h_box = 0.082                           # hauteur d'une boite [m]
pitch = c/(4*800)                       # pas entre faces avant [m] : lambda/4 a 800 Hz = 10,7 cm
front_first = True                      # sorties 1-2 = rangee avant ; False = rangee arriere

filter_basis = 'FRF mesurees'          # filtres traces : 'FRF mesurees' ou 'FRF du modele monopole'

# Carte continue du modele
map_step = 0.03                        # pas de la grille [m]
map_fstep = 5                           # une frequence sur map_fstep pour la carte


def array_geometry(n_boxes):
    """Sources (n_boxes, 3) dans l'ordre des sorties : rangee k//2 (0 = avant),
    boite du bas pour une sortie impaire, du haut pour une sortie paire."""
    if n_boxes != 2*n_rows:
        raise SystemExit(f'{n_boxes} boites dans les fichiers, {2*n_rows} attendues')
    k = np.arange(n_boxes)
    row = k//2 if front_first else n_rows - 1 - k//2
    return np.c_[-row*pitch, np.zeros(n_boxes), z_hp1 + (k % 2)*h_box]


""" Lecture des mesures """
files = glob.glob(os.path.join(data_dir, 'meas_point*.npz'))
num = lambda fp: int(''.join(filter(str.isdigit, os.path.basename(fp))))
files = sorted((fp for fp in files if num(fp) > 0), key=num)     # sans l'essai a blanc (point 0)
if not files:
    raise SystemExit(f'Aucune mesure dans {data_dir}')
H_list, pts = [], []
for fp in files:
    with np.load(fp) as D:
        H_list.append(D['H'])           # (4 micros, n_boxes, f)
        f = D['f']
        z_mic = float(D['z_mic'])
        n_boxes = len(D['out_ch'])
        cell, n_cells = float(D['cell']), int(D['n_cells'])
        shift = 0.0 if x_start_reel is None else x_start_reel - float(D['x_start'])
        x_start = float(D['x_start']) + shift
        for x, y in D['xy']:
            pts.append([x + shift, y, z_mic])
H = np.concatenate(H_list, axis=0)      # (M, n_boxes, f)
pts = np.array(pts)
sel = (f >= band[0]) & (f <= band[1])
f, H = f[sel][::f_step], H[:, :, sel][:, :, ::f_step]
sources = array_geometry(n_boxes)
print(f'{config} : {len(files)} placements, {len(pts)} points, {n_boxes} boites, '
      f'{len(f)} frequences ({band[0]}-{band[1]} Hz)')


""" 1) Mesures / modele monopole """
G = np.stack([pm.transfer_matrix(pts, sources, fi, reflection) for fi in f], axis=2)   # (M, n_boxes, f)
alpha = np.sum(np.conj(G)*H, axis=0)/np.sum(np.abs(G)**2, axis=0)                     # (n_boxes, f)
ratio = H/(alpha[None]*G)
nmse = 10*np.log10(np.sum(np.abs(H - alpha[None]*G)**2, axis=0)/np.sum(np.abs(H)**2, axis=0))
print(f'Mesures / modele : ecart de niveau rms {np.sqrt(np.mean((20*np.log10(np.abs(ratio)))**2)):.2f} dB, '
      f'ecart de phase median {np.median(np.abs(np.degrees(np.angle(ratio)))):.1f} deg, '
      f'NMSE moyenne {nmse.mean():.1f} dB')


""" 2) Pressure matching, frequence par frequence """
def pm_weights(T, effort_max):
    """Poids q (n_boxes, f) du PM a cible de module constant sur les M points.
    T (M, n_boxes, f) : FRF utilisees (modele G ou mesures H). effort_max = None :
    PM non regularise."""
    return np.stack([pm.uniform_level_target(T[:, :, k], effort_max, n_iter) for k in range(T.shape[2])], axis=1)


def band_level(p, f):
    """SPL moyennee sur la bande [dB] par point : moyenne energetique de |p|^2
    ponderee 1/f (chaque octave pese autant, comme metrics.band_average). p (f, M)."""
    return 10*np.log10(met.band_average((np.abs(p)**2).T, f))


def coverage_map(p, p_zone, f):
    """Part de la bande (ponderee 1/f) ou chaque point est a +/- tolerance de la
    mediane de la zone a cette frequence. p (f, N) : points de la carte,
    p_zone (f, M) : bright zone, qui fixe la mediane."""
    D = met.spl(p) - np.median(met.spl(p_zone), axis=1, keepdims=True)
    return met.band_average((np.abs(D) <= tolerance).T.astype(float), f)


regs = {'sans regularisation': None, f'regularise (effort <= {effort_reg:g} dB)': effort_reg}
bases = {'FRF du modele monopole': G, 'FRF mesurees': H}
res = {}
for basis, T in bases.items():
    for reg, e_max in regs.items():
        q = pm_weights(T, e_max)
        p = np.einsum('mjf,jf->fm', T, q)                       # (f, M)
        L = band_level(p, f)
        cov_f = met.coverage(p, tolerance)[2]
        r = {'q': q, 'p': p, 'L': L - np.median(L),
             'var_map': np.var(L), 'var_f': met.band_average(met.spatial_variance(p), f),
             'effort': np.array([pm.effort(T[:, :, k], q[:, k]) for k in range(len(f))]),
             'cov_f': cov_f, 'cov_mean': met.band_average(cov_f, f),
             'cov_min': cov_f.min(), 'f_min': f[np.argmin(cov_f)],
             'cov_pts': coverage_map(p, p, f)}
        res[basis, reg] = r
        print(f'PM sur {basis}, {reg} : effort median {np.median(r["effort"]):.1f} dB (max {r["effort"].max():.1f}), '
              f'sigma2(f) moyenne {r["var_f"]:.2f} dB^2, couverture moyenne {100*r["cov_mean"]:.0f} %, '
              f'pire {100*r["cov_min"]:.0f} % a {r["f_min"]:.0f} Hz')

# Carte continue du modele (frequences sous-echantillonnees pour le calcul)
xg = np.arange(pts[:, 0].min() - 0.15, pts[:, 0].max() + 0.15 + map_step/2, map_step)
yg = np.arange(pts[:, 1].min() - 0.15, pts[:, 1].max() + 0.15 + map_step/2, map_step)
XG, YG = np.meshgrid(xg, yg)
grid = np.c_[XG.ravel(), YG.ravel(), np.full(XG.size, pts[:, 2].mean())]
fk = np.arange(0, len(f), map_fstep)
P_grid = {reg: np.zeros((len(fk), grid.shape[0]), complex) for reg in regs}
for n, k in enumerate(fk):
    Gk = pm.transfer_matrix(grid, sources, f[k], reflection)
    for reg in regs:
        P_grid[reg][n] = Gk @ res['FRF du modele monopole', reg]['q'][:, k]
for reg in regs:
    r = res['FRF du modele monopole', reg]
    r['L_grid'] = (band_level(P_grid[reg], f[fk]) - np.median(band_level(r['p'][fk], f[fk]))).reshape(XG.shape)
    r['cov_grid'] = coverage_map(P_grid[reg], r['p'][fk], f[fk]).reshape(XG.shape)


""" 3) Figures : une fenetre par matrice de transfert """
size = 0.19                             # cote des carres representant chaque point [m]
vmax = max(max(np.abs(r['L']).max() for r in res.values()), tolerance + 1)
spl_norm = plt.Normalize(-vmax, vmax)
cov_norm = plt.Normalize(0, 100)
spl_cmap, cov_cmap = plt.get_cmap('inferno'), plt.get_cmap('RdYlGn')
extent = (xg[0], xg[-1], yg[0], yg[-1])
zone = (x_start, -n_cells*cell/2, n_cells*cell, n_cells*cell)   # maillage de mesure (x0, y0, largeur, hauteur)


def tiles(ax, values, cmap, norm):
    for k in range(len(pts)):
        ax.add_patch(Rectangle((pts[k, 0] - size/2, pts[k, 1] - size/2), size, size,
                               facecolor=cmap(norm(values[k])), edgecolor='k', lw=0.3))


def frame(ax, title, outline):
    rows_x = -np.arange(n_rows)*pitch
    ax.plot(rows_x, np.zeros(n_rows), 's', color='k', ms=5)
    ax.annotate('end-fire', (rows_x[-1], 0), textcoords='offset points', xytext=(0, 8), fontsize=8)
    if outline:                         # contour de la bright zone sur la carte continue
        ax.add_patch(Rectangle(zone[:2], *zone[2:], fill=False, edgecolor='w', ls='--', lw=1))
    ax.set(xlim=(-(n_rows - 1)*pitch - 0.1, xg[-1]), ylim=(yg[0], yg[-1]), aspect='equal', xlabel='x [m]', ylabel='y [m]')
    ax.set_title(title, fontsize=10)


for basis in bases:
    fig, axs = plt.subplots(2, 2, figsize=(13, 10.5), layout='constrained')
    fig.canvas.manager.set_window_title(f'PM - {basis}')
    for col, reg in enumerate(regs):
        r = res[basis, reg]
        if basis == 'FRF du modele monopole':
            axs[0, col].imshow(r['L_grid'], origin='lower', extent=extent, cmap=spl_cmap, norm=spl_norm)
            axs[1, col].imshow(100*r['cov_grid'], origin='lower', extent=extent, cmap=cov_cmap, norm=cov_norm)
        else:
            tiles(axs[0, col], r['L'], spl_cmap, spl_norm)
            tiles(axs[1, col], 100*r['cov_pts'], cov_cmap, cov_norm)
        outline = basis == 'FRF du modele monopole'
        frame(axs[0, col], f'PM {reg}\nSPL moyennee {band[0]}-{band[1]} Hz : $\\sigma^2$ = {r["var_map"]:.2f} dB$^2$ '
                           f'($\\sigma^2(f)$ moyenne {r["var_f"]:.1f} dB$^2$)\n'
                           f'effort median {np.median(r["effort"]):.1f} dB, max {r["effort"].max():.1f} dB', outline)
        frame(axs[1, col], f'PM {reg}\ncouverture a $\\pm${tolerance:g} dB moyenne sur la bande : '
                           f'{100*r["cov_mean"]:.0f} %\npire couverture : {100*r["cov_min"]:.0f} % '
                           f'a {r["f_min"]:.0f} Hz', outline)
    fig.colorbar(plt.cm.ScalarMappable(norm=spl_norm, cmap=spl_cmap), ax=axs[0, :],
                 label='niveau relatif a la mediane [dB]', shrink=0.85)
    fig.colorbar(plt.cm.ScalarMappable(norm=cov_norm, cmap=cov_cmap), ax=axs[1, :],
                 label=f'part de la bande a $\\pm${tolerance:g} dB de la mediane [%]', shrink=0.85)
    fig.suptitle(f'{config} : pressure matching sur les {basis} ({len(pts)} points, '
                 f'{band[0]}-{band[1]} Hz)', fontsize=12)

# Filtres du PM : FRF q_j(f) de chaque boite, sans et avec regularisation
# (desactive pour l'instant : decommenter le bloc pour afficher la fenetre)
# k = np.arange(n_boxes)
# row = k//2 if front_first else n_rows - 1 - k//2
# colors = plt.get_cmap('viridis')(np.linspace(0, 0.9, n_rows))
# fig, axs = plt.subplots(2, 2, figsize=(14, 9), sharex=True, layout='constrained')
# fig.canvas.manager.set_window_title('Filtres du PM')
# for col, reg in enumerate(regs):
#     q = res[filter_basis, reg]['q']                             # (n_boxes, f)
#     phase = np.degrees(np.angle(q*np.conj(q[0])))              # relative a la sortie 1, dans [-180, 180]
#     for j in range(n_boxes):
#         style = dict(color=colors[row[j]], ls='-' if j % 2 == 0 else '--', lw=1,
#                      label=f'sortie {j + 1} (rangee {row[j] + 1}, {"bas" if j % 2 == 0 else "haut"})')
#         axs[0, col].semilogx(f, 20*np.log10(np.abs(q[j])), **style)
#         axs[1, col].semilogx(f, phase[j], **style)
#     axs[0, col].set(ylabel='$|q_j|$ [dB] (0 dB : gain des caisses en phase)',
#                     title=f'PM {reg}\neffort median {np.median(res[filter_basis, reg]["effort"]):.1f} dB')
#     axs[1, col].set(xlabel='f [Hz]', ylabel='phase relative a la sortie 1 [deg]', xlim=band,
#                     ylim=(-180, 180), yticks=np.arange(-180, 181, 90))
#     for a in axs[:, col]:
#         a.grid(which='both', alpha=0.4)
# axs[0, 1].legend(fontsize=7, ncol=2)
# fig.suptitle(f'{config} : filtres obtenus par PM sur les {filter_basis} '
#              f'(module et phase de chaque boite)', fontsize=12)

plt.show()
