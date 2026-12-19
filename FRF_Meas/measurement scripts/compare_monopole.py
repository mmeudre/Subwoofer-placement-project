"""Comparaison des FRF mesurees au modele monopole + image (sol rigide).

Config : Vertical stack, 6 boites, maquette 1:10. Mesures : 4 placements du
pied a 4 micros, soit 16 points (dossier 'measurements/Test vertical Stack').

Les FRF mesurees contiennent, en plus de la propagation, la reponse propre de
chaque HP (et de son ampli) et la latence de la chaine. Pour ne comparer que
la propagation, on ajuste pour chaque boite j et chaque frequence un facteur
complexe alpha_j(f) commun a tous les points (moindres carres) :
    alpha_j = sum_p conj(G_pj) H_pj / sum_p |G_pj|^2
puis on compare H_pj a alpha_j G_pj. L'ecart restant ne vient que de la
variation spatiale : c'est ce que le modele doit decrire.
"""
import os
import sys
import glob
import numpy as np
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', '..', 'Configs of Interest', 'Algorithms'))
import pressure_matching as pm          # transfer_matrix : monopole + image
import metrics as met                   # spl, spatial_variance, coverage
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch, Rectangle

plt.close('all')


""" Donnees """
data_dir = os.path.join(here, '..', 'measurements', 'Test vertical Stack')
band = (300, 1200)                      # plage de travail [Hz]


""" Geometrie mesuree (repere : x = 0 sur la face avant du stack, y = 0 sur son axe) """
z_hp1 = 0.04                            # centre du HP de la boite 1 [m]
h_box = 0.082                           # hauteur d'une boite [m]
n_boxes = 6
sources = np.c_[np.zeros(n_boxes), np.zeros(n_boxes), z_hp1 + h_box*np.arange(n_boxes)]

z_mic = 0.16                            # hauteur des tetes de micros [m]
d = 0.1875                              # ecart entre micros sur le pied [m]
centres = {1: (1.06, 0.645),            # centre du pied pour chaque placement (x, y) [m]
           2: (1.06, -0.645),
           3: (2.35, -0.645),
           4: (2.35, 0.645)}
# Micros 1-2 cote HP, 3-4 cote public ; le micro 2 est du cote y- (verifie par
# les temps de vol : 1,7 cm d'ecart rms, contre 8 cm pour l'orientation inverse)
offsets = np.array([[-d/2, +d/2], [-d/2, -d/2], [+d/2, +d/2], [+d/2, -d/2]])
reflection = 1.0                        # sol rigide


""" Lecture des mesures """
files = sorted(glob.glob(os.path.join(data_dir, 'meas_point*.npz')),
               key=lambda fp: int(''.join(filter(str.isdigit, os.path.basename(fp)))))
H_list, pts, labels = [], [], []
for fp in files:
    with np.load(fp) as D:
        p = int(D['point'])
        H_list.append(D['H'])           # (4 micros, 6 boites, f)
        f = D['f']
    for m in range(4):
        pts.append([centres[p][0] + offsets[m, 0], centres[p][1] + offsets[m, 1], z_mic])
        labels.append(f'p{p}m{m + 1}')
H = np.concatenate(H_list, axis=0)      # (16, 6, f)
pts = np.array(pts)
sel = (f >= band[0]) & (f <= band[1])
f, H = f[sel], H[:, :, sel]
print(f'{len(files)} fichiers, {H.shape[0]} points, {H.shape[1]} boites, {len(f)} frequences')


""" Modele et ajustement de alpha_j(f) """
G = np.stack([pm.transfer_matrix(pts, sources, fi, reflection) for fi in f], axis=2)   # (16, 6, f)
alpha = np.sum(np.conj(G)*H, axis=0)/np.sum(np.abs(G)**2, axis=0)                     # (6, f)
H_mod = alpha[None]*G
ratio = H/H_mod
err_dB = 20*np.log10(np.abs(ratio))                         # ecart de niveau mesure / modele
err_deg = np.degrees(np.angle(ratio))                       # ecart de phase
nmse = 10*np.log10(np.sum(np.abs(H - H_mod)**2, axis=0)/np.sum(np.abs(H)**2, axis=0))  # (6, f)


""" Resume """
print(f'Ecart de niveau, rms sur tous les points, boites et frequences : {np.sqrt(np.mean(err_dB**2)):.2f} dB')
print(f'Ecart de phase, mediane de |ecart| : {np.median(np.abs(err_deg)):.1f} deg')
print('Ecart de niveau rms par boite [dB] : ' + ' '.join(f'{np.sqrt(np.mean(err_dB[:, j]**2)):.2f}' for j in range(n_boxes)))
print('Erreur relative (NMSE) moyenne par boite [dB] : ' + ' '.join(f'{nmse[j].mean():.1f}' for j in range(n_boxes)))
rms_pt = np.sqrt(np.mean(err_dB**2, axis=(1, 2)))
for k in np.argsort(rms_pt)[::-1][:4]:
    print(f'  points les moins bien decrits : {labels[k]} (x = {pts[k, 0]:.2f}, y = {pts[k, 1]:+.2f}) : {rms_pt[k]:.2f} dB rms')


""" Figures """
# 1) Geometrie, vue de dessus, avec l'ecart de niveau rms de chaque point
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(sources[:, 0], sources[:, 1], 's', color='k', ms=10, label='stack (6 boites)')
sc = ax.scatter(pts[:, 0], pts[:, 1], c=rms_pt, cmap='inferno_r', s=120, vmin=0, edgecolors='k')
for k in range(len(pts)):
    ax.annotate(labels[k], pts[k, :2], textcoords='offset points', xytext=(6, 6), fontsize=7)
fig.colorbar(sc, ax=ax, label='ecart de niveau rms [dB]')
ax.set(xlabel='x [m]', ylabel='y [m]', title='Points de mesure et ecart au modele', aspect='equal')
ax.legend(loc='upper right', fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()

# 2) Erreur relative (NMSE) en fonction de la frequence, par boite
fig, ax = plt.subplots(figsize=(9, 4.5))
for j in range(n_boxes):
    ax.semilogx(f, nmse[j], lw=1, label=f'boite {j + 1}')
ax.set(xlim=band, xlabel='f [Hz]', ylabel='NMSE [dB]',
       title='Ecart mesure / modele monopole (0 dB : aucune ressemblance)')
ax.grid(which='both', alpha=0.4)
ax.legend(ncol=3, fontsize=8)
fig.tight_layout()

# 3) |H| mesure et modele pour chaque point, une boite par colonne (boites 1 et 6)
fig, axs = plt.subplots(4, 2, figsize=(12, 10), sharex=True, sharey=True)
for col, j in enumerate((0, n_boxes - 1)):
    for p in range(4):
        a = axs[p, col]
        for m in range(4):
            k = 4*p + m
            l, = a.semilogx(f, 20*np.log10(np.abs(H[k, j])), lw=1, label=f'micro {m + 1}')
            a.semilogx(f, 20*np.log10(np.abs(H_mod[k, j])), '--', lw=1, color=l.get_color())
        a.set(title=f'Boite {j + 1}, placement {p + 1}')
        a.grid(which='both', alpha=0.4)
for a in axs[:, 0]:
    a.set_ylabel('|H| [dB]')
for a in axs[-1]:
    a.set_xlabel('f [Hz]')
axs[0, 0].legend(fontsize=7, ncol=2, title='trait plein : mesure, tirets : modele', title_fontsize=7)
fig.tight_layout()


""" 4) Carte de SPL et carte de couverture : modele et mesures, toutes boites en phase """
f_show = 800.0                          # frequence affichee [Hz] (80 Hz a l'echelle 1)
tolerance = 3.0                         # couverture : +/- tolerance [dB] autour de la mediane
use_alpha = False                       # False : modele des simulations (boites identiques)
                                        # True : modele recale sur la reponse mesuree de chaque HP
fi = np.argmin(np.abs(f - f_show))
w = alpha[:, fi] if use_alpha else np.ones(n_boxes)

# Pression aux 16 points (stack en phase) et sur une grille fine pour le modele
p_meas = H[:, :, fi].sum(axis=1)
p_mod = G[:, :, fi] @ w
xg = np.arange(0.85, 2.60, 0.01)
yg = np.arange(-0.90, 0.905, 0.01)
XG, YG = np.meshgrid(xg, yg)
grid = np.c_[XG.ravel(), YG.ravel(), np.full(XG.size, z_mic)]
p_grid = (pm.transfer_matrix(grid, sources, f[fi], reflection) @ w).reshape(XG.shape)   # meme G que p_mod

# Niveaux relatifs a la mediane des 16 points (les mesures n'ont pas d'unite absolue)
L_meas = met.spl(p_meas) - np.median(met.spl(p_meas))
L_mod = met.spl(p_mod) - np.median(met.spl(p_mod))
L_grid = met.spl(p_grid) - np.median(met.spl(p_mod))
var_meas, var_mod = met.spatial_variance(p_meas), met.spatial_variance(p_mod)
_, _, cov_meas = met.coverage(p_meas, tolerance)
_, _, cov_mod = met.coverage(p_mod, tolerance)

def classes(L):
    """0 : sous la mediane - tolerance, 1 : dans la tolerance, 2 : au-dessus."""
    return np.where(L < -tolerance, 0, np.where(L > tolerance, 2, 1))

cov_cmap = ListedColormap(['royalblue', 'limegreen', 'red'])
cov_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cov_cmap.N)
vmax = max(np.abs(L_meas).max(), np.abs(L_mod).max(), tolerance + 1)
spl_norm = plt.Normalize(-vmax, vmax)

def tiles(ax, values, cmap, norm):
    """Un carre de cote d par point de mesure, colore par sa valeur."""
    for k in range(len(pts)):
        ax.add_patch(Rectangle((pts[k, 0] - d/2, pts[k, 1] - d/2), d, d,
                               facecolor=cmap(norm(values[k])), edgecolor='k', lw=0.6))

def frame(ax, title):
    ax.plot(sources[0, 0], 0, 's', color='k', ms=9)
    ax.annotate('stack', (sources[0, 0], 0), textcoords='offset points', xytext=(6, -3), fontsize=8)
    ax.set(xlim=(-0.05, xg[-1]), ylim=(yg[0], yg[-1]), aspect='equal', xlabel='x [m]', ylabel='y [m]')
    ax.set_title(title, fontsize=10)

fig, axs = plt.subplots(2, 2, figsize=(12, 9))
extent = (xg[0], xg[-1], yg[0], yg[-1])
inferno = plt.get_cmap('inferno')

# SPL : modele (carte continue + les 16 points), mesures (16 points)
im = axs[0, 0].imshow(L_grid, origin='lower', extent=extent, cmap=inferno, norm=spl_norm, alpha=0.85)
tiles(axs[0, 0], L_mod, inferno, spl_norm)
frame(axs[0, 0], f'Modele monopole : SPL a {f[fi]:.0f} Hz\n$\\sigma^2$ = {var_mod:.2f} dB$^2$ (16 points)')
tiles(axs[0, 1], L_meas, inferno, spl_norm)
frame(axs[0, 1], f'Mesures : SPL a {f[fi]:.0f} Hz\n$\\sigma^2$ = {var_meas:.2f} dB$^2$ (16 points)')
fig.colorbar(im, ax=axs[0], label='niveau relatif a la mediane [dB]', shrink=0.9)

# Couverture : memes classes que pour les configs
axs[1, 0].imshow(classes(L_grid), origin='lower', extent=extent, cmap=cov_cmap, norm=cov_norm, alpha=0.5)
tiles(axs[1, 0], classes(L_mod), cov_cmap, cov_norm)
frame(axs[1, 0], f'Modele monopole : couverture = {100*cov_mod:.0f} %')
tiles(axs[1, 1], classes(L_meas), cov_cmap, cov_norm)
frame(axs[1, 1], f'Mesures : couverture = {100*cov_meas:.0f} %')
axs[1, 1].legend(handles=[Patch(facecolor='royalblue', label=f'< mediane - {tolerance:g} dB'),
                          Patch(facecolor='limegreen', label=f'mediane $\\pm$ {tolerance:g} dB'),
                          Patch(facecolor='red', label=f'> mediane + {tolerance:g} dB')],
                 loc='upper left', fontsize=8)
fig.suptitle('Vertical stack, 6 boites en phase : modele et mesures sur les 16 points '
             + ('(modele recale sur chaque HP)' if use_alpha else '(boites identiques)'), fontsize=11)
print(f'A {f[fi]:.0f} Hz : variance spatiale {var_mod:.2f} (modele) / {var_meas:.2f} dB^2 (mesures), '
      f'couverture {100*cov_mod:.0f} % / {100*cov_meas:.0f} %')

plt.show()
