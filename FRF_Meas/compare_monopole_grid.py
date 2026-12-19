"""Comparaison mesures / modele monopole + image sur la grille de mesure finale.

Configs (maquette 1:10) : 'Vertical Stack 6boxes' (6 boites empilees, en
phase) ou 'End-fire 10boxes' (5 rangees de 2 boites empilees, preset end-fire).
Mesures : maillage de 7 x 7 cases de 43 cm, pied a 4 micros au centre de chaque
case (196 points), fichiers meas_pointX.npz ecrits par meas_sweep.py, ranges
dans measurements/<config>. Les positions des micros sont lues dans les
fichiers (cles 'xy' et 'z_mic').

1) Propagation : pour chaque boite j et chaque frequence, on ajuste un facteur
   complexe alpha_j(f) commun a tous les points (reponse du HP, latence), puis
   on compare H a alpha_j G_monopole. L'ecart restant est la part de variation
   spatiale que le modele ne decrit pas.
2) Cartes : array avec son preset (retards et gains appliques au traitement
   sur les FRF mesurees), SPL moyenne sur la bande de mesure et couverture a
   +/- 3 dB de la mediane (metrics.py), modele et mesures cote a cote, plus la
   carte des ecarts.
"""
import os
import sys
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch, Rectangle

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'Configs of Interest', 'Algorithms'))
import pressure_matching as pm          # transfer_matrix : monopole + image
import metrics as met                   # spl, spatial_variance, coverage, band_average

# plt.close('all')


""" Parametres """
data_dir = r'C:\Users\marti\Desktop\IMDEA\PFE\Subwoofer-placement-project\FRF_Meas\measurements\Vertical Stack 6boxes'
config = os.path.basename(os.path.normpath(data_dir))   # nom du dossier : choisit la geometrie (Vertical... / End-fire...)
band = (300, 1200)                      # plage de travail [Hz] (30-120 Hz a l'echelle 1)
tolerance = 3.0                         # couverture : +/- tolerance [dB] autour de la mediane
use_alpha = False                       # cartes du modele : False = boites identiques (comme les simulations)
                                        # True = modele recale sur la reponse mesuree de chaque HP
equalize = True                         # True : un gain fixe par boite, applique au traitement, ramene chaque
                                        # boite au niveau moyen (equivalent d'un reglage de gain d'ampli) ;
                                        # utile quand l'array melange des HP de sensibilites differentes
reflection = 1.0                        # sol rigide
x_start_reel = 0.20                     # face avant du stack -> bord du maillage, reel [m] (None : valeur des fichiers)
                                        # 0,20 m mesure (temps de vol : 0,186 m) ; une partie des fichiers du
                                        # Vertical stack a ete ecrite avec x_start = 1,15 m, corrige ici fichier par fichier

# Geometrie de la maquette (x = 0 sur la face avant la plus en avant, y = 0 sur l'axe)
c = 343.0
z_hp1 = 0.04                            # centre du HP d'une boite posee au sol [m]
h_box = 0.082                           # hauteur d'une boite [m]
pitch = c/(4*800)                       # end-fire : lambda/4 a 800 Hz (80 Hz a l'echelle 1) = 10,7 cm
front_first = True                      # end-fire : sorties 1-2 = rangee avant (cote public) ; False = rangee arriere


def array_geometry(config, n_boxes):
    """Sources (n_boxes, 3) dans l'ordre des sorties, retards tau [s] et gains du preset.

    Vertical Stack : boite k au-dessus de la boite k-1, toutes en phase.
    End-fire 10boxes : 5 rangees de 2 boites empilees ; sortie impaire = boite du
    bas, sortie paire = boite du haut ; la rangee arriere emet en premier, chaque
    rangee plus en avant est retardee de pitch/c (end-fire classique)."""
    if config.lower().startswith('vertical'):
        src = np.c_[np.zeros(n_boxes), np.zeros(n_boxes), z_hp1 + h_box*np.arange(n_boxes)]
        return src, np.zeros(n_boxes), np.ones(n_boxes), 'boites en phase'
    if config.lower().startswith('end-fire'):
        n_rows = n_boxes//2
        k = np.arange(n_boxes)
        row = k//2 if front_first else n_rows - 1 - k//2      # 0 = rangee avant
        src = np.c_[-row*pitch, np.zeros(n_boxes), z_hp1 + (k % 2)*h_box]
        tau = (n_rows - 1 - row)*pitch/c
        return src, tau, np.ones(n_boxes), f'preset end-fire ({pitch*100:.1f} cm, {pitch/c*1e3:.3f} ms par rangee)'
    raise SystemExit(f'Config inconnue : {config}')


""" Lecture des mesures """
files = glob.glob(os.path.join(data_dir, 'meas_point*.npz'))
files = sorted((fp for fp in files if int(''.join(filter(str.isdigit, os.path.basename(fp)))) > 0),
               key=lambda fp: int(''.join(filter(str.isdigit, os.path.basename(fp)))))   # sans l'essai a blanc
if not files:
    raise SystemExit(f'Aucune mesure dans {data_dir}')
H_list, pts, labels = [], [], []
for fp in files:
    with np.load(fp) as D:
        p = int(D['point'])
        H_list.append(D['H'])           # (4 micros, n_boxes, f)
        f = D['f']
        z_mic = float(D['z_mic']) if 'z_mic' in D else 0.16
        n_boxes = len(D['out_ch'])
        shift = 0.0 if x_start_reel is None else x_start_reel - float(D['x_start'])   # correction de x
        for m, (x, y) in enumerate(D['xy']):
            pts.append([x + shift, y, z_mic])
            labels.append(f'p{p}m{m + 1}')
H = np.concatenate(H_list, axis=0)      # (M, n_boxes, f)
pts = np.array(pts)
sel = (f >= band[0]) & (f <= band[1])
f, H = f[sel], H[:, :, sel]
sources, tau, gain, preset = array_geometry(config, n_boxes)
print(f'{config} : {len(files)} placements, {len(pts)} points, {n_boxes} boites, {len(f)} frequences ({band[0]}-{band[1]} Hz)')


""" 1) Propagation : ajustement de alpha_j(f) et ecarts """
G = np.stack([pm.transfer_matrix(pts, sources, fi, reflection) for fi in f], axis=2)   # (M, n_boxes, f)
alpha = np.sum(np.conj(G)*H, axis=0)/np.sum(np.abs(G)**2, axis=0)                     # (n_boxes, f)
H_mod = alpha[None]*G
ratio = H/H_mod
err_dB = 20*np.log10(np.abs(ratio))
err_deg = np.degrees(np.angle(ratio))
nmse = 10*np.log10(np.sum(np.abs(H - H_mod)**2, axis=0)/np.sum(np.abs(H)**2, axis=0))  # (n_boxes, f)
print(f'Propagation : ecart de niveau rms {np.sqrt(np.mean(err_dB**2)):.2f} dB, '
      f'ecart de phase median {np.median(np.abs(err_deg)):.1f} deg, NMSE moyenne {nmse.mean():.1f} dB')
print('  NMSE moyenne par boite [dB] : ' + ' '.join(f'{v:.1f}' for v in nmse.mean(axis=1)))
box_level = 10*np.log10(np.mean(np.abs(alpha)**2, axis=1))      # niveau propre de chaque boite (HP + ampli)
print('  Niveau propre de chaque boite / moyenne [dB] : ' + ' '.join(f'{v:+.1f}' for v in box_level - box_level.mean()))


""" 2) Array avec son preset : SPL moyennee sur la bande et couverture """
# Retards et gains du preset appliques au traitement, sur les FRF de chaque boite
q = (gain[:, None]*np.exp(-2j*np.pi*f[None, :]*tau[:, None]))   # (n_boxes, f)
g_eq = np.ones(n_boxes)
if equalize:                            # gain fixe par boite : niveau propre ramene a la moyenne
    g_eq = 10**(-(box_level - box_level.mean())/20)
    print('  Egalisation des boites, gain applique [dB] : ' + ' '.join(f'{v:+.1f}' for v in 20*np.log10(g_eq)))
q_meas = q*g_eq[:, None]                # preset + egalisation, applique aux FRF mesurees
w = q_meas*alpha if use_alpha else q    # modele : boites identiques, ou recale sur les HP mesures (+ egalisation)
p_meas = np.einsum('mjf,jf->fm', H, q_meas)                 # (f, M)
p_mod = np.einsum('mjf,jf->fm', G, w)                       # (f, M)

def band_level(p, f):
    """SPL moyennee sur la bande [dB] : moyenne energetique de |p|^2, ponderee 1/f
    (chaque octave pese autant, comme metrics.band_average)."""
    return 10*np.log10(met.band_average((np.abs(p)**2).T, f))

L_meas = band_level(p_meas, f)
L_mod = band_level(p_mod, f)
L_meas -= np.median(L_meas)                                 # niveaux relatifs a la mediane
L_mod -= np.median(L_mod)
var_meas, var_mod = np.var(L_meas), np.var(L_mod)
cov_map_meas = np.mean(np.abs(L_meas) <= tolerance)
cov_map_mod = np.mean(np.abs(L_mod) <= tolerance)
cov_f_meas = met.coverage(p_meas, tolerance)[2]             # couverture a chaque frequence
cov_f_mod = met.coverage(p_mod, tolerance)[2]
print(f'SPL moyennee sur la bande : variance spatiale {var_mod:.2f} (modele) / {var_meas:.2f} dB^2 (mesures), '
      f'couverture {100*cov_map_mod:.0f} % / {100*cov_map_meas:.0f} %')
print(f'Couverture frequence par frequence, moyennee (1/f) : {100*met.band_average(cov_f_mod, f):.0f} % (modele) / '
      f'{100*met.band_average(cov_f_meas, f):.0f} % (mesures)')

# Carte continue du modele (frequences sous-echantillonnees pour le calcul)
step = 0.03
xg = np.arange(pts[:, 0].min() - 0.15, pts[:, 0].max() + 0.15 + step/2, step)
yg = np.arange(pts[:, 1].min() - 0.15, pts[:, 1].max() + 0.15 + step/2, step)
XG, YG = np.meshgrid(xg, yg)
grid = np.c_[XG.ravel(), YG.ravel(), np.full(XG.size, pts[:, 2].mean())]
fk = np.arange(0, len(f), 5)
P2 = np.zeros((len(fk), grid.shape[0]))
for n, k in enumerate(fk):
    P2[n] = np.abs(pm.transfer_matrix(grid, sources, f[k], reflection) @ w[:, k])**2
L_grid = 10*np.log10(met.band_average(P2.T, f[fk])).reshape(XG.shape)
L_grid -= np.median(band_level(p_mod[fk], f[fk]))


""" Figures """
# Propagation : NMSE en fonction de la frequence
fig, ax = plt.subplots(figsize=(9, 4.5))
for j in range(n_boxes):
    ax.semilogx(f, nmse[j], lw=1, label=f'boite {j + 1}')
ax.set(xlim=band, xlabel='f [Hz]', ylabel='NMSE [dB]',
       title='Ecart mesure / modele monopole par boite (0 dB : aucune ressemblance)')
ax.grid(which='both', alpha=0.4)
ax.legend(ncol=3, fontsize=8)
fig.tight_layout()

# Cartes : SPL et couverture, modele / mesures / ecart
size = 0.19                             # cote des carres representant chaque point [m]
cov_cmap = ListedColormap(['royalblue', 'limegreen', 'red'])
cov_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cov_cmap.N)
vmax = max(np.abs(L_meas).max(), np.abs(L_mod).max(), tolerance + 1)
spl_norm = plt.Normalize(-vmax, vmax)
diff = L_meas - L_mod
dmax = max(np.abs(diff).max(), 1.0)
diff_norm = plt.Normalize(-dmax, dmax)
inferno, rdbu = plt.get_cmap('inferno'), plt.get_cmap('RdBu_r')

def classes(L):
    """0 : sous la mediane - tolerance, 1 : dans la tolerance, 2 : au-dessus."""
    return np.where(L < -tolerance, 0, np.where(L > tolerance, 2, 1))

def tiles(ax, values, cmap, norm):
    for k in range(len(pts)):
        ax.add_patch(Rectangle((pts[k, 0] - size/2, pts[k, 1] - size/2), size, size,
                               facecolor=cmap(norm(values[k])), edgecolor='k', lw=0.3))

def frame(ax, title):
    ax.plot(0, 0, 's', color='k', ms=8)
    ax.annotate('stack', (0, 0), textcoords='offset points', xytext=(6, -3), fontsize=8)
    ax.set(xlim=(-0.1, xg[-1]), ylim=(yg[0], yg[-1]), aspect='equal', xlabel='x [m]', ylabel='y [m]')
    ax.set_title(title, fontsize=10)

fig, axs = plt.subplots(2, 3, figsize=(17, 10), layout='constrained')
extent = (xg[0], xg[-1], yg[0], yg[-1])
avg = f'moyenne {band[0]}-{band[1]} Hz'

im = axs[0, 0].imshow(L_grid, origin='lower', extent=extent, cmap=inferno, norm=spl_norm)
frame(axs[0, 0], f'Modele monopole : SPL ({avg})\n$\\sigma^2$ = {var_mod:.2f} dB$^2$ sur les {len(pts)} points')
tiles(axs[0, 1], L_meas, inferno, spl_norm)
frame(axs[0, 1], f'Mesures : SPL ({avg})\n$\\sigma^2$ = {var_meas:.2f} dB$^2$')
fig.colorbar(im, ax=axs[0, :2], label='niveau relatif a la mediane [dB]', shrink=0.85)
tiles(axs[0, 2], diff, rdbu, diff_norm)
frame(axs[0, 2], f'Mesures - modele\nrms {np.sqrt(np.mean(diff**2)):.2f} dB, max {np.abs(diff).max():.1f} dB')
fig.colorbar(plt.cm.ScalarMappable(norm=diff_norm, cmap=rdbu), ax=axs[0, 2], label='ecart [dB]', shrink=0.85)

axs[1, 0].imshow(classes(L_grid), origin='lower', extent=extent, cmap=cov_cmap, norm=cov_norm)
frame(axs[1, 0], f'Modele monopole : couverture = {100*cov_map_mod:.0f} %')
tiles(axs[1, 1], classes(L_meas), cov_cmap, cov_norm)
frame(axs[1, 1], f'Mesures : couverture = {100*cov_map_meas:.0f} %')
axs[1, 1].legend(handles=[Patch(facecolor='royalblue', label=f'< mediane - {tolerance:g} dB'),
                          Patch(facecolor='limegreen', label=f'mediane $\\pm$ {tolerance:g} dB'),
                          Patch(facecolor='red', label=f'> mediane + {tolerance:g} dB')],
                 loc='upper right', fontsize=7)
a = axs[1, 2]
a.semilogx(f, 100*cov_f_mod, label=f'modele ({100*met.band_average(cov_f_mod, f):.0f} % en moyenne)')
a.semilogx(f, 100*cov_f_meas, label=f'mesures ({100*met.band_average(cov_f_meas, f):.0f} % en moyenne)')
a.set(xlim=band, ylim=(0, 102), xlabel='f [Hz]', ylabel='couverture [%]',
      title=f'Couverture a $\\pm${tolerance:g} dB, frequence par frequence')
a.grid(which='both', alpha=0.4)
a.legend(fontsize=8)
fig.suptitle(f'{config}, {preset} : modele monopole et mesures ({len(pts)} points) '
             + ('- modele recale sur chaque HP' if use_alpha else '- boites identiques'), fontsize=12)

plt.show()
