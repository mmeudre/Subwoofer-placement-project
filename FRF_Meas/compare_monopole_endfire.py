"""Comparaison mesures / modele monopole + image pour l'end-fire 10 boites.

Config (maquette 1:10) : 5 rangees de 2 boites empilees (agencement C), sorties
1-2 = rangee avant (cote public), 9-10 = rangee arriere ; sortie impaire = boite
du bas, sortie paire = boite du haut. Mesures : maillage de 7 x 7 cases de 43 cm
devant l'array, pied a 4 micros au centre de chaque case (196 points), fichiers
meas_pointX.npz ecrits par meas_sweep.py dans measurements/End-Fire ColRow.

0) Geometrie : position x de chaque boite ajustee sur les mesures (temps de vol
   et decroissance), pour verifier l'ordre des rangees et le pas reel.
1) Propagation : pour chaque boite j et chaque frequence, on ajuste un facteur
   complexe alpha_j(f) commun a tous les points (reponse du HP, latence), puis
   on compare H a alpha_j G_monopole.
2) Cartes : preset end-fire (retards appliques au traitement sur les FRF
   mesurees), SPL moyennee sur la bande et couverture a +/- 3 dB de la mediane
   (metrics.py), modele et mesures cote a cote, plus la carte des ecarts.

Limite : le maillage est uniquement devant l'array, le rejet arriere de
l'end-fire n'est pas mesure.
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
import metrics as met                   # spl, coverage, band_average

# plt.close('all')


""" Parametres """
data_dir = r'C:\Users\marti\Desktop\IMDEA\PFE\Subwoofer-placement-project\FRF_Meas\measurements\End-Fire ColRow'
config = os.path.basename(os.path.normpath(data_dir))   # nom du dossier, repris dans les titres
band = (300, 1200)                      # plage de travail [Hz] (30-120 Hz a l'echelle 1)
tolerance = 3.0                         # couverture : +/- tolerance [dB] autour de la mediane
use_alpha = False                       # cartes du modele : False = boites identiques (comme les simulations)
                                        # True = modele recale sur la reponse mesuree de chaque HP
equalize = True                         # gain fixe par boite, applique aux FRF mesurees, qui ramene chaque
                                        # boite au niveau moyen (l'array melange les groupes A et B)
reflection = 1.0                        # sol rigide
x_start_reel = 0.20                     # face avant de la rangee avant -> bord du maillage [m]
                                        # (None : valeur ecrite dans les fichiers)

# Geometrie de la maquette (x = 0 sur la face avant de la rangee avant, y = 0 sur l'axe)
c = 343.0
n_rows = 5                              # 5 rangees de 2 boites empilees
z_hp1 = 0.04                            # centre du HP de la boite du bas [m]
h_box = 0.082                           # hauteur d'une boite [m]
pitch = c/(4*800)                       # pas entre rangees [m] : lambda/4 a 800 Hz = 10,7 cm (nominal)
tau_row = pitch/c                       # retard du preset par rangee [s] (0,3125 ms au nominal)
front_first = True                      # sorties 1-2 = rangee avant ; False = rangee arriere
check_geometry = True                   # 0) ajustement de la position x de chaque boite (quelques secondes)


def array_geometry():
    """Sources (10, 3) dans l'ordre des sorties, rangee de chaque boite (0 = avant),
    retards tau [s] : la rangee arriere emet en premier, chaque rangee plus en
    avant est retardee de tau_row (end-fire classique)."""
    k = np.arange(2*n_rows)
    row = k//2 if front_first else n_rows - 1 - k//2
    src = np.c_[-row*pitch, np.zeros(k.size), z_hp1 + (k % 2)*h_box]
    tau = (n_rows - 1 - row)*tau_row
    return src, row, tau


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
        shift = 0.0 if x_start_reel is None else x_start_reel - float(D['x_start'])
        for x, y in D['xy']:
            pts.append([x + shift, y, z_mic])
H = np.concatenate(H_list, axis=0)      # (M, n_boxes, f)
pts = np.array(pts)
sel = (f >= band[0]) & (f <= band[1])
f, H = f[sel], H[:, :, sel]
if n_boxes != 2*n_rows:
    raise SystemExit(f'{n_boxes} boites dans les fichiers, {2*n_rows} attendues')
sources, row, tau = array_geometry()
preset = f'preset end-fire (pas {pitch*100:.1f} cm, {tau_row*1e3:.3f} ms par rangee)'
print(f'{config} : {len(files)} placements, {len(pts)} points, {n_boxes} boites, '
      f'{len(f)} frequences ({band[0]}-{band[1]} Hz)')


""" 0) Geometrie : position x de chaque boite ajustee sur les mesures """
if check_geometry:
    fk = np.arange(0, len(f), 10)
    xs = np.arange(-0.80, 0.20, 0.005)
    x_fit = np.zeros(n_boxes)
    for j in range(n_boxes):
        cost = np.zeros(xs.size)
        for n, x0 in enumerate(xs):
            src = np.array([[x0, 0.0, sources[j, 2]]])
            for k in fk:
                g = pm.transfer_matrix(pts, src, f[k], reflection)[:, 0]
                h = H[:, j, k]
                cost[n] += np.sum(np.abs(h - np.vdot(g, h)/np.vdot(g, g)*g)**2)
        x_fit[j] = xs[np.argmin(cost)]
    print('Geometrie ajustee sur les mesures (x du HP, 0 = face avant de la rangee avant) :')
    for r in range(n_rows):
        j = np.where(row == r)[0]
        print(f'  rangee {r + 1} (sorties {", ".join(str(i + 1) for i in j)}) : '
              f'x = {", ".join(f"{100*x_fit[i]:+.1f}" for i in j)} cm '
              f'(nominal {-100*r*pitch:+.1f} cm)')
    row_x = np.array([x_fit[row == r].mean() for r in range(n_rows)])
    slope = np.polyfit(np.arange(n_rows), row_x, 1)[0]
    print(f'  pas moyen ajuste {-100*slope:.1f} cm (nominal {100*pitch:.1f} cm)'
          + ('' if np.all(np.diff(row_x) < 0) else
             ' ; ATTENTION : rangees non ordonnees, verifier front_first et le cablage'))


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
print('  Niveau propre de chaque boite / moyenne [dB] : '
      + ' '.join(f'{v:+.1f}' for v in box_level - box_level.mean()))


""" 2) Array avec son preset : SPL moyennee sur la bande et couverture """
q = np.exp(-2j*np.pi*f[None, :]*tau[:, None])                   # retards du preset (n_boxes, f)
g_eq = np.ones(n_boxes)
if equalize:                            # gain fixe par boite : niveau propre ramene a la moyenne
    g_eq = 10**(-(box_level - box_level.mean())/20)
    print('  Egalisation des boites, gain applique [dB] : ' + ' '.join(f'{v:+.1f}' for v in 20*np.log10(g_eq)))
q_meas = q*g_eq[:, None]                # preset + egalisation, applique aux FRF mesurees
w = q_meas*alpha if use_alpha else q    # modele : boites identiques, ou recale sur les HP mesures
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
    ax.semilogx(f, nmse[j], lw=1, label=f'boite {j + 1} (rangee {row[j] + 1}, {"bas" if j % 2 == 0 else "haut"})')
ax.set(xlim=band, xlabel='f [Hz]', ylabel='NMSE [dB]',
       title='Ecart mesure / modele monopole par boite (0 dB : aucune ressemblance)')
ax.grid(which='both', alpha=0.4)
ax.legend(ncol=2, fontsize=7)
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
    rows_x = -np.arange(n_rows)*pitch
    ax.plot(rows_x, np.zeros(n_rows), 's', color='k', ms=5)
    ax.annotate('end-fire', (rows_x[-1], 0), textcoords='offset points', xytext=(0, 8), fontsize=8)
    ax.set(xlim=(rows_x[-1] - 0.1, xg[-1]), ylim=(yg[0], yg[-1]), aspect='equal', xlabel='x [m]', ylabel='y [m]')
    ax.set_title(title, fontsize=10)


fig, axs = plt.subplots(2, 3, figsize=(17, 10), layout='constrained')
extent = (xg[0], xg[-1], yg[0], yg[-1])
avg = f'moyenne {band[0]}-{band[1]} Hz'

im = axs[0, 0].imshow(L_grid, origin='lower', extent=extent, cmap=inferno, norm=spl_norm)
frame(axs[0, 0], f'Modele monopole : SPL ({avg})\n$\\sigma^2$ = {var_mod:.2f} dB$^2$ sur les {len(pts)} points')
tiles(axs[0, 1], L_meas, inferno, spl_norm)
frame(axs[0, 1], f'Mesures : SPL ({avg})\n$\\sigma^2$ = {var_meas:.2f} dB$^2$'
      + (' (boites egalisees)' if equalize else ''))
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
