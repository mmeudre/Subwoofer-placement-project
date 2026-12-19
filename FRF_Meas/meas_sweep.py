import os
os.environ['SD_ENABLE_ASIO'] = '1'      # doit preceder l'import de sounddevice
import numpy as np
import matplotlib.pyplot as plt
import sounddevice as sd

# plt.close('all')

here = os.path.dirname(os.path.abspath(__file__))

# print(sd.query_devices())

""" Point de mesure (placement du pied a 4 micros) """
point = 49                              # numero du placement du pied, de 1 a 49 (0 = essai a blanc, place comme 1)
filename = os.path.join(here, 'measurements', f'meas_point{point}.npz')

# Maillage au sol : n_cells x n_cells cases de cote `cell`, centre sur l'axe du
# stack. Le pied (fleche vers les HP) se pose au centre de chaque case, parcourue
# en serpentin a partir du cote HP :
#                  HP
#      y+                       y-
#    1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7        micros sur le pied :
#   14 <- 13 <- 12 <- 11 <- 10 <- 9 <- 8      [1]  [2]   cote HP
#   15 -> ...                    -> 21        [3]  [4]   cote public
#   ...                                     (micro 2 du cote y-, verifie par
#   43 -> ...                    -> 49       les temps de vol du test du 17/12)
#                 public
# Repere : x = 0 sur la face avant du stack (axe de tir, vers le public),
# y = 0 sur l'axe du stack, colonne 1 du cote y+.
cell = 0.43                             # cote d'une case [m]
n_cells = 7                             # cases par cote (7 x 7 = 49 placements, 196 points)
x_start = 0.20                          # face avant de l'array -> bord du maillage cote HP [m] (mesure le 17/12)
d_mic = 0.1875                          # ecart entre micros sur le pied [m]
z_mic = 0.16                            # hauteur des tetes de micros [m]
if not 0 <= point <= n_cells**2:
    raise SystemExit(f'point doit etre entre 0 et {n_cells**2}.')
p = max(point, 1)
row = (p - 1)//n_cells                  # rangee du pied (0 cote HP)
col = (p - 1) % n_cells
if row % 2 == 1:                        # serpentin : une rangee sur deux en sens inverse
    col = n_cells - 1 - col
centre = np.array([x_start + (row + 0.5)*cell, ((n_cells - 1)/2 - col)*cell])   # centre du pied (x, y) [m]
offsets = np.array([[-1, +1], [-1, -1], [+1, +1], [+1, -1]])*d_mic/2            # micros 1 a 4 / centre
xy = centre + offsets                                                            # micros 1 a 4 -> (x, y) [m]
grid_ij = np.array([[2*row + m//2, 2*col + m % 2] for m in range(4)])           # indices dans le reseau 14 x 14


""" Carte son (MADIface XT, ASIO) """
device = 8
fs = 48000                              # [Hz], identique au reglage de TotalMix
out_6ch = [1, 2, 3, 4, 5, 6]             # sorties vers les caisses 1 a 6
out_7ch = [1, 2, 3, 4, 5, 6, 7]          # sorties vers les caisses 1 a 7
out_8ch = [1, 2, 3, 4, 5, 6, 7, 8]       # sorties vers les caisses 1 a 8
out_10ch = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # sorties vers les caisses 1 a 10 (end-fire 5 rangees x 2)
out_12ch = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] # sorties vers les caisses 1 a 12
out_ch = out_10ch                       # sorties utilisees pour cette mesure
ref_out = 13                            # sortie de reference (voie 13 du M-16 DA), hors de out_ch
# M-16 AD sur le 2e port MADI : entree k du rack = canal ASIO 64 + k
mic_in = [65, 66, 67, 68]               # micros 1 a 4 (entrees 1 a 4 du M-16 AD)
ref_in = 69                             # entree de reference (entree 5 du M-16 AD), bouclee sur la voie 13 du DA
use_ref = True                         # True : deconvolution par la reference enregistree (boucle branchee)
                                        # False : par le sweep envoye, la latence de la chaine reste dans les FRF
level = -48                             # niveau de chaque voie [dBFS] : amplitude 0.004, regle avec les amplis a fond
mic_gain_dB = 0.0                       # gain numerique applique aux micros apres l'enregistrement [dB]
                                        # (meme facteur sur le signal et le bruit : ne change pas le rapport signal/bruit)
n_avg = 4                               # nombre de mesures moyennees (+6 dB de rapport signal/bruit pour 4)
n_mics = len(mic_in)


""" Sweep synchronise (Novak et al., JAES 2015) """
f1, f2 = 200, 1350                      # [Hz], bande maquette 1:10 : 300-1200 Hz
dt = 0.3                                # decalage entre deux caisses [s]
pre = 0.01                              # marge avant chaque reponse [s]
n_boxes = len(out_ch)

# L'harmonique k de la caisse j sort a j*dt - L ln(k) : on choisit L pour que
# toutes les harmoniques tombent avant la reponse de la caisse 1.
R = np.log(f2/f1)
L = np.ceil(f1*((n_boxes - 1)*dt + pre + 0.05)/np.log(2))/f1    # f1*L entier
T = L*R
t = np.arange(int(round(T*fs)))/fs #grille de temps calé sur la fs pour le sweep
x = np.sin(2*np.pi*f1*L*np.exp(t/L)) #signal sweep synchro
n_fade = int(0.01*fs)
x[:n_fade] *= np.hanning(2*n_fade)[:n_fade]
x[-n_fade:] *= np.hanning(2*n_fade)[n_fade:]


""" Signaux de sortie : caisse j decalee de j*dt, reference sans decalage """
n_dt = int(round(dt*fs))
n_sil = int(0.5*fs)                     # silence initial (bruit de fond)
N = n_sil + len(x) + (n_boxes - 1)*n_dt + int((dt + 0.3)*fs)
out = np.zeros((N, n_boxes + 1), np.float32)
amp = 10**(level/20)
for j in range(n_boxes):
    out[n_sil + j*n_dt: n_sil + j*n_dt + len(x), j] = amp*x
out[n_sil: n_sil + len(x), -1] = amp*x


""" Mesure : les micros et la reference sont enregistres simultanement """
if os.path.exists(filename):
    raise SystemExit(f'{filename} existe deja : changer le numero du point.')
print(f'Point {point} : pied au centre de la case rangee {row + 1}, colonne {col + 1} : (x, y) = ({centre[0]:.3f}, {centre[1]:+.3f}) m, fleche vers les HP')
for m in range(n_mics):
    print(f'  micro {m + 1} -> point de grille (i, j) = ({grid_ij[m, 0]}, {grid_ij[m, 1]}), '
          f'(x, y) = ({xy[m, 0]:.4f}, {xy[m, 1]:.4f}) m')
print(f'Sweep {f1}-{f2} Hz, {T:.2f} s, {n_avg} x {N/fs:.1f} s = {n_avg*N/fs:.1f} s au total, {n_mics} micros')
# Les n_avg mesures s'enchainent dans un seul playrec : meme latence pour toutes,
# on peut donc moyenner directement les signaux enregistres (moyenne synchrone).
# Chaque bloc finit par dt + 0,3 s de silence : la reponse d'un bloc est eteinte
# avant le debut du suivant.
rec = sd.playrec(np.tile(out, (n_avg, 1)), samplerate=fs, device=device, input_mapping=mic_in + [ref_in],
                 output_mapping=out_ch + [ref_out], dtype='float32', blocking=True)
rec = rec.astype(float).reshape(n_avg, N, n_mics + 1)  # (n_avg, N, micros + reference)
mic_all = rec[:, :, :n_mics].transpose(0, 2, 1)         # (n_avg, n_mics, N), tel que sorti du convertisseur
mic_raw = mic_all.mean(axis=0)                          # moyenne des n_avg mesures
mic = mic_raw*10**(mic_gain_dB/20)      # avec le gain des voies micros
ref_all = rec[:, :, -1]
ref = ref_all.mean(axis=0)

# Coherence des repetitions : ecart de chaque mesure a la moyenne, pendant les sweeps.
# Un bruit ponctuel (voix, porte, choc) pendant une repetition fait monter cet ecart.
sweep_part = slice(n_sil, n_sil + len(x) + (n_boxes - 1)*n_dt)
def deviation_dB(all_, mean):
    return 20*np.log10(np.sqrt(np.mean((all_[..., sweep_part] - mean[..., sweep_part])**2, axis=-1))
                       /np.sqrt(np.mean(mean[..., sweep_part]**2, axis=-1)) + 1e-12)
dev_mic = deviation_dB(mic_all, mic_raw)                # (n_avg, n_mics)
dev_ref = deviation_dB(ref_all, ref)                    # (n_avg,)


""" FRF de chaque couple (micro, caisse) : deconvolution par la reference, puis fenetrage """
n_fft = 1 << int(np.ceil(np.log2(2*N)))
x_ref = ref if use_ref else out[:, -1].astype(float)   # reference enregistree, ou sweep envoye
Y, X = np.fft.rfft(mic, n_fft, axis=1), np.fft.rfft(x_ref, n_fft)
f_fft = np.fft.rfftfreq(n_fft, 1/fs)
# Hors du sweep, X ~ 0 : on ne garde que [f1, f2], avec des transitions douces
# d'une demi-octave a chaque bord pour eviter les oscillations de h.
u = np.log2(np.maximum(f_fft, 1e-9)/f1)/0.5
v = np.log2(f2/np.maximum(f_fft, 1e-9))/0.5
band = (0.5 - 0.5*np.cos(np.pi*np.clip(u, 0, 1)))*(0.5 - 0.5*np.cos(np.pi*np.clip(v, 0, 1)))
h = np.fft.irfft(band*Y*np.conj(X)/(np.abs(X)**2 + 1e-12), n_fft, axis=1)   # (n_mics, n_fft)

# Reponse de la caisse j : de j*dt - pre a (j+1)*dt - pre, t = 0 en j*dt
n_pre = int(round(pre*fs))
win = np.ones(n_dt)
win[:n_pre] = np.hanning(2*n_pre)[:n_pre]
n_out = int(0.2*n_dt)
win[-n_out:] = np.hanning(2*n_out)[n_out:]
ir = np.array([[np.take(h[m], np.arange(j*n_dt - n_pre, (j + 1)*n_dt - n_pre), mode='wrap')*win
                for j in range(n_boxes)] for m in range(n_mics)])    # (n_mics, n_boxes, n_dt)
n_frf = fs                              # zero-padding a 1 s : pas de 1 Hz
ir_pad = np.zeros((n_mics, n_boxes, n_frf))
ir_pad[:, :, :n_dt] = ir
ir_pad = np.roll(ir_pad, -n_pre, axis=2)    # t = 0 en premier echantillon, la marge pre en fin (t < 0)
H = np.fft.rfft(ir_pad, axis=2)         # (n_mics, n_boxes, n_frf/2 + 1)
f = np.fft.rfftfreq(n_frf, 1/fs)


""" Sauvegarde """
os.makedirs(os.path.dirname(filename), exist_ok=True)
np.savez(filename, point=point, mic=mic, ref=ref, H=H, f=f, ir=ir, fs=fs,
         f1=f1, f2=f2, T=T, dt=dt, pre=pre, level=level,
         out_ch=out_ch, ref_out=ref_out, mic_in=mic_in, ref_in=ref_in, use_ref=use_ref,
         mic_gain_dB=mic_gain_dB, n_avg=n_avg, dev_mic=dev_mic, dev_ref=dev_ref, grid_ij=grid_ij, xy=xy, centre=centre, row=row, col=col, cell=cell,
         n_cells=n_cells, x_start=x_start, d_mic=d_mic, z_mic=z_mic)


""" Controle """
print(f'Enregistre : {filename}')
for m in range(n_mics):
    peak_mic = 20*np.log10(np.abs(mic_all[:, m]).max() + 1e-12)  # niveaux au convertisseur, avant le gain
    noise_1 = 20*np.log10(np.sqrt(np.mean(mic_all[0, m, :int(0.8*n_sil)]**2)) + 1e-12)
    noise_avg = 20*np.log10(np.sqrt(np.mean(mic_raw[m, :int(0.8*n_sil)]**2)) + 1e-12)
    print(f'Micro {m + 1} (entree {mic_in[m]}) : crete {peak_mic:.1f} dBFS, bruit de fond {noise_1:.1f} dBFS '
          f'(une mesure) -> {noise_avg:.1f} dBFS (moyenne de {n_avg}), ecart des repetitions a la moyenne : '
          + ' '.join(f'{v:.0f}' for v in dev_mic[:, m]) + ' dB')
    if peak_mic > -1:
        print(f'ATTENTION : ecretage probable sur le micro {m + 1}')
    if dev_mic[:, m].max() > -20:
        print(f'ATTENTION : repetition {np.argmax(dev_mic[:, m]) + 1} du micro {m + 1} perturbee '
              f'(bruit pendant la mesure ?) : refaire ce point')
print('Reference : ecart des repetitions a la moyenne : ' + ' '.join(f'{v:.0f}' for v in dev_ref) + ' dB')
if dev_ref.max() > -30:
    print('ATTENTION : reference instable entre les repetitions (cable de bouclage ?) : refaire ce point')
if np.abs(ref_all).max() > 0.9:
    print('ATTENTION : ecretage probable sur la reference, baisser le niveau')

fig, ax = plt.subplots(n_mics, 2, figsize=(13, 2.6*n_mics), squeeze=False)
t_h = np.arange(-n_pre, n_boxes*n_dt)/fs
H_max = 20*np.log10(np.abs(H).max())
h_max = 20*np.log10(np.abs(h).max())
for m in range(n_mics):
    ax[m, 0].plot(t_h, 20*np.log10(np.abs(np.take(h[m], np.arange(-n_pre, n_boxes*n_dt), mode='wrap')) + 1e-12), lw=0.5)
    for j in range(n_boxes):
        ax[m, 0].axvspan(j*dt - pre, (j + 1)*dt - pre, color=f'C{j}', alpha=0.1)
    ax[m, 0].set(ylabel=f'Micro {m + 1} ({grid_ij[m, 0]}, {grid_ij[m, 1]})\n|h| [dB]', ylim=(h_max - 90, h_max + 5))
    for j in range(n_boxes):
        ax[m, 1].semilogx(f, 20*np.log10(np.abs(H[m, j]) + 1e-12), label=f'caisse {j + 1}')
    ax[m, 1].set(xlim=(f1, f2), ylim=(H_max - 60, H_max + 5), ylabel='|H| [dB]')
    ax[m, 1].grid(which='both', alpha=0.4)
ax[0, 0].set_title(f'Point {point} : reponse deconvoluee, une fenetre par caisse')
ax[0, 1].set_title('FRF de chaque caisse')
ax[0, 1].legend(ncol=3, fontsize=8)
ax[-1, 0].set_xlabel('t [s]')
ax[-1, 1].set_xlabel('f [Hz]')
fig.tight_layout()
# plt.show()
