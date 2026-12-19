"""Trace les FRF (dB SPL) des HP mesures avec check_hp_sweep.py :
une fenetre pour le groupe A, une fenetre pour le groupe B.

Lit tous les fichiers check_hpX.npz de 'LoudSpk Measurements/Group A' et
'LoudSpk Measurements/Group B', et calcule la FRF comme check_hp_sweep.py
(swept-sine synchronise, Novak et al., JAES 63(10), 2015).
"""
import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt

plt.close('all')

here = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(here, 'LoudSpk Measurements')
groups = ['Group A', 'Group B']
band_work = (300, 1200)                 # plage de travail [Hz]


def spl(P):
    """ amplitude [Pa] -> dB SPL (rms, ref. 20 uPa) """
    with np.errstate(divide='ignore'):
        return 20*np.log10(np.abs(P)/np.sqrt(2)/2e-5)


def frf(filename):
    """FRF [Pa] d'une mesure, meme calcul que check_hp_sweep.py."""
    with np.load(filename) as d:
        u, fs = d['u'], int(d['fs'])
        f1, f2, T = float(d['f1']), float(d['f2']), float(d['T'])
        mic_sens = float(d['mic_sens'])
        hp = int(d['hp'])
    p = u/mic_sens                      # pression [Pa]

    # Filtre inverse analytique du sweep synchronise (Novak et al. 2015, eq. 43)
    L = T/np.log(f2/f1)
    f_axis = np.fft.rfftfreq(len(p), 1/fs)
    with np.errstate(divide='ignore', invalid='ignore'):
        Xinv = 2*np.sqrt(f_axis/L)*np.exp(-1j*2*np.pi*f_axis*L*(1 - np.log(f_axis/f1)) + 1j*np.pi/4)
    Xinv[0] = 0j
    h = np.fft.irfft(np.fft.rfft(p)/fs*Xinv, len(p))

    # Fenetre de 1 s commencant 0.1 s avant t = 0 (voir check_hp_sweep.py)
    N = fs
    n_pre = int(0.1*fs)
    H = np.fft.rfft(np.concatenate((h[-n_pre:], h[:N - n_pre])))
    f = np.fft.rfftfreq(N, 1/fs)
    return hp, f, H, f1, f2


for group in groups:
    files = glob.glob(os.path.join(data_dir, group, 'check_hp*.npz'))
    files.sort(key=lambda fp: int(re.findall(r'\d+', os.path.basename(fp))[0]))
    if not files:
        print(f'{group} : aucune mesure trouvee')
        continue

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.canvas.manager.set_window_title(group)
    for fp in files:
        hp_file, f, H, f1, f2 = frf(fp)
        hp = int(re.findall(r'\d+', os.path.basename(fp))[0])   # numero lu dans le nom du fichier
        if hp != hp_file:
            print(f'ATTENTION : {group}/{os.path.basename(fp)} contient hp = {hp_file}')
        band = (f >= f1) & (f <= f2)
        ax.semilogx(f[band], spl(H[band]), label=f'HP {hp}')
    ax.axvspan(*band_work, color='0.5', alpha=0.1, label='Plage de travail 300-1200 Hz')
    ax.set(xlim=(f1, f2), xlabel='Frequency [Hz]', ylabel='Sound Pressure Level [dB SPL]',
           title=f'{group} : FRF des HP ({len(files)} mesures)')
    ax.grid(which='both', alpha=0.4)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    print(f'{group} : ' + ', '.join(os.path.basename(fp) for fp in files))

plt.show()
