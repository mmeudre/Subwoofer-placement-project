import os
os.environ['SD_ENABLE_ASIO'] = '1'      # doit preceder l'import de sounddevice
import numpy as np
import matplotlib.pyplot as plt
import sounddevice as sd

here = os.path.dirname(os.path.abspath(__file__))

print(sd.query_devices())

""" HP mesure """
hp = 12                                  # numero du HP
out_ch = 193                            # sortie Analog 1 de la MADIface (193 = Analog 1, 194 = Analog 2)
filename = os.path.join(here, 'measures', f'check_hp{hp}.npz')


""" Carte son et micro """
device = 8                              # 'ASIO MADIface USB' dans sd.query_devices()
fs = 48000                              # [Hz], identique au reglage de TotalMix
mic_in = 193                            # entree Analog 1 de la MADIface (193 ou 194)
amplitude = 0.1                         # amplitude du sweep en sortie [pleine echelle]
mic_sens = 50.6e-3                      # sensibilite du micro [V/Pa]
V_fs = 1.0                              # tension [V crete] correspondant a la pleine echelle
                                        # de l'entree micro, pour le gain regle dans TotalMix
                                        # (A MESURER : 1.0 n'est qu'une valeur provisoire)

""" Sweep synchronise """
f1 = 200                                # frequence de debut [Hz]
f2 = 1300                               # frequence de fin [Hz]
T = 5                                   # duree du sweep [s]
n_avg = 3                               # nombre de sweeps moyennes par mesure
fade = [int(0.05*fs), 4800]             # fondus d'entree et de sortie [echantillons]
# Novak utilise 48000 echantillons (1 s) en fondu d'entree : sur 200-1300 Hz, cela
# attenuerait tout le debut de la bande jusqu'a ~290 Hz. 50 ms suffisent.

L = T/np.log(f2/f1)                     # vitesse de balayage
t = np.arange(0, np.round(fs*T - 1)/fs, 1/fs)
x = np.sin(2*np.pi*f1*L*np.exp(t/L))
x[:fade[0]] *= (1 - np.cos(np.arange(fade[0])/fade[0]*np.pi))/2
x[-fade[1]:] *= (1 + np.cos(np.arange(fade[1])/fade[1]*np.pi))/2
sweep = amplitude*np.concatenate((x, np.zeros(int(0.5*fs))))   # un sweep + 0.5 s de silence

# Les n_avg sweeps sont joues a la suite dans un seul enregistrement : la latence
# de la carte est la meme pour tous, on peut donc les moyenner echantillon par echantillon.
out_signal = np.tile(sweep, n_avg)


""" Mesure """
if os.path.exists(filename):
    raise SystemExit(f'{filename} existe deja : changer le numero du HP.')
print(f'HP {hp} (sortie {out_ch}) : {n_avg} sweeps {f1}-{f2} Hz de {T} s, '
      f'{len(out_signal)/fs:.1f} s au total')
rec = sd.playrec(out_signal.astype(np.float32), samplerate=fs, device=device,
                 input_mapping=[mic_in], output_mapping=[out_ch], blocking=True)
u_all = rec[:, 0].astype(float).reshape(n_avg, len(sweep))*V_fs   # un sweep par ligne [V]
u = u_all.mean(axis=0)                  # moyenne des n_avg sweeps : tension du micro [V]


""" Sauvegarde """
os.makedirs(os.path.dirname(filename), exist_ok=True)
np.savez(filename, u=u, u_all=u_all, n_avg=n_avg, f1=f1, f2=f2, T=T, fade=fade, fs=fs,
         amplitude=amplitude, mic_sens=mic_sens, V_fs=V_fs, hp=hp, out_ch=out_ch, mic_in=mic_in)
print(f'Enregistre : {filename}')
if np.abs(rec).max() > 0.9:
    print('ATTENTION : ecretage probable, baisser amplitude ou le gain d\'entree')


""" FRF en pression """
p = u/mic_sens                          # pression [Pa]

# Filtre inverse analytique du sweep synchronise (Novak et al. 2015, eq. 43)
f_axis = np.fft.rfftfreq(len(p), 1/fs)
with np.errstate(divide='ignore', invalid='ignore'):
    Xinv = 2*np.sqrt(f_axis/L)*np.exp(-1j*2*np.pi*f_axis*L*(1 - np.log(f_axis/f1)) + 1j*np.pi/4)
Xinv[0] = 0j

h = np.fft.irfft(np.fft.rfft(p)/fs*Xinv, len(p))   # reponse impulsionnelle (calcul interne)

# Fenetre de 1 s (pas de 1 Hz) qui ecarte la distorsion (en -L ln k, avant 0).
# Elle commence 0.1 s avant t = 0 : sur une bande etroite comme 200-1300 Hz, la
# reponse oscille aussi avant son arrivee, et couper ces oscillations ferait
# onduler la FRF (+/-0.3 dB). Le decalage ne change pas le module.
N = fs
n_pre = int(0.1*fs)
H = np.fft.rfft(np.concatenate((h[-n_pre:], h[:N - n_pre])))  # FRF [Pa] a l'amplitude de sortie
f = np.fft.rfftfreq(N, 1/fs)


""" Trace en dB SPL """
def spl(P):
    """ amplitude [Pa] -> dB SPL (rms, ref. 20 uPa) """
    with np.errstate(divide='ignore'):
        return 20*np.log10(np.abs(P)/np.sqrt(2)/2e-5)


band = (f >= f1) & (f <= f2)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.semilogx(f[band], spl(H[band]), label=f'HP {hp}')
ax.axvspan(300, 1200, color='C2', alpha=0.1, label='Plage de travail 300-1200 Hz')
ax.set(xlim=(f1, f2), xlabel='Frequency [Hz]', ylabel='Sound Pressure Level [dB SPL]',
       title=f'HP {hp} : FRF (amplitude de sortie {20*np.log10(amplitude):.0f} dBFS)')
ax.grid(which='both', alpha=0.4)
ax.legend()
fig.tight_layout()
plt.show()
