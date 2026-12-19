"""Reglage des niveaux et controle de la reference.

mode = 'niveau'    : joue en boucle le sweep sur la sortie out_ch, pendant qu'on
                     regarde les vu-metres (TotalMix, DA, AD). Entree pour arreter.
mode = 'reference' : joue une fois le sweep sur la sortie de reference ref_out,
                     enregistre l'entree de reference ref_in et les micros, et
                     verifie que la boucle DA -> cable -> AD rend le sweep intact
                     (correlation, gain, polarite, latence) sans fuite vers les micros.
"""
import os
os.environ['SD_ENABLE_ASIO'] = '1'      # doit preceder l'import de sounddevice
import numpy as np
import sounddevice as sd


sd.default.device = (8, 8)              # (entree, sortie) : 'ASIO MADIface USB'
print('Carte par defaut :', sd.query_devices(sd.default.device[0])['name'])


""" Carte son """
mode = 'reference'                      # 'niveau' ou 'reference'
device = 8                              # 'ASIO MADIface USB' dans sd.query_devices()
fs = 48000                              # [Hz], identique au reglage de TotalMix
out_ch = 8                              # mode 'niveau' : sortie jouee (1 a 6 : HP, voies du M-16 DA)
amplitude = 0.004                       # amplitude du sweep [pleine echelle] (-48 dBFS, comme meas_sweep.py)
ref_out = 13                            # mode 'reference' : sortie de reference (voie 13 du M-16 DA)
ref_in = 69                             # entree de reference (entree 5 du M-16 AD), comme meas_sweep.py
mic_in = [65, 66, 67, 68]               # micros 1 a 4, pour verifier que la reference ne fuit pas
sd.default.samplerate = fs

""" Sweep synchronise (memes parametres que check_hp_sweep.py) """
f1 = 200                                # frequence de debut [Hz]
f2 = 1300                               # frequence de fin [Hz]
T = 5                                   # duree du sweep [s]
fade = [int(0.05*fs), 4800]             # fondus d'entree et de sortie [echantillons]

L = T/np.log(f2/f1)
t = np.arange(0, np.round(fs*T - 1)/fs, 1/fs)
x = np.sin(2*np.pi*f1*L*np.exp(t/L))
x[:fade[0]] *= (1 - np.cos(np.arange(fade[0])/fade[0]*np.pi))/2
x[-fade[1]:] *= (1 + np.cos(np.arange(fade[1])/fade[1]*np.pi))/2
out_signal = amplitude*np.concatenate((x, np.zeros(int(0.5*fs))))


if mode == 'niveau':
    """ Lecture en boucle """
    print(f'Sweep {f1}-{f2} Hz en boucle sur la sortie {out_ch}, '
          f'{20*np.log10(amplitude):.0f} dBFS. Faders TotalMix bas au depart !')
    sd.play(out_signal.astype(np.float32), samplerate=fs, device=device, mapping=[out_ch], loop=True)
    try:
        input('Reglage en cours. Entree pour arreter.\n')
    finally:
        sd.stop()                       # coupe le son meme en cas de Ctrl+C
    print('Arrete.')

elif mode == 'reference':
    """ Controle de la boucle de reference : sortie ref_out -> cable -> entree ref_in """
    sent = np.concatenate((np.zeros(int(0.5*fs)), out_signal))      # 0,5 s de silence avant le sweep
    ins = [ref_in] + mic_in
    print(f'Sweep {f1}-{f2} Hz, {20*np.log10(amplitude):.0f} dBFS, sur la sortie {ref_out} ; '
          f'enregistrement des entrees {ins}')
    rec = sd.playrec(sent[:, None].astype(np.float32), samplerate=fs, device=device,
                     input_mapping=ins, output_mapping=[ref_out], dtype='float32', blocking=True)

    def compare(r):
        """Correlation normalisee, retard [s], gain [dB] et signe du signal r par rapport a sent."""
        n = 1 << int(np.ceil(np.log2(2*len(r))))
        xc = np.fft.irfft(np.fft.rfft(r, n)*np.conj(np.fft.rfft(sent, n)), n)
        k = int(np.argmax(np.abs(xc)))
        lag = k if k < n//2 else k - n
        rho = np.abs(xc[k])/(np.linalg.norm(sent)*np.linalg.norm(r) + 1e-30)
        g = np.dot(np.roll(r, -lag), sent)/np.dot(sent, sent)
        return rho, lag/fs, 20*np.log10(abs(g) + 1e-30), np.sign(g)

    results = {}
    for k, ch in enumerate(ins):
        r = rec[:, k].astype(float)
        rho, lag, gain, sign = compare(r)
        peak = 20*np.log10(np.abs(r).max() + 1e-15)
        results[ch] = (rho, lag, gain, sign)
        name = 'reference' if ch == ref_in else f'micro {mic_in.index(ch) + 1}'
        print(f'entree {ch} ({name:9s}) : crete {peak:6.1f} dBFS, correlation {rho:.3f}, '
              f'retard {lag*1e3:7.2f} ms, gain {gain:6.1f} dB, polarite {"+" if sign > 0 else "-"}')

    # Verdict : sweep intact sur la reference, rien sur les micros
    rho, lag, gain, sign = results[ref_in]
    ok = {'sweep intact sur la reference (correlation > 0,99)': rho > 0.99,
          'niveau conserve (|gain| < 1 dB)': abs(gain) < 1.0,
          'polarite conservee': sign > 0,
          'latence plausible (0 a 200 ms)': 0 < lag < 0.2,
          'aucune fuite vers les micros (correlation < 0,1)': all(results[m][0] < 0.1 for m in mic_in)}
    print()
    for label, good in ok.items():
        print(f'  [{"OK" if good else "ECHEC"}] {label}')
    print('\nReference OK : meas_sweep.py peut tourner avec use_ref = True.' if all(ok.values()) else
          '\nReference NON conforme : verifier le cable sortie 13 du DA -> entree 5 de l\'AD, '
          'le routage TotalMix de MADI 13, et ne pas utiliser use_ref = True.')

else:
    raise SystemExit("mode doit valoir 'niveau' ou 'reference'.")
