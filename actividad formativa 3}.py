import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq

# Parámetros generales
fs = 2000
t = np.linspace(0, 1, fs, endpoint=False)

# Señal original (combinación de tres frecuencias)
x = np.sin(2 * np.pi * 50 * t) + 0.7 * np.sin(2 * np.pi * 150 * t) + 0.5 * np.sin(2 * np.pi * 350 * t)
ruido = 0.5 * np.random.randn(len(t))
x_ruido = x + ruido

# Filtro pasa bajos Butterworth
b_lp, a_lp = signal.butter(4, 100, 'low', fs=fs)
y_lp = signal.filtfilt(b_lp, a_lp, x_ruido)

# Filtro pasa altos Butterworth
b_hp, a_hp = signal.butter(4, 200, 'high', fs=fs)
y_hp = signal.filtfilt(b_hp, a_hp, x_ruido)

# Filtro pasa banda Butterworth
b_bp, a_bp = signal.butter(4, [100, 300], 'bandpass', fs=fs)
y_bp = signal.filtfilt(b_bp, a_bp, x_ruido)

# Filtro FIR pasa banda con ventana de Hamming
numtaps = 101
b_fir = signal.firwin(numtaps, [90, 310], pass_zero=False, fs=fs, window='hamming')
y_fir = signal.filtfilt(b_fir, 1, x_ruido)

# Transformada de Fourier
def espectro(sig):
    N = len(sig)
    freqs = fftfreq(N, 1/fs)
    Y = np.abs(fft(sig)) / N
    return freqs[:N//2], Y[:N//2]

freqs, Y_ruido = espectro(x_ruido)
_, Y_lp = espectro(y_lp)
_, Y_hp = espectro(y_hp)
_, Y_bp = espectro(y_bp)
_, Y_fir = espectro(y_fir)

# Gráficas en el dominio del tiempo
plt.figure(figsize=(12, 8))
plt.subplot(4,1,1)
plt.plot(t, x_ruido, color='gray')
plt.title('Señal original con ruido')
plt.subplot(4,1,2)
plt.plot(t, y_lp, color='blue')
plt.title('Señal filtrada - Pasa bajos Butterworth')
plt.subplot(4,1,3)
plt.plot(t, y_hp, color='green')
plt.title('Señal filtrada - Pasa altos Butterworth')
plt.subplot(4,1,4)
plt.plot(t, y_bp, color='red')
plt.title('Señal filtrada - Pasa banda Butterworth')
plt.tight_layout()
plt.show()

# Gráfica FIR pasa banda
plt.figure(figsize=(10,4))
plt.plot(t, y_fir, color='purple')
plt.title('Señal filtrada - Pasa banda FIR (Ventana de Hamming)')
plt.tight_layout()
plt.show()

# Espectros de frecuencia
plt.figure(figsize=(12, 8))
plt.subplot(4,1,1)
plt.plot(freqs, Y_ruido, color='gray')
plt.title('Espectro de la señal original con ruido')
plt.subplot(4,1,2)
plt.plot(freqs, Y_lp, color='blue')
plt.title('Espectro - Filtro pasa bajos')
plt.subplot(4,1,3)
plt.plot(freqs, Y_hp, color='green')
plt.title('Espectro - Filtro pasa altos')
plt.subplot(4,1,4)
plt.plot(freqs, Y_bp, color='red')
plt.title('Espectro - Filtro pasa banda')
plt.tight_layout()
plt.show()

# Respuesta en frecuencia de los filtros
w_lp, h_lp = signal.freqz(b_lp, a_lp, fs=fs)
w_hp, h_hp = signal.freqz(b_hp, a_hp, fs=fs)
w_bp, h_bp = signal.freqz(b_bp, a_bp, fs=fs)
w_fir, h_fir = signal.freqz(b_fir, 1, fs=fs)

plt.figure(figsize=(12, 8))
plt.subplot(4,1,1)
plt.plot(w_lp, 20 * np.log10(abs(h_lp)))
plt.title('Respuesta en frecuencia - Pasa bajos')
plt.subplot(4,1,2)
plt.plot(w_hp, 20 * np.log10(abs(h_hp)))
plt.title('Respuesta en frecuencia - Pasa altos')
plt.subplot(4,1,3)
plt.plot(w_bp, 20 * np.log10(abs(h_bp)))
plt.title('Respuesta en frecuencia - Pasa banda IIR')
plt.subplot(4,1,4)
plt.plot(w_fir, 20 * np.log10(abs(h_fir)))
plt.title('Respuesta en frecuencia - Pasa banda FIR')
plt.tight_layout()
plt.show()
