import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Parámetros Generales de Simulación
# ==========================================
Fs = 1000  # Frecuencia de muestreo (Hz)
T = 1.0 / Fs  # Periodo de muestreo
t = np.arange(-2, 2, T)  # Vector de tiempo de -2 a 2 segundos
N = len(t)
freqs = np.fft.fftshift(np.fft.fftfreq(N, T))  # Vector de frecuencias centrado

def analizar_y_graficar(t, senal, titulo, figure_num):
    # Transformada Rápida de Fourier (FFT)
    X = np.fft.fftshift(np.fft.fft(senal)) * T 
    magnitud = np.abs(X)
    
    # Limpiar ruido de fase para magnitudes cercanas a cero
    fase = np.angle(X)
    fase[magnitud < 1e-3] = 0 

    plt.figure(figure_num, figsize=(10, 7))
    plt.suptitle(titulo, fontsize=12, fontweight='bold')

    # 1. Gráfica en el Dominio del Tiempo
    plt.subplot(3, 1, 1)
    plt.plot(t, senal, '#2980b9')
    plt.title('Dominio del Tiempo: x(t)')
    plt.xlabel('Tiempo (s)')
    plt.ylabel('Amplitud')
    plt.grid(True, linestyle='--', alpha=0.6)

    # 2. Gráfica de Magnitud
    plt.subplot(3, 1, 2)
    plt.plot(freqs, magnitud, '#c0392b')
    plt.title('Espectro de Magnitud: |X(f)|')
    plt.xlabel('Frecuencia (Hz)')
    plt.ylabel('Magnitud')
    plt.xlim(-10, 10) # Zoom a las frecuencias de interés
    plt.grid(True, linestyle='--', alpha=0.6)

    # 3. Gráfica de Fase
    plt.subplot(3, 1, 3)
    plt.plot(freqs, fase, '#27ae60')
    plt.title('Espectro de Fase: ∠X(f)')
    plt.xlabel('Frecuencia (Hz)')
    plt.ylabel('Fase (Radianes)')
    plt.xlim(-10, 10)
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()

# ==========================================
# 1. Señales Elementales
# ==========================================
# Pulso Rectangular
pulso_rect = np.where((t >= -0.5) & (t <= 0.5), 1.0, 0.0)
analizar_y_graficar(t, pulso_rect, '1. Análisis de Señal: Pulso Rectangular', 1)

# Función Escalón (Heaviside) aproximada
escalon = np.where(t >= 0, 1.0, 0.0) * np.exp(-0.1*t)
analizar_y_graficar(t, escalon, '2. Análisis de Señal: Función Escalón Unitario', 2)

# Función Senoidal (Ej: 2 Hz)
f0 = 2
senoidal = np.sin(2 * np.pi * f0 * t)
analizar_y_graficar(t, senoidal, '3. Análisis de Señal: Senoidal (2 Hz)', 3)

# ==========================================
# 2. Demostración de Propiedades
# ==========================================
# Linealidad: Suma de señales
senal_suma = 2 * pulso_rect + 0.5 * np.sin(2 * np.pi * 3 * t)
analizar_y_graficar(t, senal_suma, 'Propiedad 1: Linealidad [2*Rect(t) + 0.5*Sin(3Hz)]', 4)

# Desplazamiento en el tiempo: Retraso de 1 segundo
pulso_desplazado = np.where((t >= 0.5) & (t <= 1.5), 1.0, 0.0)
analizar_y_graficar(t, pulso_desplazado, 'Propiedad 2: Desplazamiento temporal [Rect(t - 1)]', 5)

# Escalamiento: Compresión en el tiempo
pulso_comprimido = np.where((t >= -0.25) & (t <= 0.25), 1.0, 0.0)
analizar_y_graficar(t, pulso_comprimido, 'Propiedad 3: Escalamiento [Rect(2t)]', 6)