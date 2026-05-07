import librosa
import numpy as np
import pandas as pd

archivo_audio = "SA456-226.wav"
features_totales = []

print(f"Procesando: {archivo_audio}")

# =========================
# CARGAR AUDIO
# =========================
y, sr = librosa.load(archivo_audio, sr=16000)
dur_total = len(y) / sr
print(f"Audio: {dur_total:.1f}s")

# =========================
# SEGMENTACIÓN (3 segundos)
# =========================
dur_segmento = 3.0
n_segmentos = int(dur_total / dur_segmento) + 1
print(f"Segmentos de {dur_segmento}s: {n_segmentos}")

segmentos = []
for i in range(n_segmentos):
    ini = i * dur_segmento
    fin = min((i + 1) * dur_segmento, dur_total)
    
    if fin - ini > 0.1:  # evitar segmentos muy pequeños
        segmentos.append((ini, fin))

#print(f"Segmentos válidos (antes de limpiar): {len(segmentos)}")

# =========================
# PAUSAS Y TASA
# =========================
pausas = [segmentos[i][0] - segmentos[i-1][1] for i in range(1, len(segmentos))]
tasa_habla = len(segmentos) / dur_total

# =========================
# FILTRO DE SILENCIO
# =========================
umbral_rms = 0.01  

# =========================
# EXTRACCIÓN DE FEATURES
# =========================
for idx, (ini, fin) in enumerate(segmentos):

    seg = y[int(ini * sr):int(fin * sr)]

    # Energía para detectar silencio
    rms = librosa.feature.rms(y=seg)[0].mean()

    #  ELIMINAR SEGMENTOS SIN VOZ
    if rms < umbral_rms:
        continue

    # ===== FEATURES =====

    # MFCC (13)
    mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=13).mean(axis=1)

    # Spectral
    centroid = librosa.feature.spectral_centroid(y=seg, sr=sr).mean()
    rolloff = librosa.feature.spectral_rolloff(y=seg, sr=sr).mean()

    # Flux
    S = np.abs(librosa.stft(seg))
    flux = np.mean(np.diff(S, axis=1)**2) if S.shape[1] > 1 else 0

    # Pitch
    pitch = librosa.piptrack(y=seg, sr=sr)[0]
    pitch_val = pitch[pitch > 0].mean() if pitch[pitch > 0].size else 0

    # Pausa 
    pausa = pausas[idx - 1] if idx > 0 else 0

    duracion = fin - ini

    # Vector final
    vector = np.hstack([
        mfcc, centroid, rolloff, flux, pitch_val,
        rms, duracion, pausa, tasa_habla
    ])

    features_totales.append(vector)

print(f"Segmentos Validos: {len(features_totales)}")

# =========================
# DATAFRAME
# =========================
df = pd.DataFrame(features_totales)

df.columns = [f'mfcc_{i+1}' for i in range(13)] + [
    'centroid', 'rolloff', 'flux', 'pitch',
    'rms', 'duracion', 'pausa', 'tasa_habla'
]

# =========================
# GUARDAR
# =========================
df.to_csv("SA456-226.csv", index=False)

print("\nGUARDADO: SA456-210_PA.csv")
print(f"{len(df)} filas, {len(df.columns)} columnas")
print("\nVista previa:")
print(df.round(3).head())