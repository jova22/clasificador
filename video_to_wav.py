#Convertir videos a archivos de audio WAV usando ffmpeg
import os
import subprocess

CARPETA_VIDEOS = 'videos1'
CARPETA_AUDIOS = 'audios' 
os.makedirs(CARPETA_AUDIOS, exist_ok=True)
for nombre_archivo in os.listdir(CARPETA_VIDEOS):
    if nombre_archivo.endswith(('.mp4', '.mkv', '.webm', '.avi','.mov')):  # Agrega más extensiones si es necesario
        ruta_video = os.path.join(CARPETA_VIDEOS, nombre_archivo)
        video_id, _ = os.path.splitext(nombre_archivo)
        ruta_audio = os.path.join(CARPETA_AUDIOS, f"{video_id}.wav")
        
        comando = [
            'ffmpeg',
            '-i', ruta_video,
            '-vn',  # No video
            '-acodec', 'pcm_s16le',  # Codec para WAV
            '-ar', '44100',  # Frecuencia de muestreo
            '-ac', '2',  # Canales
            ruta_audio
        ]
        
        try:
            subprocess.run(comando, check=True, capture_output=True, text=True)
            print(f"Convertido a audio: {video_id}.wav")
        except subprocess.CalledProcessError as e:
            print(f"ERROR al convertir {video_id}: {e.stderr.strip()}")
