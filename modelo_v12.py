import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)
import joblib


# =========================
# 1. CONFIGURACIÓN
# =========================
ARCHIVO1 = "SA456-252_PA_con_label.csv"  # ALTO
ARCHIVO2 = "SA456-156_PA_con_label.csv"  # BAJO
print("=== INICIANDO ANÁLISIS ===")


# =========================
# 2. FUNCIONES ULTRA-ROBUSTAS
# =========================


def cargar_datos_carpeta(ruta_carpeta, label):
    """Carga todos los CSV de una carpeta"""
    dataframes = []
    if not os.path.exists(ruta_carpeta):
        return None
    
    print(f"Cargando {ruta_carpeta}...")
    for archivo in os.listdir(ruta_carpeta):
        if archivo.endswith(".csv"):
            ruta_completa = os.path.join(ruta_carpeta, archivo)
            try:
                df = pd.read_csv(ruta_completa)
                df["target"] = label
                df["archivo"] = archivo
                dataframes.append(df)
            except:
                continue
    
    return pd.concat(dataframes, ignore_index=True) if dataframes else None


def obtener_features(df):
    """Detecta TODAS las columnas numéricas disponibles"""
    cols_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
    cols_a_excluir = ['target', 'label', 'archivo', 'pred', 'real']
    return [col for col in cols_numericas if col not in cols_a_excluir]


def csv_a_features_robusto(df_csv, columnas_entrenamiento):
    """ FUNCIÓN CLAVE - NUNCA FALLA"""
    # Crear dataframe vacío con columnas del entrenamiento
    df_resultado = pd.DataFrame(0, index=[0], columns=columnas_entrenamiento)
    
    # Obtener columnas numéricas del nuevo CSV
    cols_nuevas = df_csv.select_dtypes(include=[np.number]).columns.tolist()
    cols_validas = [col for col in cols_nuevas if col in columnas_entrenamiento]
    
    # Llenar SOLO las columnas que existen
    for col in cols_validas:
        df_resultado[col] = df_csv[col].iloc[0]
    
    return df_resultado


def procesar_archivo(ruta_archivo, model, columnas_features):
    """Procesa UN archivo CSV individual"""
    if not os.path.exists(ruta_archivo):
        print(f" {ruta_archivo} NO encontrado")
        return None, None
    
    print(f"Analizando: {os.path.basename(ruta_archivo)}")
    df = pd.read_csv(ruta_archivo)
    
    features = csv_a_features_robusto(df, columnas_features)
    
    # CORREGIDO: Usar predict_proba para obtener proporción correcta de votos
    proba = model.predict_proba(features)[0]  # [prob_bajo, prob_alto]
    votos_bajo = int(proba[0] * model.n_estimators)  # Árboles que votaron BAJO
    votos_alto = int(proba[1] * model.n_estimators)  # Árboles que votaron ALTO
    
    pred = model.predict(features)[0]
    prob = proba[1]  # Confianza en ALTO (clase 1)
    
    return pred, prob, votos_bajo, votos_alto


# =========================
# 3. CARGA Y ENTRENAMIENTO
# =========================


print("Cargando datos de entrenamiento...")


# Cargar carpetas
df_bajo = cargar_datos_carpeta("data/baja", 1)
df_alto = cargar_datos_carpeta("data/alta", 0)


# Combinar
dataframes = [df for df in [df_bajo, df_alto] if df is not None]
df_todos = pd.concat(dataframes, ignore_index=True)


print(f"Dataset: {len(df_todos)} muestras")
print(f"Distribución: {df_todos['target'].value_counts().to_dict()}")


# Obtener features
columnas_features = obtener_features(df_todos)
print(f" Features: {len(columnas_features)} columnas")


# Entrenar
X = df_todos[columnas_features].fillna(0)
y = df_todos["target"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)


# Evaluación
y_pred = model.predict(X_test)
print("\n=== MÉTRICAS ===")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
print(f"F1-score:  {f1_score(y_test, y_pred):.3f}")


# =========================
# 4. PREDICCIÓN DE ARCHIVOS
# =========================


print("\n=== PREDICCIÓN ARCHIVO 1 ===")
pred1, prob1, votos_bajo1, votos_alto1 = procesar_archivo(ARCHIVO1, model, columnas_features)
if pred1 is not None:
    print(f" RESULTADO: {'🔴 ALTO' if pred1==1 else '🟢 BAJO'}")
    print(f" Árboles BAJO: {votos_bajo1}/100 | Árboles ALTO: {votos_alto1}/100")
    print(f" Confinaza: {max(votos_bajo1, votos_alto1)/100:.2f}")



print("\n=== PREDICCIÓN ARCHIVO 2 ===")
pred2, prob2, votos_bajo2, votos_alto2 = procesar_archivo(ARCHIVO2, model, columnas_features)
if pred2 is not None:
    print(f"RESULTADO: {'🔴 ALTO' if pred2==1 else '🟢 BAJO'}")
    print(f" Árboles BAJO: {votos_bajo2}/100 | Árboles ALTO: {votos_alto2}/100")
    #print(f" Confianza: {prob2:.3f}")
    print(f" Confinaza: {max(votos_bajo2, votos_alto2)/100:.2f}")


# =========================
# 5. FUNCIÓN REUTILIZABLE
# =========================


def analizar_csv(ruta_csv):
    """¡USA ESTA FUNCIÓN para cualquier CSV!"""
    pred, prob, votos_bajo, votos_alto = procesar_archivo(ruta_csv, model, columnas_features)
    if pred is not None:
        resultado = "🔴 ALTO" if pred == 1 else "🟢 BAJO"
        print(f"\n {os.path.basename(ruta_csv)}")
        print(f"   {resultado}")
        print(f"   Árboles BAJO: {votos_bajo}/100 | Árboles ALTO: {votos_alto}/100")
        print(f"   Confianza: {prob:.3f}")
    return pred, prob




# Guardar modelo
joblib.dump(model, 'modelo_final.pkl')
joblib.dump(columnas_features, 'features_final.pkl')
print(" Modelo guardado: modelo_final.pkl")