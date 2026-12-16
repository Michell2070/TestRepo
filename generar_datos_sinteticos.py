"""Genera data/datos_sinteticos_reincidencia.csv para probar ML_models.ipynb.

Los datos son ficticios. La reincidencia depende solo de siete variables (VARIABLES_CON_EFECTO);
las demás son ruido. Así la sección 11 del notebook puede comprobar si el pipeline y SHAP
recuperan las variables que de verdad importan.

Uso:  python generar_datos_sinteticos.py
"""
import numpy as np
import pandas as pd

SEMILLA = 2026
N = 600
SALIDA = 'data/datos_sinteticos_reincidencia.csv'

# Debe coincidir con la lista de la sección 11 del notebook
VARIABLES_CON_EFECTO = ['edad', 'estrato_socioeconomico', 'numero_hijos', 'dependencia_economica',
                        'convive_con_agresor', 'denuncias_previas', 'consumo_sustancias_agresor']

rng = np.random.default_rng(SEMILLA)

# ---------------- Predictores ----------------
edad = np.clip(np.round(rng.normal(34, 11, N)), 18, 75)
sexo = rng.choice(['Mujer', 'Hombre'], N, p=[0.85, 0.15])
estrato = rng.choice([1, 2, 3, 4, 5, 6], N, p=[0.30, 0.32, 0.22, 0.10, 0.04, 0.02]).astype(float)
nivel_educativo = rng.choice(['Primaria', 'Secundaria', 'Tecnico', 'Universitario'], N, p=[0.2, 0.45, 0.2, 0.15])
area = rng.choice(['Urbana', 'Rural'], N, p=[0.75, 0.25])
hijos = rng.poisson(1.6, N).clip(0, 7).astype(float)
dependencia = rng.binomial(1, 0.40, N)
convive = rng.binomial(1, 0.45, N)
denuncias = rng.poisson(0.8, N).clip(0, 6).astype(float)
sustancias = rng.binomial(1, 0.35, N)
empleo_formal = rng.binomial(1, 0.40, N)
anios_relacion = np.round(rng.gamma(2.0, 3.0, N), 1)
ruido_continuo = np.round(rng.normal(0, 1, N), 3)
ruido_binario = rng.binomial(1, 0.5, N)

# ---------------- Mecanismo conocido de la reincidencia ----------------
lineal = (-2.6
          - 0.035 * (edad - 34)        # menor edad, más riesgo
          - 0.35 * (estrato - 2)        # estrato más bajo, más riesgo
          + 0.25 * (hijos - 1.6)
          + 0.80 * dependencia
          + 1.00 * convive
          + 0.55 * denuncias
          + 0.90 * sustancias)
reincidencia = rng.binomial(1, 1 / (1 + np.exp(-lineal)))

df = pd.DataFrame({
    'edad': edad, 'sexo': sexo, 'estrato_socioeconomico': estrato, 'nivel_educativo': nivel_educativo,
    'area_residencia': area, 'numero_hijos': hijos, 'dependencia_economica': dependencia,
    'convive_con_agresor': convive, 'denuncias_previas': denuncias,
    'consumo_sustancias_agresor': sustancias, 'empleo_formal': empleo_formal,
    'anios_relacion': anios_relacion, 'ruido_continuo': ruido_continuo, 'ruido_binario': ruido_binario,
    'reincidencia': reincidencia,
})

# ---------------- Faltantes (para probar la imputación) ----------------
for columna, fraccion in [('estrato_socioeconomico', 0.08), ('numero_hijos', 0.04),
                          ('anios_relacion', 0.12), ('denuncias_previas', 0.03)]:
    df.loc[rng.random(N) < fraccion, columna] = np.nan

df.to_csv(SALIDA, index=False)
print(f'{SALIDA}: {len(df)} filas | reincidencia {df["reincidencia"].mean():.1%}')
