# Informe: pipeline de modelos para predecir la reincidencia en violencia de pareja

**Archivo principal:** `ML_models.ipynb`
**Fecha:** diciembre de 2026
**Estado:** pipeline funcional, verificado con datos sintéticos. Falta conectarlo a la base real cuando la limpieza esté definida.

---

## 1. Propósito

El proyecto busca predecir la **reincidencia** en personas víctimas de violencia de pareja a partir de sus datos sociodemográficos. La variable objetivo es binaria: 1 = hubo reincidencia, 0 = no la hubo.

La limpieza y el preprocesamiento de la base real todavía no están definidos. Por eso este pipeline se construyó por adelantado y por separado: recibe una tabla ya limpia y se encarga de todo lo que viene después.

- Entrenar y comparar varios modelos de machine learning.
- Medir su desempeño de forma honesta, sin fuga de información.
- Explicar qué variables explican el riesgo, a nivel global y para cada persona.
- Dejar guardado un modelo final, listo para predecir casos nuevos.

## 2. Construcción

### 2.1 Origen

El notebook se reutilizó de un proyecto anterior de predicción de un desenlace binario. Se conservó la metodología, que no depende del dominio, y se cambió todo lo que era propio del proyecto anterior.

| Se conservó | Se cambió |
|---|---|
| Validación cruzada anidada con Optuna | Nombres de variables, textos y comentarios, ahora del dominio de reincidencia (sin términos médicos) |
| Los seis modelos y sus espacios de búsqueda | Variable objetivo: `reincidencia` |
| Métricas de discriminación y calibración, prueba de DeLong | Datos de prueba: nuevo generador `generar_datos_sinteticos.py` con variables sociodemográficas |
| SHAP fuera del fold y consenso de rangos | Verificación de la sección 11, con las variables del nuevo mecanismo |
| Modelo final guardado y `predecir_y_explicar` | Carpeta de salida: `results/reincidencia/` |
| | Sección 12: se añadieron advertencias de equidad y de uso previsto |
| | `requirements_ML_models.txt`: instrucciones de instalación con `venv` o `conda` |

### 2.2 Datos sintéticos de prueba

`generar_datos_sinteticos.py` crea `data/datos_sinteticos_reincidencia.csv`: 600 personas, con un 28,7 % de reincidencia. Los datos son ficticios. La reincidencia se generó con una regresión logística que solo depende de siete variables:

| Variable con efecto real | Dirección |
|---|---|
| `edad` | a menor edad, más riesgo |
| `estrato_socioeconomico` | a menor estrato, más riesgo |
| `numero_hijos` | a más hijos, más riesgo |
| `dependencia_economica` (0/1) | aumenta el riesgo |
| `convive_con_agresor` (0/1) | aumenta el riesgo |
| `denuncias_previas` (conteo) | aumenta el riesgo |
| `consumo_sustancias_agresor` (0/1) | aumenta el riesgo |

Las demás columnas son **ruido**, sin ningún efecto: `sexo`, `nivel_educativo`, `area_residencia`, `empleo_formal`, `anios_relacion`, `ruido_continuo` y `ruido_binario`. También se introdujeron faltantes en cuatro variables (entre 3 % y 13 %) para probar la imputación.

Como el mecanismo se conoce, se puede comprobar si el pipeline encuentra las variables correctas. Las variables y los coeficientes son supuestos para la prueba: **no son hallazgos** sobre la reincidencia.

> `data/datos_sinteticos.csv` es el archivo del proyecto anterior y ya no lo usa el notebook. Se puede borrar.

## 3. Funcionalidad

### 3.1 Flujo

```
CSV/Excel limpio
   │
   ├─ 1–2  Configuración y carga → X (predictores), Y (reincidencia); one-hot de columnas de texto
   │
   ├─ 3    Pipeline por modelo: Min-Max → imputación KNN (k=5) → [SMOTE opcional] → modelo
   │
   ├─ 4–5  Validación cruzada anidada
   │         externa: 5 folds × 3 repeticiones (mide el desempeño)
   │         interna: 5 folds + Optuna, 30 trials (elige los hiperparámetros)
   │
   ├─ 6    Métricas fuera del fold: AUC (IC 95 %), PR-AUC, Brier, calibración, O:E; DeLong
   │
   ├─ 7    SHAP fuera del fold para los 6 modelos + consenso de rangos
   │
   ├─ 8–9  Modelo final (todos los datos) → results/reincidencia/modelo_final.joblib; SHAP global
   │
   ├─ 10   predecir_y_explicar(casos_nuevos) → probabilidad + variables que suben/bajan el riesgo
   │
   └─ 11   Verificación con datos sintéticos
```

### 3.2 Modelos comparados

Regresión logística L1, árbol de decisión, random forest, XGBoost, SVM y red neuronal (`MLPClassifier`). Por defecto se elige el de mayor AUC fuera del fold. Se puede fijar otro con `MODELO_FINAL`.

### 3.3 Decisiones metodológicas clave

- **Sin fuga de información.** Escalado, imputación y SMOTE se ajustan solo con la parte de entrenamiento de cada fold.
- **Desempeño honesto.** Las métricas que se reportan son las de la sección 6, calculadas con predicciones de modelos que no vieron a esa persona. El AUC del modelo final es optimista y no se debe reportar.
- **Calibración además de discriminación.** Si el modelo se va a usar para priorizar casos, importa que la probabilidad sea creíble, no solo que ordene bien.
- **Sin `class_weight` y sin SMOTE por defecto**, para no descalibrar las probabilidades. `COMPARAR_SMOTE = True` permite evaluar SMOTE aparte.
- **Interpretabilidad robusta.** Se calcula SHAP fuera del fold en los seis modelos. Una variable que aparece arriba en todos ellos es una señal más confiable que la importancia que le da un solo modelo.

### 3.4 Salidas (`results/reincidencia/`)

| Archivo | Contenido |
|---|---|
| `tablas/metricas_oof.csv` | Métricas fuera del fold por modelo |
| `tablas/shap_media_abs_oof.csv` | Importancia SHAP por modelo |
| `tablas/consenso_rangos.csv` | Puesto de cada variable en cada modelo y rango medio |
| `tablas/coeficientes_modelo_final.csv` | β y OR por unidad (solo si el modelo final es la logística L1) |
| `figuras/*.png` | AUC por fold, calibración, SHAP, consenso, dependencia, waterfall de un caso |
| `modelo_final.joblib` | Pipeline entrenado + lista de variables + metadatos y métricas |

## 4. Verificación

Se ejecutaron tres corridas:

1. **Notebook original con los datos originales** (modo rápido). Corrió sin errores y recuperó 7 de 7 variables con efecto real. Así se confirma que el pipeline heredado funcionaba antes de modificarlo.
2. **Notebook adaptado, modo rápido** (`ML_FAST=1`). Corrió sin errores en 1,1 min y recuperó **7 de 7** variables con efecto real en los primeros 7 puestos del consenso. El modelo elegido fue la logística L1 (AUC fuera del fold 0,78), lo cual es coherente: los datos se generaron con un modelo logístico.
3. **Notebook adaptado, modo completo.** Ver la tabla siguiente. Las salidas quedaron guardadas en `ML_models.ipynb`.

Resultados del modo completo: 5 folds externos × 3 repeticiones, 5 folds internos y 30 trials. Tardó 12,6 min con 7 núcleos.

| Modelo | AUC (IC 95 %) | PR-AUC | Brier | Pendiente cal. | O:E |
|---|---|---|---|---|---|
| **Logística L1** (elegido) | **0,781** (0,741–0,818) | 0,591 | 0,163 | 1,05 | 1,00 |
| Red neuronal | 0,775 (0,734–0,814) | 0,578 | 0,165 | 1,03 | 1,00 |
| SVM | 0,766 (0,726–0,804) | 0,564 | 0,168 | 1,09 | 1,00 |
| Random forest | 0,765 (0,724–0,805) | 0,579 | 0,180 | 2,83 | 1,01 |
| XGBoost | 0,760 (0,719–0,801) | 0,559 | 0,169 | 1,00 | 1,01 |
| Árbol de decisión | 0,713 (0,668–0,759) | 0,459 | 0,182 | 0,78 | 1,00 |

- **Las 7 variables con efecto real ocupan los 7 primeros puestos** del consenso SHAP en los seis modelos. La primera variable de ruido, `ruido_binario`, queda en el puesto 8.
- La logística L1 retuvo 12 de 16 variables. Los coeficientes tienen el signo correcto en todas las variables con efecto real.
- El random forest ordena bien los casos, pero sus probabilidades salen comprimidas hacia el centro (pendiente 2,83). Si se eligiera ese modelo, habría que recalibrarlo.
- Con datos reales se espera un AUC distinto: este solo refleja el ruido que se puso en la simulación.

Entorno usado: Python 3.12 en `.venv`, con las versiones de `requirements_ML_models.txt`. En Windows, joblib imprime al final unos `KeyError` de su `resource_tracker`. Son mensajes de limpieza de archivos temporales y no afectan los resultados.

### Cómo ejecutarlo

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements_ML_models.txt
.venv/Scripts/python generar_datos_sinteticos.py
```

Después se abre `ML_models.ipynb` con el kernel de `.venv` y se ejecuta completo. Para una prueba rápida, se define antes `ML_FAST=1`.

## 5. Uso futuro en el proyecto de reincidencia

1. **Conectar la base real.** Cuando la limpieza esté definida, se exporta la tabla limpia y en la sección 1 se cambian `ARCHIVO`, `OBJETIVO`, `CLASE_POSITIVA` (por ejemplo `'Sí'`) y `COLUMNAS_EXCLUIR` (identificadores, fechas, radicados). El resto del notebook no necesita cambios.
2. **Definir bien la variable objetivo.** Hay que fijar qué cuenta como reincidencia (nueva denuncia, nuevo episodio registrado, etc.) y en qué ventana de tiempo. Además, los predictores deben medirse **antes** de ese desenlace, para evitar fuga temporal.
3. **Revisar la relación entre eventos y variables.** La sección 2 informa cuántos casos de reincidencia hay por predictor. Si son pocos (menos de unos 10), conviene reducir o agrupar variables durante el preprocesamiento.
4. **Elegir el modelo final con criterio.** Si DeLong no muestra diferencias, se prefiere el modelo mejor calibrado o el más simple (la logística L1 es la más fácil de explicar), y se fija con `MODELO_FINAL`.
5. **Evaluar la equidad.** Antes de cualquier uso, hay que medir el desempeño y la calibración por subgrupos (sexo, área de residencia, estrato, edad). Ese análisis falta y es un paso a añadir.
6. **Hacer validación externa.** Hay que probar el modelo en datos de otro periodo o de otra región antes de considerarlo utilizable.
7. **Usarlo como apoyo, no como decisión.** El objetivo es apoyar la priorización del seguimiento y de las medidas de protección, como complemento de la valoración de riesgo profesional. El modelo identifica marcadores de riesgo en los datos, no causas.
8. **Desplegarlo.** `modelo_final.joblib` y la función `predecir_y_explicar` son la base para un script o servicio que reciba casos nuevos y devuelva la probabilidad con su explicación.
