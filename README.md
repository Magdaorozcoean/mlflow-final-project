# 🔥 Predicción del Fire Weather Index — Algerian Forest Fires

**Proyecto Final — MLOps**  
Maestría en Ciencia de Datos · Universidad EAN

---

## 📌 Descripción del Proyecto

Pipeline de Machine Learning **reproducible y automatizado** mediante CI/CD con GitHub Actions.

El objetivo es **predecir el Fire Weather Index (FWI)** — un índice numérico que mide el peligro de propagación de incendios forestales — a partir de variables meteorológicas registradas en dos regiones de Argelia durante el verano de 2012.

> **¿Por qué este problema es relevante?**  
> Colombia pierde decenas de miles de hectáreas por incendios forestales cada año, especialmente en la Orinoquia y la Amazonía. Un pipeline automatizado capaz de predecir el FWI a partir de datos meteorológicos locales permite activar alertas tempranas antes de que ocurra el desastre — convirtiendo este proyecto en un caso de uso real de MLOps con impacto en gestión ambiental.

---

## 📊 Dataset

| Atributo | Valor |
|---|---|
| **Nombre** | Algerian Forest Fires Dataset |
| **Fuente** | UCI Machine Learning Repository |
| **Licencia** | CC BY 4.0 |
| **DOI** | https://doi.org/10.24432/C5KW4N |
| **Registros** | 244 observaciones diarias |
| **Regiones** | Bejaia (noreste) y Sidi Bel-Abbes (noroeste) de Argelia |
| **Período** | Junio — Septiembre 2012 |

### Variables del Dataset

| Variable | Descripción | Unidad |
|---|---|---|
| `Temp` | Temperatura máxima al mediodía | °C (22–42) |
| `RH` | Humedad relativa | % (21–90) |
| `Ws` | Velocidad del viento | km/h (6–29) |
| `Rain` | Lluvia total del día | mm (0–16.8) |
| `FFMC` | Fine Fuel Moisture Code | índice FWI |
| `DMC` | Duff Moisture Code | índice FWI |
| `DC` | Drought Code | índice FWI |
| `ISI` | Initial Spread Index | índice FWI |
| `BUI` | Buildup Index | índice FWI |
| **`FWI`** | **Fire Weather Index** ← **Variable objetivo** | 0–31.1 |

---

## 🏗️ Estructura del Proyecto

```
ml-pipeline-algerian/
├── src/
│   └── train.py                  # Pipeline principal
├── tests/
│   └── test_pipeline.py          # Pruebas de validación
├── .github/
│   └── workflows/
│       └── ml.yml                # CI/CD con GitHub Actions
├── config.yaml                   # Hiperparámetros y configuración
├── Makefile                      # Tareas automatizadas
├── requirements.txt              # Dependencias
└── README.md
```

---

## ⚙️ Instalación y Uso Local

### 1. Clonar el repositorio
```bash
git clone https://github.com/TU_USUARIO/ml-pipeline-algerian.git
cd ml-pipeline-algerian
```

### 2. Instalar dependencias
```bash
make install
```

### 3. Ejecutar el pipeline completo
```bash
make train
# o directamente:
python src/train.py
```

### 4. Ejecutar pruebas de validación
```bash
make test
```

### 5. Ver resultados en MLflow UI
```bash
mlflow ui
```
Abrir en el navegador: **http://localhost:5000**  
Navegar a: **Experiments → algerian-forest-fires-fwi**

---

## 🤖 Modelo

**Algoritmo:** `GradientBoostingRegressor` (scikit-learn)

| Hiperparámetro | Valor |
|---|---|
| `n_estimators` | 150 |
| `max_depth` | 4 |
| `learning_rate` | 0.08 |
| `random_state` | 42 |

### Métricas de Evaluación

| Métrica | Descripción |
|---|---|
| **MSE** | Error cuadrático medio |
| **RMSE** | Raíz del error cuadrático medio |
| **MAE** | Error absoluto medio |
| **R²** | Coeficiente de determinación (objetivo: > 0.90) |

---

## 🔬 MLflow Tracking

El experimento queda registrado localmente en `mlruns/`. Se registran:

- ✅ Parámetros del modelo (`mlflow.log_param`)
- ✅ Métricas de evaluación (`mlflow.log_metric`)
- ✅ Modelo serializado con **firma** e **input example** (`mlflow.sklearn.log_model`)
- ✅ Modelo registrado como `algerian-fwi-model`

---

## 🚀 CI/CD con GitHub Actions

El workflow `.github/workflows/ml.yml` se activa automáticamente con cada push a `main`:

```
1. make install   →  Instala dependencias
2. make lint      →  Verifica estilo del código (flake8)
3. make test      →  Pruebas de validación del pipeline
4. make train     →  Entrenamiento completo del modelo
5. Upload         →  Guarda mlruns/ como artefacto del workflow
```

---

## 📦 Dependencias

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
mlflow>=2.10.0
pyyaml>=6.0
ucimlrepo>=0.0.3
```

---

## 📖 Referencia del Dataset

> Abid, F. (2019). *Algerian Forest Fires Dataset*. UCI Machine Learning Repository.  
> https://doi.org/10.24432/C5KW4N  
> Licencia: Creative Commons Attribution 4.0 International (CC BY 4.0)
