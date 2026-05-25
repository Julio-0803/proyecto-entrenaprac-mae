# proyecto-entrenaprac-mae
Repositorio: https://github.com/Julio-0803/proyecto-entrenaprac-mae.git

# ML Pipeline E2E - CU Venta

Pipeline End-to-End de Machine Learning para entrenamiento, monitoreo, scoring TLV y generación de réplicas usando múltiples archivos CSV.

---

# Descripción del Proyecto

Este proyecto implementa un pipeline completo de Machine Learning orientado a campañas comerciales y scoring bancario.

El flujo incluye:

1. Preprocesamiento de datos
2. Entrenamiento del modelo con XGBoost
3. Optimización de hiperparámetros con Optuna
4. Registro de experimentos con MLflow
5. Monitoreo del modelo (PSI, AUC, Recall)
6. Postprocesamiento TLV
7. Segmentación en grupos de ejecución
8. Generación de archivos de réplica
9. Dashboard interactivo con Streamlit

---

# Arquitectura del Pipeline

```text
RAW CSVs
   ↓
Preprocessing
   ↓
Train/Test/Validation
   ↓
Training + Optuna + MLflow
   ↓
Monitoring (PSI / AUC / Recall)
   ↓
Postprocessing TLV
   ↓
Replica Files
   ↓
Dashboard Streamlit