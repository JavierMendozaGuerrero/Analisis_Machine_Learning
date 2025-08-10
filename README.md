# Machine Learning 
# Predicción del Rendimiento Académico de Estudiantes 

Este proyecto tiene como objetivo predecir la nota final (T3) de estudiantes de secundaria en función de 33 variables. Se han desarrollado dos enfoques principales:

- **Modelo I**: Utiliza todas las variables disponibles, incluyendo las notas de los trimestres anteriores (T1 y T2).
- **Modelo II**: Excluye las variables T1 y T2 para evaluar la capacidad predictiva sin depender del rendimiento anterior.

## Tabla de Contenidos

- [Machine Learning](#machine-learning)
- [Predicción del Rendimiento Académico de Estudiantes](#predicción-del-rendimiento-académico-de-estudiantes)
  - [Tabla de Contenidos](#tabla-de-contenidos)
  - [Descripción del Proyecto](#descripción-del-proyecto)
  - [Estructura y Orden de Ejecución](#estructura-y-orden-de-ejecución)
    - [Preprocesamiento Adicional](#preprocesamiento-adicional)
    - [Generación de Predicciones](#generación-de-predicciones)
  - [Modelos Implementados](#modelos-implementados)
  - [Evaluación](#evaluación)
  - [Autor](#autor)
  - [Requisitos](#requisitos)


##  Descripción del Proyecto

El conjunto de datos incluye variables relacionadas con:

- Información personal (edad, género, entorno...)
- Características familiares (educación de los padres, apoyo familiar...)
- Actividades y comportamiento (uso de internet, tiempo libre, consumo de alcohol...)
- Rendimiento académico (T1, T2, T3)

## Estructura y Orden de Ejecución

El desarrollo del proyecto está dividido en notebooks, que deben ejecutarse **en el siguiente orden** para seguir el hilo del análisis:

1. **`Exploracion_Inicial.ipynb`**  
   - Análisis exploratorio del dataset de entrenamiento.  
   - Preprocesamiento inicial (Imputación, Encoding, Estandarización y PCA).  
   - Genera el archivo `train_clean.csv` con los datos de entrenamiento transformados. (A partir de ese momento se leeran los datos de ese csv para los siguientes notebooks (2 a 6))
   - Entrena los modelos I y II con un modelo base (predicción por la media del resto de los datos).

2. **`RegLineal_Modelo1.ipynb`**  
   - Entrenamiento del Modelo I con regresión lineal usando `sklearn`.

3. **`Regularizacion_Modelo1.ipynb`**  
   - Entrenamiento del Modelo I con regresión lineal regularizada (Lasso, lambda = 0.1) y sin regularizar programada manualmente.  
   - Entrenamiento del Modelo I con regresión regularizada (Lasso, lambda = 0.1) usando `sklearn`.

4. **`Interaccion_Modelo1.ipynb`**  
   - Entrenamiento del Modelo I con regresión lineal incorporando un término de interacción: T1 * T2.

5. **`Arboles_Modelo2.ipynb`**  
   - Evaluación del Modelo II con árboles de decisión mediante métricas (RMSE, MAE y R²) para diferentes profundidades.  
   - Entrenamiento con:
     - Un árbol de regresión.
     - Random Forest programado manualmente.
     - Random Forest con `sklearn`.
     - Boosting programado manualmente.
     - Boosting con `sklearn`.
     - XGBoosting con  `sklearn`
     - HistGradienteBoosting con  `sklearn`
     - Combinación de XGBoost e HistGB 

6. **`MLP_Modelo2.ipynb`**  
   - Implementación de un perceptrón multicapa (MLP) como alternativa para el Modelo II (1 capa oculta).

###  Preprocesamiento Adicional

7. **`Limpia_DatosTest.ipynb`**  
   - Limpieza y procesamiento del archivo de test original `rendimiento_estudiantes_test_vacio.csv`.  
   - Genera el archivo `test_clean.csv` con los datos de test listos para predicción.

###  Generación de Predicciones

8. **`predicciones.py`**  
   - Script que carga los modelos seleccionados y realiza las predicciones sobre los datos test procesados.  
   - Genera el archivo final `predicciones_finales.csv`.

##  Modelos Implementados

- Predicción mediante la media del resto
- Regresión Lineal (con y sin regularización, con y sin interacciones)
- Árboles de Decisión (1 árbol, Random Forest, Boosting, XGBoost, HistGB)
- Red Neuronal (MLP)

##  Evaluación

Las métricas utilizadas para evaluar el rendimiento de los modelos son:

- **MAE** (Mean Absolute Error)  
- **RMSE** (Root Mean Squared Error)  
- **R²** (Coeficiente de determinación)

> Todas las métricas, junto con la selección de hiperparámetros se obtuvieron utilizando validación cruzada. Los resultados están disponibles en cada notebook correspondiente debajo de cada modelo.

##  Autor

**Javier Mendoza**  
Estudiante de [Ingeniería Matemática e Inteligencia Artificial]  
Correo: [202303993@alu.comillas.edu]  

Proyecto final de la asignatura **Aprendizaje Automático**  
Curso académico 2024/2025


##  Requisitos

- Python 3.10 o superior

Instala las dependencias con:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn

