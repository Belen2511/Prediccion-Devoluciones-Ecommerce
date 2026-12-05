# Predicción de devoluciones en e-commerce (1 millón de pedidos)

Proyecto final de **Data Science I** de la Diplomatura en Ciencia de Datos (Coderhouse).
Clasificación binaria con Python y scikit-learn para estimar el **riesgo de que un pedido sea devuelto antes del despacho**, sobre un dataset de 1.000.000 de transacciones.

**Autora:** Romina Belén Vögeli

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Belen2511/Prediccion-Devoluciones-Ecommerce/blob/main/Vogeli_Romina_Entregable_Final.ipynb)

📄 [Versión PDF del notebook](Vogeli_Romina_Entregable_Final.pdf)

## Problema de negocio

Cada devolución le cuesta al marketplace logística inversa, reembolso y pérdida de margen, y hoy se descubre recién cuando ocurre. La pregunta del proyecto es:

> ¿Qué características del pedido (producto, precio, descuento, vendedor, logística y ciudad) permiten predecir si será devuelto?

Hipótesis de trabajo:
- **H1:** a mayor descuento, mayor probabilidad de devolución.
- **H2:** a más días de envío, mayor probabilidad de devolución.
- **H3:** los vendedores con peor calificación concentran más devoluciones.

## Datos

- **Fuente:** dataset público de Kaggle *Amazon E-commerce (1M)*: transacciones de cinco ciudades de India, 20 columnas.
- **Preparación:** el script `agregar_columnas_dataset.py` agrega `order_id` (agrupa las compras de un mismo cliente en una misma fecha) y renombra `user_id` a `cliente_id`. Resultado: `amazon_ecommerce_1M_modificado.csv`, con 1.000.000 de filas y 21 columnas.
- **Variable objetivo:** `is_returned`. Solo el **11,6 %** de los pedidos se devuelve, así que las clases están desbalanceadas.
- El CSV pesa 146 MB y supera el límite de GitHub, por eso no está en este repositorio. Se puede descargar desde [esta carpeta de Google Drive](https://drive.google.com/drive/folders/1A6IOfL2izQ6h-YYtNmtQNLX203tCcAw2?usp=sharing).

## Proceso

El notebook está organizado en seis secciones:

1. **Introducción:** contexto de negocio, objetivo, pregunta analítica, hipótesis y carga de los datos.
2. **Análisis exploratorio (EDA):** control de nulos, duplicados, tipos y consistencia; estadística descriptiva, distribuciones y outliers (criterio de Tukey); tasa de devolución por días de envío, rating, ciudad, descuento y vendedor; **pruebas chi-cuadrado** de las hipótesis con tamaño del efecto (V de Cramér).
3. **Preparación de datos:** feature engineering (`envio_6_dias`, `rating_bajo`, mes y día de compra); selección de variables (sin fuga, identificadores ni redundancias), verificada con información mutua (`SelectKBest`); pipeline con `SimpleImputer`, `StandardScaler` y `OneHotEncoder` ajustado solo con entrenamiento; partición estratificada en entrenamiento, validación y prueba.
4. **Modelado:** línea base (`DummyClassifier`), Regresión Logística y Random Forest optimizado con `GridSearchCV`, con `class_weight="balanced"` y umbral elegido en validación.
5. **Métricas y evaluación:** Precision, Recall, F1, AUC-ROC y AUC-PR en el conjunto de prueba (usado una sola vez), matrices de confusión, curvas e importancia de variables.
6. **Conclusiones y recomendaciones.**

## Hallazgos principales

![Tasa de devolución según los días de envío](imagenes/devolucion_por_dias_envio.png)

- **Los envíos de 6 días se devuelven el doble:** 20,7 % frente a ~10,6 % con 1 a 5 días. No hay un aumento gradual, sino un salto.
- **Los productos con rating menor a 3,0 se devuelven el 31,3 %**, frente al 11,0 % del resto. Cuando las dos condiciones se combinan, la tasa llega a ~41 %.
- **La ciudad influye a través de la logística:** los envíos de 6 días existen solo en Bangalore, Chennai e Hyderabad.
- **H1 y H3 no se sostienen:** ni el descuento ni la calificación del vendedor cambian la tasa de devolución (chi-cuadrado, p = 0.37 y p = 0.15). **H2 se sostiene solo en parte:** el efecto aparece únicamente con 6 días de envío (entre 1 y 5 días no hay diferencia, p = 0.52).

![Tasa de devolución según el rating del producto](imagenes/devolucion_por_rating.png)

## Resultados de los modelos (conjunto de prueba)

| Modelo | Precision | Recall | F1 | AUC-ROC | AUC-PR |
|---|---|---|---|---|---|
| Línea base (siempre "no devuelto") | 0,000 | 0,000 | 0,000 | 0,500 | 0,116 |
| Regla simple (6 días o rating < 3) | 0,226 | 0,246 | 0,236 | 0,568 | 0,143 |
| Regresión Logística | 0,226 | 0,247 | 0,236 | 0,570 | 0,174 |
| Random Forest | 0,226 | 0,246 | 0,236 | 0,568 | 0,172 |

![Curvas ROC y Precision-Recall](imagenes/curvas_roc_pr.png)

- Los dos modelos superan a la línea base, que tiene 88,4 % de *accuracy* pero no detecta ninguna devolución. Los pedidos que marcan como riesgo se devuelven casi el doble que el promedio (22,6 % frente a 11,6 %).
- **El feature engineering cerró la brecha** entre la Regresión Logística y el Random Forest: sin `envio_6_dias` y `rating_bajo`, el modelo lineal quedaba atrás.
- **Modelo elegido: Regresión Logística.** Rinde igual que el Random Forest, entrena en segundos y es más fácil de explicar al negocio.
- **Una regla simple de dos condiciones rinde casi lo mismo.** Hoy no hace falta un modelo de ML para esta decisión; se justificaría al sumar variables que la regla no capta, como el historial de devoluciones.

![Importancia de las variables en el Random Forest](imagenes/importancia_variables.png)

## Recomendaciones para el negocio

- **Logística:** auditar las rutas de Bangalore, Chennai e Hyderabad para eliminar los envíos de 6 días (unas 10.000 devoluciones menos por millón de pedidos, si se comportaran como el resto).
- **Catálogo:** revisar los productos con rating menor a 3,0, que son el 3 % de los pedidos pero tienen un 31 % de devolución.
- **Operaciones:** aplicar una acción preventiva antes del despacho a los pedidos que cumplen la regla (~13 % del total, que concentran cerca de un cuarto de las devoluciones).

## Limitaciones

- `shipping_time_days` es el tiempo **real** de envío. Para predecir antes del despacho habría que usar el tiempo estimado; si no, la variable genera fuga de información.
- El dataset parece simulado (categorías, dispositivos y medios de pago casi perfectamente equilibrados), así que conviene validar con datos reales.
- Mejoras futuras: variables de historial (devoluciones previas del cliente, producto y vendedor), partición temporal, umbral elegido según costos y modelos de *boosting*.

## Cómo ejecutarlo

- **Google Colab:** abrir el notebook y usar *Entorno de ejecución → Ejecutar todas*. La celda de carga descarga el dataset desde Google Drive.
- **Jupyter local:** dejar `amazon_ecommerce_1M_modificado.csv` en la misma carpeta que el notebook y usar *Kernel → Restart & Run All*.

Requisitos: Python 3, pandas, scikit-learn, matplotlib y seaborn. La ejecución completa tarda varios minutos por el tamaño del dataset.

## Archivos

| Archivo | Contenido |
|---|---|
| `Vogeli_Romina_Entregable_Final.ipynb` | Notebook completo: EDA, preprocesamiento, modelado y conclusiones |
| `Vogeli_Romina_Entregable_Final.pdf` | El notebook ejecutado, en PDF (con todas las salidas y gráficos) |
| `agregar_columnas_dataset.py` | Script que genera el dataset modificado a partir del original |
| `imagenes/` | Gráficos principales usados en este README |

## Herramientas

Python · pandas · scikit-learn · matplotlib · seaborn · Google Colab / Jupyter
