# Recomendador de contenidos para un diario digital

Trabajo final en grupo del Posgrado en Ciencia de Datos (UCEMA, 2024). Propone qué secciones mostrarle a cada lector de un diario digital a partir de su historial de navegación.

## Enfoque

El sistema combina tres fuentes de recomendación y arma una lista final de hasta 6 secciones por usuario:

1. **Usuarios similares:** matriz usuario × sección y similitud del coseno (`scikit-learn`, `scipy`).
2. **Modelo supervisado:** un modelo entrenado con XGBoost a partir del perfil de lectura del usuario.
3. **Historial propio:** las secciones que el usuario más leyó en sus últimos días activos.

La evaluación usa validación cruzada (`KFold`) y la métrica MAR@k, comparando lo recomendado con lo que el usuario leyó después.

Además incluye una herramienta chica de apoyo a SEO que consulta Google Trends para Argentina (`pytrends`).

## Archivos

| Archivo | Qué hace |
|---|---|
| `main.py` | Arma la matriz usuario × sección, genera y combina las recomendaciones y las evalúa. |
| `m_cargar_datos.py` | Descarga y prepara los datos de navegación. |
| `m_config.py` | Configuración (origen de los datos). |
| `m_crear_perfil_random.py` | Crea perfiles de usuario de prueba. |
| `m_recomendador.py` | Carga el modelo entrenado y genera recomendaciones. |
| `SEO_Trends.py` | Interfaz `tkinter` para ver tendencias y búsquedas relacionadas en Google Trends. |

El modelo entrenado (`modelo_entrenado.pkl`) no está en el repositorio por su tamaño.

## Cómo correrlo

Requiere Python 3.10.

```bash
pip install -r requirements.txt
python main.py          # recomendador y evaluación
python SEO_Trends.py    # herramienta de tendencias
```

## Stack

Python · pandas · NumPy · scikit-learn · SciPy · XGBoost · pytrends
