# AGENTS.md

## Alcance

Este archivo aplica a todo `tallyguard-models`. Aquí viven los datos de trabajo, los notebooks, la evaluación y la exportación de modelos. La API FastAPI y el agente viven en el repositorio [TallyGuard](https://github.com/ChildishTitan90/TallyGuard). Ubica los cambios de integración allí y mantén separados los experimentos de fraude y crédito.

## Entorno y comprobaciones

Usa Python 3.12 y `uv`. Ejecuta los comandos desde la raíz. Para reproducir las comprobaciones de [CI](.github/workflows/modelos-ci.yml):

```powershell
uv sync --locked --no-dev
uvx ruff@0.17.8 check src evaluacion tests --select E9,F
uv run --locked --no-dev --with pytest==9.2.0 python -m pytest tests
```

- Mantén las pruebas de CI independientes de los CSV y los modelos serializados. Usa datos sintéticos cuando necesites verificar métricas o comportamiento de los pipelines.
- [`evaluacion/metricas.py`](evaluacion/metricas.py) implementa TG-63. Recibe etiquetas binarias y scores de la clase positiva. Calcula precisión y recall al umbral indicado y ROC-AUC sobre los scores. Para evaluar E32, pasa su umbral explícitamente. El valor por defecto de la función es genérico.
- Respeta las exclusiones de [`.gitignore`](.gitignore). Mantén fuera de Git los datasets crudos, los datos procesados, el caché de predicciones y los artefactos de `models/`. Entrega los binarios y su ficha junto con el release.

## Fraude y evaluación temporal

- Sigue el protocolo `TG54-fraude-2026-v1`. Los experimentos usaron enero a agosto para desarrollo con folds de mayo a agosto, septiembre y octubre para validación y noviembre y diciembre para la prueba final.
- Conserva el orden cronológico y el desempate por ID. Ajusta preprocesamiento, selección de variables y modelos con los datos de entrenamiento de cada corte. Genera las predicciones fuera de muestra del ensamble con meses anteriores y excluye identificadores y columnas que revelen el fraude de las entradas al modelo.
- Consulta el [notebook maestro](notebooks/TG54_experimentos_fraude.ipynb) y el [CSV de resultados](reports/resultados_experimentos.csv) para comparar experimentos. Si actualizas una corrida, sincroniza su fila en ambos. Las 1,654 alertas de septiembre y octubre son un cupo de comparación, independiente de la regla de inferencia del release.
- La configuración de E32 y su umbral se fijaron antes de la [prueba final](notebooks/TG54_prueba_final.ipynb). Conserva noviembre y diciembre como evidencia de esa prueba. Para evaluar una configuración nueva, usa datos de desarrollo y reserva un bloque posterior independiente para su confirmación.

## Modelo de fraude E32 · versión modelo-v1

- E32 usa tres modelos generales, cuatro especialistas por tipo de fraude y CatBoost. Una regresión logística combina las ocho señales. La implementación está en [`src/modelo_final_fraude.py`](src/modelo_final_fraude.py).
- El script oficial evalúa noviembre y diciembre con un ajuste de enero a octubre y luego entrena el modelo para la app con todo el dataset 2026. Las métricas de la ficha corresponden al primer ajuste. El archivo serializado corresponde al segundo.
- Para regenerar el modelo, coloca el CSV de fraude en `data/raw/credit_card_fraud_detection_2026.csv` y ejecuta `uv run --locked python -m src.modelo_final_fraude`. Este comando escribe `models/fraud_clf.joblib` y `models/model_card.json`. La copia local preparada para revisión está en `models/modelo-v1/`. Comprueba en la ficha que el artefacto elegido sea E32 con versión `modelo-v1`.
- Para empaquetar, reúne el `.joblib`, su ficha, las dependencias de inferencia, `src/ensambles_fraude.py` y `src/boosting_fraude.py`. Los nombres de importación deben seguir disponibles al cargar el archivo. Incluye una transacción ficticia de ejemplo y prueba la carga y la predicción desde una carpeta independiente después de extraer el paquete.
- La ficha define las 35 columnas, sus tipos y el umbral del release (`0.020`). La app usa el score de la clase positiva y marca alerta cuando `score >= umbral`. Usa la misma ficha y el mismo artefacto en una integración. Para consultar por ID o a partir de texto, la app debe recuperar las variables que falten antes de llamar al modelo.

## Entrega y pendientes

- **TG-54.** E32 está entrenado y el paquete local `modelo-v1-e32.zip` se verificó en un proceso independiente. Queda publicar el release con el título **Modelo de fraude E32 · v1**, el paquete y su SHA-256. El identificador de versión en la ficha es `modelo-v1`.
- **TG-63 y CI.** El evaluador y sus pruebas están en esta rama. Ruff y las 32 pruebas pasaron en local. Comprueba la ejecución de GitHub Actions en el PR antes de dar por verificada la CI remota.
- **TG-47 y TG-48.** Queda acordar con Fernando el contrato de fraude y conectar `POST /predecir` en TallyGuard. El paquete incluye un borrador Pydantic y ejemplos de entrada y respuesta para esa revisión.
- **Crédito.** Hay experimentos en los notebooks `02_eda_credito` y `03_experimentos_credito`. Queda elegir y validar el modelo de crédito y preparar su propio paquete de inferencia.
