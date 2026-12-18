# Arquitectura de tallyguard-models

> [!NOTE]
> **Diseño objetivo.** Estos diagramas muestran cómo **queremos** entrenar y publicar los modelos.
> Varias piezas todavía no existen. El estado de cada una está en la [tabla del final](#estado-de-cada-pieza).

Este repo **solo entrena modelos**: datos, notebooks, entrenamiento, evaluación y MLflow. La app
(web, API, agente) vive en [`TallyGuard`](https://github.com/ChildishTitan90/TallyGuard) y solo
descarga los modelos ya publicados.

## 1. De los datos al release

```mermaid
flowchart LR
    RAW[(data/raw<br/>CSV de Kaggle<br/>no se suben)] --> SAMPLE[data/sample<br/>muestras chicas]
    RAW --> PROC[data/processed]
    SAMPLE --> SPLIT[Partición temporal<br/>src/tallyguard/datos]
    PROC --> SPLIT
    SPLIT --> PIPE[Pipeline sin fuga<br/>imputar + escalar + modelo]
    PIPE --> FIT[Entrenar<br/>fraude/ · credito/]
    FIT --> EV[evaluar<br/>src/tallyguard/evaluacion]
    EV --> MLF[(MLflow<br/>compara corridas)]
    EV --> REP[reports/<br/>tablas y figuras]
    FIT --> ART[models/<br/>.joblib + model_card.json]
    ART --> REL[[Release modelo-vX]]
    REL --> APP[Repo TallyGuard<br/>descargar_modelo.py]
```

- **`data/raw`** y **`models/`** no se suben a git. Los modelos viajan en el release.
- **La partición respeta el tiempo**: no se entrena con transacciones del futuro.
- **Todo el preprocesamiento vive dentro del `Pipeline`**, así no hay fuga de datos.
- **`evaluar()`** es la misma función para todos los modelos, con la misma partición y semilla.
- **MLflow solo vive aquí.** La app no lo necesita.

## 2. Qué modelos salen de aquí

```mermaid
flowchart TB
    subgraph Fraude [Fraude · transacciones 2026]
        F1[Modelos del curso<br/>LogReg, Árbol, SVM, RF, MLP]
        F2[LightGBM E22<br/>y CatBoost]
        F1 --> E32[Ensamble E32]
        F2 --> E32
        E32 --> FS[fraud_clf.joblib]
    end
    subgraph Credito [Crédito · Lending Club]
        C1[Modelo PD<br/>préstamos cerrados]
        C1 --> CS[modelo PD .joblib]
    end
    FS --> MC[model_card.json<br/>versión, fecha, métricas, columnas]
    CS --> MC
```

Las métricas de `model_card.json` se llenan con la corrida real. No se escriben a mano.

## 3. CI y releases (plan)

```mermaid
flowchart LR
    PR[Pull request] --> CI[ci.yml<br/>ruff + pytest]
    CI --> SMOKE[Entrenamiento de humo<br/>con data/sample]
    SMOKE --> OK{¿Todo en verde?}
    OK -- Sí --> MERGE[Merge a main]
    OK -- No --> FIX[Corregir]
    TAG[Tag modelo-vX] --> RELY[release.yml<br/>entrena y sube archivos]
    RELY --> REL[[Release modelo-vX]]
```

## Estado de cada pieza

| Pieza | Carpeta | Estado |
|---|---|:---:|
| Entorno con `uv` | `pyproject.toml`, `uv.lock` | Hecho |
| Estructura de carpetas | `data/ models/ notebooks/ src/ tests/` | Hecho |
| Muestras chicas | `data/sample/` | Planeado (TG-53) |
| Modelo de fraude E32 (entrenar, medir y guardar) | `src/modelo_final_fraude.py` | Hecho (TG-54) |
| Función `evaluar()` | `src/tallyguard/evaluacion/` | Planeado |
| MLflow | `src/tallyguard/tracking.py` | Planeado |
| CI y release | `.github/workflows/` | Planeado |
| Release `modelo-v1` | GitHub Releases | Borrador con el modelo de fraude |
