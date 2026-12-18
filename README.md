<!--
  Pendientes del README:
  - Cambiar el badge de CI por el real de GitHub Actions cuando exista .github/workflows/ci.yml.
  - Cambiar el badge de licencia cuando el equipo elija una y se agregue el archivo LICENSE.
  - Agregar el enlace del demo cuando haya un despliegue que funcione.
  - Llenar las tablas de resultados con métricas reales del repo.
-->

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0B1F3A,100:1F6FEB&height=180&section=header&text=TallyGuard&fontSize=64&fontColor=ffffff&fontAlignY=38&desc=Copiloto%20bancario%20de%20fraude%20y%20cr%C3%A9dito&descSize=18&descAlignY=60" alt="TallyGuard" width="100%"/>

**Un solo agente. Dos dominios críticos de la banca. Cero montos inventados.**

Detección de fraude transaccional y evaluación de crédito con modelos explicables,<br/>
orquestados por un agente con *tool calling* que cita la política del banco antes de decidir.

<br/>

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/deps-uv-DE5FE9?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![CI](https://img.shields.io/badge/CI-planeado-lightgrey?logo=githubactions&logoColor=white)](#cronograma)
[![Ruff](https://img.shields.io/badge/lint-ruff%20(planeado)-lightgrey)](https://docs.astral.sh/ruff/)
[![Licencia](https://img.shields.io/badge/licencia-por%20definir-lightgrey)](#licencia)
[![Estado](https://img.shields.io/badge/estado-v1%20en%20construcci%C3%B3n-orange)](#cronograma)
[![Entrega](https://img.shields.io/badge/entrega-26%20ene%202027-0B1F3A)](#cronograma)

[Visión](#visión) · [Arquitectura](#arquitectura) · [Capacidades](#capacidades) · [Monto seguro](#cómo-se-calcula-el-monto-seguro) · [Resultados](#resultados) · [Cronograma](#cronograma) · [Instalación](#cómo-correrlo)

</div>

---

<div align="center">
<img src="docs/assets/flujo-entrenamiento.svg" alt="Animación del diseño objetivo: los datos pasan por partición temporal, pipeline, entrenamiento y evaluación con MLflow, y el modelo se publica como release para la app" width="100%"/>
</div>

> [!NOTE]
> **Proyecto en construcción, documentado con honestidad.** TallyGuard es el proyecto final del
> **Samsung Innovation Campus** (IA), con entrega el **26 de enero de 2027**. Cada fila de este README
> indica si algo está **hecho**, **en progreso** o **planeado**. Las métricas solo aparecen
> cuando salen de un experimento reproducible del repositorio.

## Visión

Los bancos operan fraude y crédito como silos. Un analista que revisa una transacción sospechosa y
luego una solicitud de préstamo del mismo cliente salta entre sistemas, reglas y criterios distintos.

**TallyGuard** propone un copiloto único que:

1. **Detecta fraude** en transacciones con clases muy desbalanceadas, cuidando tanto la pérdida por
   fraude como el costo de bloquear a un cliente legítimo.
2. **Evalúa crédito**: estima la probabilidad de impago (PD), calcula la **pérdida esperada** y
   propone el **monto máximo seguro** que respeta la política de riesgo, con contraofertas *what-if*.
3. **Explica y cita**: cada decisión viene con los factores que la movieron (SHAP) y la regla de
   la política interna que la respalda (RAG).

La regla de diseño más importante: **el LLM no calcula nada.** Enruta, valida entradas y traduce a
lenguaje de negocio. Toda probabilidad y todo monto sale de un modelo versionado o de una fórmula
auditable.

## Arquitectura

```mermaid
flowchart LR
    U([Analista]) --> UI[Página web Next.js<br/>repo TallyGuard]
    UI --> API[FastAPI<br/>API REST]
    API --> AG{{Agente LangGraph<br/>tool calling + guardrails}}

    AG -->|"evaluar_riesgo_fraude()"| F[Modelo de fraude<br/>E32]
    AG -->|"evaluar_solicitud_credito()"| PD[Modelo PD<br/>Lending Club]
    AG -->|"simular_contraoferta_credito()"| EL[Motor de pérdida esperada<br/>PD × LGD × monto]
    AG -->|"consultar_politica_bancaria()"| RAG[(PostgreSQL + pgvector<br/>búsqueda híbrida + reranker)]

    PD --> EL
    F --> X[SHAP<br/>explicaciones]
    PD --> X

    ML[(MLflow<br/>experimentos y modelos)] -.-> F
    ML -.-> PD

    subgraph Artefactos versionados
        F
        PD
        EL
    end
```

### Qué hace este repo

Este repo **solo entrena y publica modelos**. La app (web, API, agente) está en
[`TallyGuard`](https://github.com/ChildishTitan90/TallyGuard) y descarga el release `modelo-vX`.
Más diagramas (modelos que salen, CI y releases) en [`docs/arquitectura.md`](docs/arquitectura.md).

```mermaid
flowchart LR
    D[(data/sample<br/>data/raw)] --> S[Partición temporal]
    S --> P[Pipeline sin fuga]
    P --> E[Entrenar]
    E --> V["evaluar()"]
    V --> M[(MLflow)]
    E --> A[models/<br/>.joblib + model_card.json]
    A --> R[[Release modelo-vX]]
    R --> APP[Repo TallyGuard]
```

### Así se pretende que funcione

> [!CAUTION]
> **Maqueta.** El GIF muestra el flujo de trabajo objetivo. Los comandos son ilustrativos y no
> hay métricas reales: se llenan con la corrida real.

<div align="center">
<img src="docs/assets/demo-maqueta.gif" alt="Maqueta de terminal: se entrena con la muestra, se evalúa, se registra en MLflow, se crea el tag modelo-v0 y la app descarga el modelo" width="85%"/>
</div>

**Principios de arquitectura**

| Principio | Qué significa en el código |
|---|---|
| Dominios separados | Fraude y crédito nunca comparten tabla ni modelo. Cada uno se registra en MLflow con sus métricas, parámetros y metadatos. |
| Sin fuga de datos | Todo preprocesamiento (imputación, escalado, IQR) vive dentro de un `Pipeline` y se ajusta solo en los *folds* de entrenamiento. |
| Validación temporal | En fraude, la partición respeta el orden del tiempo (`transaction_datetime`); no se mezclan transacciones futuras en el entrenamiento. |
| El LLM no inventa números | Las herramientas devuelven valores tipados; el agente solo puede repetirlos. Un set de evaluación lo verifica. |
| Política como fuente de verdad | Los umbrales de aprobación viven en el documento de políticas, no en el *prompt*. |

## Capacidades

| Área | Capacidad | Estado |
|---|---|:---:|
| **Entorno** | Python 3.12 con `uv` y `uv.lock` reproducible | Hecho |
| | Estructura de carpetas `data/ models/ notebooks/ src/ tests/` | Hecho |
| **Fraude** | EDA del dataset de transacciones 2026 | Hecho |
| | Partición temporal (ene–ago, sep–oct, nov–dic) y pipeline sin fuga de datos | Hecho |
| | Modelos del curso: regresión logística, árbol, SVM lineal, Random Forest y MLP | Hecho |
| | **LightGBM** compacto (E22), el mejor modelo individual | Hecho |
| | Ensamble E32 (stacking con especialistas por tipo de fraude y CatBoost) | Hecho |
| | Umbral de decisión elegido por costo (fraude perdido vs. revisar alertas) | Hecho |
| | Prueba final en noviembre–diciembre, con reglas fijadas antes | Hecho |
| | Búsqueda de hiperparámetros con Optuna | No se usó |
| **Crédito** | Modelo de PD entrenado con **todos** los préstamos cerrados | Planeado |
| | Pérdida esperada `PD × LGD × monto` y monto seguro por política | Planeado |
| | Contraofertas *what-if* (monto, plazo) | Planeado |
| **Explicabilidad** | SHAP global y por predicción | Planeado |
| **MLOps** | Seguimiento de experimentos y registro de modelos con MLflow | Planeado |
| **Agente** | Agente en LangGraph con 4 herramientas tipadas | Planeado |
| | RAG sobre políticas: búsqueda híbrida (texto completo + pgvector), reranker, RAG agéntico y cita obligatoria de regla y versión. Vive en el repo [TallyGuard](https://github.com/ChildishTitan90/TallyGuard/blob/main/docs/rag.md) | Planeado |
| | Set de evaluación: el agente nunca inventa montos ni probabilidades | Planeado |
| **Ingeniería** | Pruebas con `pytest` | Planeado |
| | CI en GitHub Actions con `ruff` + `pytest` | Planeado |
| | API con FastAPI | Planeado |
| | Contenedor Docker | Planeado · opcional |
| | Demo pública en Hugging Face Spaces | Planeado · opcional |
| | Video corto de demostración | Planeado |

## Cómo se calcula el monto seguro

Esta es la decisión de diseño central del dominio de crédito.

**Enfoque descartado.** Entrenar una regresión del monto (`loan_amnt`) usando solo los préstamos
`Fully Paid`. Ese modelo aprende *cuánto le prestaban a la gente que pagó*, no *cuánto se le puede
prestar a alguien sin exceder el riesgo*. Imita decisiones pasadas del banco en lugar de medir riesgo.

**Enfoque adoptado.** Separar la estimación de riesgo de la decisión de negocio:

1. **Modelo de PD** entrenado con *todos* los préstamos cerrados de Lending Club
   (`Charged Off` = 1, `Fully Paid` = 0), con el monto solicitado como variable de entrada.
2. **Pérdida esperada** para un monto candidato *M*:

   ```text
   EL(M) = PD(cliente, M) × LGD × M
   ```

   donde **LGD** (pérdida dado el incumplimiento) se estima a partir de las recuperaciones
   observadas en los préstamos `Charged Off` o se fija como supuesto explícito y documentado.
3. **Monto seguro** = el mayor *M* que cumple el umbral de la política del banco, por ejemplo
   `EL(M) / M ≤ pérdida máxima tolerada` o `PD(cliente, M) ≤ PD máxima`. El umbral se lee del
   documento de políticas, no se fija en el código.
4. **Contraoferta**: si el monto solicitado no cumple, el sistema busca el mayor monto (o el plazo)
   que sí cumple y lo presenta con su PD y su pérdida esperada.

> [!WARNING]
> **Sesgo de rechazo (*reject inference*).** Lending Club solo publica préstamos que **fueron
> aprobados**. El modelo nunca ve a los solicitantes rechazados, así que su PD puede subestimar el
> riesgo de perfiles que el banco original no habría aprobado. TallyGuard no corrige este sesgo en
> esta entrega; lo declara, limita las recomendaciones a rangos vistos en entrenamiento y lo deja como
> trabajo futuro.

## Resultados

> [!IMPORTANT]
> Las tablas de crédito y del agente se llenan en la última semana, solo con resultados reproducibles
> desde el repo. Las de fraude ya tienen resultados reales.

### Fraude (transacciones 2026, partición temporal)

**Prueba final en noviembre–diciembre**, meses que ningún modelo vio. Las reglas se fijaron antes de
ejecutarla ([notebook](notebooks/TG54_prueba_final.ipynb)).

| Modelo y regla | PR-AUC | ROC-AUC | Alertas al día | Fraudes detectados | Precisión | Costo total |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **E32, umbral 0.020 (elegido)** | 0.182 | 0.863 | 71 | **283 de 352 (80%)** | 6.5% | **219 mil MXN** |
| E32, cupo del 9.78% | 0.182 | 0.863 | 27 | 197 de 352 (56%) | 12.0% | 344 mil MXN |
| E22 (LightGBM), cupo del 9.78% | 0.186 | 0.863 | 27 | 190 de 352 (54%) | 11.6% | 348 mil MXN |
| Sin modelo | — | — | 0 | 0 | — | 1.08 millones MXN |

El costo suma revisar alertas (unos 25 MXN cada una) y el fraude que se escapa, con supuestos públicos
de una fintech mexicana ([revisión de umbrales](notebooks/TG54_revision_umbrales.ipynb), sección 5).

**Validación en septiembre–octubre**, el mejor experimento de cada familia con el mismo cupo de 1,654
alertas ([notebook maestro](notebooks/TG54_experimentos_fraude.ipynb), 37 experimentos).

| Modelo | PR-AUC | ROC-AUC | Recall | Precisión | Experimento |
|---|:---:|:---:|:---:|:---:|---|
| Árbol de decisión | 0.119 | 0.805 | 46.7% | 10.2% | E11 |
| SVM lineal | 0.142 | 0.829 | 49.2% | 10.8% | E21 |
| MLP | 0.149 | 0.824 | 46.1% | 10.1% | E19 |
| Regresión logística | 0.162 | 0.835 | 50.6% | 11.1% | E04 |
| Random Forest | 0.171 | 0.842 | 50.3% | 11.0% | E08 |
| LightGBM compacto | **0.190** | **0.854** | 54.4% | 11.9% | E22 |
| **Ensamble E32 (elegido)** | 0.188 | 0.853 | **56.4%** | **12.3%** | E32 |

*Se usa PR-AUC como métrica guía porque la clase de fraude es minoritaria y la exactitud
(accuracy) no informa nada útil en ese escenario.*

### Crédito (Lending Club, préstamos cerrados)

| Modelo de PD | ROC-AUC | Brier score | Calibración | Fuente |
|---|:---:|:---:|:---:|---|
| Regresión logística | — | — | — | pendiente |
| Random Forest | — | — | — | pendiente |
| **LightGBM (baseline)** | — | — | — | pendiente |

### Agente

| Prueba | Casos | Aprobados | Fuente |
|---|:---:|:---:|---|
| No inventa montos ni probabilidades | — | — | pendiente |
| Cita la política correcta | — | — | pendiente |

## Cronograma

Plan de trabajo hasta la entrega del **26 de enero de 2027**.

| Semanas | Hasta | Entregable | Estado |
|---|---|---|:---:|
| **1–2** | 9 dic 2026 | Fraude v1: partición temporal, pipeline sin fuga, modelos del curso + LightGBM, pruebas con pytest y CI con ruff en GitHub Actions | En progreso |
| **3–4** | 23 dic 2026 | Crédito: modelo de PD, pérdida esperada y monto seguro; explicaciones con SHAP en ambos dominios | Planeado |
| **5–6** | 6 ene 2027 | MLflow para experimentos y registro de modelos; API con FastAPI | Planeado |
| **7–8** | 20 ene 2027 | Agente en LangGraph y RAG con pgvector, con su set de evaluación | Planeado |
| **Última** | 26 ene 2027 | Demo desplegado, README final con métricas reales y video corto | Planeado |

Opcionales si el calendario lo permite: Docker, demo en Hugging Face Spaces y búsqueda de
hiperparámetros con Optuna.

```mermaid
gantt
    title TallyGuard hasta la entrega
    dateFormat YYYY-MM-DD
    axisFormat %d %b
    section Modelos
    Fraude v1 + LightGBM + pytest y CI :a1, 2026-11-26, 2026-12-09
    Crédito PD + pérdida esperada + SHAP :a2, after a1, 2026-12-23
    section Plataforma
    MLflow y FastAPI                   :a3, after a2, 2027-01-06
    Agente LangGraph y RAG pgvector    :a4, after a3, 2027-01-20
    section Entrega
    Demo + README final + video :a5, after a4, 2027-01-26
```

## Decisiones y limitaciones

**Decisiones**

- **LightGBM como referencia, no como reemplazo.** Los modelos del curso se comparan contra un
  baseline de gradient boosting, que es el estándar en datos tabulares, para saber qué tan lejos
  o cerca están.
- **Umbral por costo, no por 0.5.** En fraude, el punto de corte se elige según el costo relativo
  de un fraude no detectado frente a un cliente bloqueado sin razón.
- **E32 elegido por fraudes detectados con el mismo cupo.** En AP empata con E22; la ventaja del
  ensamble es pequeña y se confirmó en la prueba final.

**Limitaciones conocidas**

- Sesgo de rechazo en Lending Club (ver [monto seguro](#cómo-se-calcula-el-monto-seguro)).
- Los datos de fraude parecen sintéticos: todos los modelos se quedan cerca de 0.19 de PR-AUC. Los
  costos del umbral son supuestos públicos aproximados, no cifras de una empresa real.
- La LGD es una estimación agregada, no un modelo por cliente.
- Quedan fuera de esta entrega la detección de anomalías, la segmentación de clientes, las señales
  de texto y las redes neuronales. Son trabajo futuro.
- Es un proyecto académico y de portafolio. No es un sistema de decisión crediticia real ni
  sustituye la revisión humana.

## Cómo correrlo

**Requisitos:** Python 3.12 y [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/ChildishTitan90/TallyGuard.git
cd TallyGuard
uv sync --locked
```

Comprueba el entorno:

```bash
uv run --locked python -c "import pandas, sklearn, joblib; print('Entorno listo')"
```

**Datos de fraude.** Coloca `credit_card_fraud_detection_2026.csv` en `data/raw/` (lo comparte el
equipo; no se sube a git). Tiene 100,000 transacciones de 2026 con la etiqueta `is_fraud`.

**Modelo final de fraude.** Mide E32 en noviembre–diciembre, lo reentrena con todo 2026 y guarda
`models/fraud_clf.joblib` y `models/model_card.json` (unos 10 minutos):

```bash
uv run python -m src.modelo_final_fraude
```

**Datos de crédito.** Pendiente. Se documentará al iniciar el dominio de crédito (Lending Club, préstamos cerrados).

Git ignora los datos originales, los datos procesados y los modelos generados.

<details>
<summary><b>Próximamente: pruebas, MLflow, API y Docker</b></summary>

Estos comandos se activan cuando existan las piezas correspondientes:

```bash
uv run pytest                         # pruebas
uv run ruff check .                   # lint
uv run mlflow ui                      # experimentos (MLflow)
uv run uvicorn tallyguard.api:app     # API (FastAPI)
docker build -t tallyguard .          # contenedor (opcional)
```

</details>

## Estructura del proyecto

```text
tallyguard/
├── data/
│   ├── raw/          CSV originales (ignorados por git)
│   ├── processed/    muestras y particiones generadas
│   └── docs/         políticas del banco para el RAG
├── models/           artefactos de modelos y metadatos
├── notebooks/        exploración y experimentos
├── src/              código reutilizable de preparación y entrenamiento
├── tests/            pruebas
├── pyproject.toml    dependencias (uv)
├── uv.lock           versiones exactas
├── Dockerfile        contenedor  (planeado, opcional)
└── .github/workflows CI con ruff + pytest  (planeado)
```

*Lo marcado como (planeado) aún no existe. Las carpetas creadas todavía están vacías.*

## Stack

| Capa | Herramientas | Estado |
|---|---|:---:|
| Lenguaje y entorno | Python 3.12, uv | Hecho |
| Datos y ML clásico | pandas, scikit-learn, joblib | Instalado |
| Boosting y explicabilidad | LightGBM, CatBoost (hecho); SHAP (planeado) | En progreso |
| Calidad | pytest, ruff, GitHub Actions | Planeado |
| Experimentos y modelos | MLflow | Planeado |
| Servicio | FastAPI | Planeado |
| Agente y RAG | LangGraph, pgvector | Planeado |
| Opcionales | Docker, Hugging Face Spaces, Optuna | Planeado · opcional |

## Equipo y créditos

Proyecto en equipo desarrollado como proyecto final del
**Samsung Innovation Campus**.

| Integrante | GitHub |
|---|---|
| Víctor Antonio Hernández Paredes | [ChildishTitan90](https://github.com/ChildishTitan90) |
| Apolo | [OscarrGv](https://github.com/OscarrGv) |
| Gustavo | [gossbosther](https://github.com/gossbosther) |

**Datos:** transacciones con tarjeta de 2026 (`credit_card_fraud_detection_2026.csv`) y Lending Club Loan Data
(Kaggle). Cada dataset conserva su propia licencia y términos de uso.

## Licencia

Por definir por el equipo. Hasta que exista un archivo `LICENSE`, todos los derechos quedan
reservados a sus autores.

<div align="center">
<br/>
<sub>Hecho con rigor, por capítulos, en el Samsung Innovation Campus.</sub>
</div>
