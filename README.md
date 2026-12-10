# proyecto_academico_ia1_
Aplicación web con ML y RAG para pequeños comercios en Colombia.


# 🏪 Asistente de orientación para pequeños comercios en Colombia

Proyecto Final · **Inteligencia Artificial 1** · IV semestre, Ingeniería de Software
Institución Universitaria de Colombia · Docente: Mg. Amaury Giovanni Méndez Aguirre

## 1. Problemática

Muchos pequeños comercios y emprendimientos colombianos (tiendas de barrio, panaderías, peluquerías, etc.) no tienen acceso fácil a asesoría sobre formalización, contabilidad, inventario o pagos digitales. Este proyecto ofrece una **orientación inicial** combinando dos técnicas de IA:

1. **Machine Learning supervisado:** clasifica el *nivel operativo* del negocio (Bajo, Medio, Alto) a partir de datos sencillos.
2. **RAG simple:** responde preguntas con fragmentos recuperados de guías de buenas prácticas, mostrando las fuentes.

> ⚠️ **Los datos son sintéticos** (60 comercios simulados con fines académicos). No provienen de un estudio real y el sistema no reemplaza a un contador, abogado o asesor.

## 2. Estructura del repositorio

```
├── app.py                  # Interfaz Streamlit (ML + RAG + sesgo y ley de IA)
├── requirements.txt        # Dependencias
├── README.md
├── LICENSE                 # Licencia MIT
├── .gitignore              # Excluye __pycache__, entornos virtuales y claves
├── data/
│   ├── comercios_co.csv    # Dataset sintético (60 filas, sin nulos)
│   └── guias_apoyo.md      # Guías para el RAG (10 secciones)
└── src/
    ├── modelo_ml.py        # Entrenamiento, evaluación, predicción y auditoría de sesgo
    └── rag_simple.py       # Recuperación TF-IDF + respuesta extractiva
```

## 3. Requisitos de entorno y cómo ejecutarlo

- **Python 3.10 o superior**
- Dependencias (ver `requirements.txt`): `streamlit>=1.30`, `scikit-learn>=1.3`, `pandas>=2.0`, `numpy>=1.24`
- Sin GPU, sin APIs externas y sin claves.

```bash
git clone https://github.com/<tu-usuario>/<tu-repositorio>.git
cd <tu-repositorio>
python -m venv venv
source venv/bin/activate        # En Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Pruebas rápidas por terminal (sin interfaz):

```bash
python src/modelo_ml.py
python src/rag_simple.py
```

### Despliegue en Streamlit Community Cloud
1. Sube el repositorio a GitHub (público).
2. Entra a [share.streamlit.io](https://share.streamlit.io), inicia sesión con GitHub y elige **New app**.
3. Selecciona el repositorio, la rama principal y `app.py` como archivo principal.
4. Pulsa **Deploy**. No requiere claves ni variables de entorno.

## 4. Arquitectura

```
                    ┌───────────────────────────┐
   Usuario ───────▶ │   app.py (Streamlit)      │
                    └──────┬─────────────┬──────┘
                           │             │
              Datos del    │             │  Pregunta
              negocio      ▼             ▼
                  ┌──────────────┐  ┌──────────────────┐
                  │ modelo_ml.py │  │  rag_simple.py   │
                  │ RandomForest │  │ TF-IDF + coseno  │
                  └──────┬───────┘  └────────┬─────────┘
                         │                   │
                comercios_co.csv      guias_apoyo.md
                         │                   │
                         ▼                   ▼
              Nivel + probabilidades   Respuesta + fuentes
```

### Módulo ML (`src/modelo_ml.py`)
- **Modelo:** `RandomForestClassifier` (100 árboles, profundidad máxima 4) dentro de un `Pipeline` de scikit-learn.
- **Entradas:** tipo de negocio (one-hot), ventas, empleados, antigüedad, registro contable, RUT/matrícula, pagos digitales, control de inventario y margen.
- **Salida:** nivel operativo (Bajo/Medio/Alto) y probabilidad por clase.
- **Evaluación:** partición 75/25 estratificada, exactitud y reporte por clase. El modelo final se reentrena con todos los datos.
- **Explicabilidad:** importancia de variables mostrada en la app.

### Módulo RAG (`src/rag_simple.py`)
1. **Indexación:** cada sección `##` de la guía es un fragmento.
2. **Recuperación:** `TfidfVectorizer` (sin tildes, con stopwords en español y bigramas) + similitud de coseno.
3. **Generación extractiva:** la respuesta se arma con las frases más parecidas a la pregunta dentro de los fragmentos recuperados.
4. **Transparencia:** se muestran los fragmentos usados y su puntaje.
5. **Sin invención:** si ningún fragmento supera el umbral de similitud, el sistema dice que no tiene información.

No usa APIs externas, claves ni modelos descargables. Es un RAG sin LLM: la "generación" es extractiva, de modo que cada afirmación proviene literalmente de la guía.

## 5. Análisis de sesgo

| Riesgo | Descripción | Mitigación |
|---|---|---|
| Datos sintéticos y pequeños | 60 registros no representan a todo el país | Se declara en la app y el README; se recomienda ampliar con datos reales |
| Sesgo por proxy | Aunque `ciudad` no se usa para entrenar, puede correlacionarse con otras variables | Auditoría de exactitud por ciudad con validación cruzada |
| Sesgo de formalidad | El modelo premia RUT, contabilidad y pagos digitales; un negocio informal pero bien gestionado puede quedar con un nivel bajo | Mostrar probabilidades, no una sentencia única; supervisión humana |
| Etiqueta definida por reglas | El nivel operativo se generó con una regla de puntos más ruido, por lo que el modelo aprende esa regla | Se declara; en un caso real la etiqueta vendría de expertos |
| Cobertura del RAG | Solo responde lo que está en las guías | Mensaje explícito cuando no hay información |

La app incluye una tabla de exactitud por ciudad. Con 2 a 11 comercios por ciudad, las cifras son **indicativas, no concluyentes**.

## 6. Marco normativo y ley de IA

*Resumen académico, no asesoría jurídica. Verifica el estado de las normas en fuentes oficiales antes de sustentar (consulta realizada en diciembre de 2026).*

**Protección de datos personales**
- **Ley 1581 de 2012** y decretos reglamentarios: régimen general de habeas data en Colombia. La Superintendencia de Industria y Comercio (SIC) es la autoridad de control.
- La app **no recolecta ni almacena datos personales**; aplica minimización de datos.

**Política y regulación de IA en Colombia**
- **CONPES 4144 de 2025** (14 de febrero de 2025): Política Nacional de Inteligencia Artificial. Es política pública, no una ley con sanciones.
- **Proyecto de Ley 043 de 2025 Senado / 324 de 2025 Cámara:** primer intento de ley general de IA. Según la exposición de motivos de un proyecto posterior, fue **archivado** por no aprobarse en primer debate.
- **Nuevo proyecto de ley de IA** radicado en la Cámara de Representantes el 21 de julio de 2026. Es solo un proyecto.
- Según las fuentes consultadas, **no hay una ley general de IA vigente**; se aplican las normas existentes de protección de datos, consumidor y competencia.

**Referencia internacional**
- **Reglamento (UE) 2024/1689 (AI Act):** regulación basada en niveles de riesgo. Este proyecto, que no decide sobre crédito, empleo ni derechos de las personas, se asemeja a un sistema de riesgo limitado o mínimo (autoevaluación académica, no dictamen).

**Principios aplicados**
- **Transparencia:** el modelo, sus métricas y sus límites se explican en la app.
- **Trazabilidad:** cada respuesta del RAG cita fragmentos y puntajes.
- **Supervisión humana:** la herramienta orienta, no decide.
- **Minimización de datos:** no se piden datos personales.

## 7. Cumplimiento legal y licencia

- **Datos personales:** la app no solicita, recolecta ni almacena datos personales; los valores que se digitan solo viven en la sesión. El dataset es sintético, no contiene personas ni negocios reales.
- **Licencia:** código bajo licencia **MIT** (ver `LICENSE`). Las guías de `data/guias_apoyo.md` son de redacción propia y de carácter orientativo.
- **Uso:** herramienta académica, no sustituye asesoría profesional contable, tributaria o jurídica.

## 8. Limitaciones y trabajo futuro
- Reemplazar el dataset sintético por datos reales, con autorización y anonimización.
- Ampliar las guías y revisarlas con un contador o abogado.
- Probar embeddings o un LLM local para mejorar la recuperación, manteniendo la trazabilidad.
- Medir la calidad del RAG con un conjunto de preguntas de referencia.

## 9. Fuentes consultadas
- Documento CONPES 4144 de 2025, DNP: https://colaboracion.dnp.gov.co/CDT/Conpes/Econ%C3%B3micos/4144.pdf
- Cámara de Representantes, ficha del PL 324/2025C - 043/2025S: https://www.camara.gov.co/inteligencia-artificial/
- Ley 1581 de 2012, Superintendencia de Industria y Comercio: https://www.sic.gov.co
