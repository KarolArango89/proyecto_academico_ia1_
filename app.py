"""
app.py - Asistente de orientación para pequeños comercios en Colombia
Integra: (1) modelo de ML, (2) RAG simple, (3) sesgo y regulación de IA.
La presentación usa HTML5/CSS3 sencillo (st.markdown con unsafe_allow_html);
la lógica sigue en src/modelo_ml.py y src/rag_simple.py (sin cambios).
"""

import html
import re

import pandas as pd
import streamlit as st

from src.modelo_ml import auditar_sesgo, cargar_datos, entrenar_modelo, predecir
from src.rag_simple import RagSimple

st.set_page_config(page_title="Asistente para Pequeños Comercios", page_icon="🏪")

# ---------------------------------------------------------------------------
# Estilos CSS.
# ---------------------------------------------------------------------------
ESTILOS = """
<style>
.hero {background: linear-gradient(135deg, #0b4f6c, #0e7c86); border-radius: 14px;
       padding: 1.3rem 1.5rem; margin-bottom: 1rem;}
.hero, .hero * {color: #ffffff;}
.hero-titulo {font-size: 1.6rem; font-weight: 700; line-height: 1.25; margin: 0 0 .35rem 0;}
.hero-sub {font-size: .95rem; margin: 0; opacity: .95;}
.card {background: #f4fafb; border: 1px solid #cfe6ea; border-left: 5px solid #0e7c86;
       border-radius: 12px; padding: .9rem 1.2rem; margin: .6rem 0; line-height: 1.55;}
.card, .card * {color: #12303d;}
.card h4 {margin: 0 0 .4rem 0; font-size: 1.05rem;}
.card ul {margin: .3rem 0 0 0; padding-left: 1.2rem;}
.card li {margin-bottom: .35rem;}
.card .fuente {font-size: .85rem; color: #35606e;}
.card-aviso {background: #fff8e6; border-color: #f0d9a0; border-left-color: #c98a00;}
.card-aviso, .card-aviso * {color: #4a3500;}
.card-norma {background: #eef4fb; border-color: #cddcf0; border-left-color: #2f5f9e;}
.badge {display: inline-block; padding: .25rem .8rem; border-radius: 999px;
        font-weight: 700; font-size: 1.1rem; margin-left: .3rem;}
.card .badge-bajo  {background: #fde8e6; color: #8a1c1c;}
.card .badge-medio {background: #fff1cc; color: #6b4a00;}
.card .badge-alto  {background: #d9f3e5; color: #11543a;}
.barra-fila {display: flex; align-items: center; gap: .6rem; margin: .35rem 0;}
.barra-nombre {width: 4.5rem; font-size: .9rem;}
.barra-pista {flex: 1; background: #d5e8ec; border-radius: 8px; height: 12px;}
.barra-relleno {background: #0e7c86; height: 12px; border-radius: 8px;}
.barra-valor {width: 3rem; text-align: right; font-size: .9rem; font-weight: 600;}
</style>
"""

st.markdown(ESTILOS, unsafe_allow_html=True)
def tarjeta(contenido: str, clase: str = ""):
    st.markdown(f'<div class="card {clase}">{contenido}</div>', unsafe_allow_html=True)

def lista(items) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"

def barras_probabilidad(probs: dict) -> str:
    """Barras horizontales HTML con la probabilidad de cada nivel."""
    filas = ""
    for nivel in ["Bajo", "Medio", "Alto"]:
        if nivel in probs:
            pct = probs[nivel] * 100
            filas += (f'<div class="barra-fila"><span class="barra-nombre">{nivel}</span>'
                      f'<div class="barra-pista"><div class="barra-relleno" '
                      f'style="width:{pct:.0f}%"></div></div>'
                      f'<span class="barra-valor">{pct:.0f}%</span></div>')
    return filas

def respuesta_a_html(texto: str):
    """Convierte la respuesta del RAG (texto con viñetas) en HTML seguro."""
    intro, items = "", []
    for linea in (l for l in texto.split("\n") if l.strip()):
        if linea.startswith("- "):
            seguro = html.escape(linea[2:])
            seguro = re.sub(r"\*\((.+?)\)\*", r'<span class="fuente">(\1)</span>', seguro)
            items.append(seguro)
        else:
            intro = html.escape(linea)
    return intro, items


# ---- Carga única (cache) para que la app responda rápido ----
@st.cache_resource
def cargar_modelo():
    return entrenar_modelo()

@st.cache_resource
def cargar_rag():
    return RagSimple()

@st.cache_data
def cargar_auditoria():
    return auditar_sesgo("ciudad")


modelo, metricas = cargar_modelo()
rag = cargar_rag()

# ---- Encabezado ----
st.markdown(
    '<section class="hero">'
    '<h1 class="hero-titulo">🏪 Asistente de Orientación para Pequeños Comercios en Colombia</h1>'
    '<p class="hero-sub">Evaluación operativa con Machine Learning y consulta guiada '
    'en guías de apoyo (RAG) · Proyecto Final · Inteligencia Artificial 1 · '
    'Ingeniería de Software · Institución Universitaria de Colombia</p>'
    '</section>',
    unsafe_allow_html=True,
)
tarjeta("<b>Herramienta Académica de Orientación.</b> Usa Datos <b>sintéticos</b> de "
        "ejemplo y no reemplaza a un contador, abogado o asesor.", "card-aviso")

tab_ml, tab_rag, tab_etica = st.tabs(
    ["📊 Evaluación Operativa (ML)", "📚 Consulta Guiada (RAG)", "⚖️ Sesgo y Ley de IA"]
)

# =========================================================
# PESTAÑA 1: Modelo de Machine Learning
# =========================================================
with tab_ml:
    st.subheader("¿Qué tan organizado está tu negocio?")
    datos_ref = cargar_datos()

    col1, col2 = st.columns(2)
  
    with col1:
        tipo = st.selectbox("Tipo de Negocio", sorted(datos_ref["tipo_negocio"].unique()))
        ventas = st.number_input("Ventas Mensuales (millones de COP)", 1.0, 100.0, 15.0, 0.5)
        empleados = st.number_input("Número de Empleados", 1, 30, 2)
        antiguedad = st.number_input("Años de Funcionamiento", 1, 40, 3)
        margen = st.slider("Margen de Ganancia (%)", 1, 60, 15)
      
    with col2:
        st.write("¿Tu negocio cumple con lo siguiente?")
        registro = st.checkbox("Lleva Registro Contable")
        rut = st.checkbox("Tiene RUT y Matrícula Mercantil")
        digital = st.checkbox("Acepta Pagos Digitales")
        inventario = st.checkbox("Controla su Inventario")

    if st.button("Evaluar Mi Negocio", type="primary"):
        entrada = {
            "tipo_negocio": tipo, "ventas_mensuales_millones": ventas,
            "empleados": empleados, "antiguedad_anios": antiguedad,
            "registro_contable": int(registro), "rut_camara_comercio": int(rut),
            "pagos_digitales": int(digital), "control_inventario": int(inventario),
            "margen_ganancia_pct": margen,
        }
        etiqueta, probs = predecir(modelo, entrada)

        # Tarjeta de resultado: nivel estimado + probabilidades
        tarjeta(f'<h4>Nivel Operativo Estimado: '
                f'<span class="badge badge-{etiqueta.lower()}">{etiqueta}</span></h4>'
                f'<div>Probabilidad por nivel:</div>{barras_probabilidad(probs)}')

        faltantes = []
        if not registro:
            faltantes.append("¿Cómo llevo la contabilidad básica y el flujo de caja?")
        if not rut:
            faltantes.append("¿Cómo formalizo mi negocio con RUT y matrícula mercantil?")
        if not digital:
            faltantes.append("¿Qué debo saber para aceptar pagos digitales?")
        if not inventario:
            faltantes.append("¿Cómo controlo mi inventario?")
        if faltantes:
            tarjeta("<h4>Preguntas sugeridas para la pestaña de consulta guiada</h4>"
                    + lista(faltantes))

    with st.expander("¿Cómo funciona el Modelo?"):
        st.write(f"Modelo: Random Forest Pequeño (scikit-learn). "
                 f"Entrenado con {metricas['n_entrenamiento']} comercios y probado con "
                 f"{metricas['n_prueba']}. Exactitud en prueba: **{metricas['accuracy']:.0%}**.")
        st.write("Importancia de las variables:")
        st.bar_chart(metricas["importancias"])
        st.code(metricas["reporte"])
        st.caption("Con un dataset tan pequeño, la exactitud es solo una referencia.")

# =========================================================
# PESTAÑA 2: RAG
# =========================================================
with tab_rag:
    st.subheader("Pregunta a las Guías de Apoyo")
    tarjeta("La respuesta se construye <b>solo</b> con fragmentos de "
            "<code>data/guias_apoyo.md</code>. Puedes ver exactamente qué fragmentos "
            "se usaron.")

    pregunta = st.text_input("Tu pregunta",
                             placeholder="¿Cuándo debo renovar la matrícula mercantil?")
    k = st.slider("Fragmentos a recuperar", 1, 5, 3)

    if pregunta.strip():
        respuesta, fuentes = rag.responder(pregunta, k=k)
        intro, items = respuesta_a_html(respuesta)
        if fuentes:
            tarjeta(f"<h4>{intro}</h4>" + lista(items))
            st.write("**Fuentes recuperadas** (similitud de coseno, de 0 a 1):")
            for f in fuentes:
                with st.expander(f"{f['titulo']} · similitud {f['puntaje']:.2f}"):
                    st.write(f["texto"])
        else:
            tarjeta(intro, "card-aviso")  # el RAG no encontró información

# =========================================================
# PESTAÑA 3: Sesgo y regulación
# =========================================================
with tab_etica:
    st.subheader("Análisis de Sesgo")
    tarjeta("<h4>Posibles Fuentes de Sesgo en Este Proyecto</h4>" + lista([
        "<b>Datos sintéticos y pequeños (60 registros):</b> no representan a todos los "
        "comercios del país.",
        "<b>Variable <code>ciudad</code>:</b> no se usa para entrenar, pero puede "
        "correlacionarse con otras variables (sesgo por proxy).",
        "<b>Sesgo de formalidad:</b> el modelo asocia \"nivel alto\" con tener RUT, "
        "contabilidad y pagos digitales; un negocio informal pero bien administrado "
        "puede quedar mal calificado.",
        "<b>Sesgo del RAG:</b> solo responde lo que está en las guías; lo que no está, "
        "no existe para el sistema.",
    ]))
    st.write("**Auditoría por Ciudad** (exactitud con validación cruzada):")
    st.dataframe(cargar_auditoria())
    st.caption("Grupos con pocos comercios dan cifras muy inestables. Una exactitud "
               "distinta entre ciudades sugiere que el modelo no rinde igual para todos.")
    tarjeta("<h4>Mitigaciones aplicadas o propuestas</h4>" + lista([
        "Excluir la ciudad como variable de entrada.",
        "Mostrar probabilidades en lugar de una sentencia única.",
        "Mantener supervisión humana: la salida es una orientación, no una decisión.",
        "Ampliar el dataset con datos reales y representativos, previo cumplimiento legal.",
    ]))

    st.subheader("Marco Normativo y Ley de IA")
    tarjeta("<h4>Protección de datos personales (Colombia)</h4>" + lista([
        "<b>Ley 1581 de 2012</b> y sus decretos reglamentarios: régimen general de "
        "protección de datos personales (habeas data). La Superintendencia de Industria "
        "y Comercio (SIC) es la autoridad de control.",
        "Esta app <b>no recolecta ni almacena datos personales</b>: lo que el usuario "
        "digita se procesa en la sesión y no se guarda.",
    ]), "card-norma")
    tarjeta("<h4>Política y Regulación de IA (Colombia)</h4>" + lista([
        "<b>CONPES 4144 de 2025:</b> Política Nacional de Inteligencia Artificial "
        "(14 de febrero de 2025). Es un documento de política pública, no una ley "
        "sancionatoria.",
        "<b>Proyecto de Ley 043 de 2025 Senado / 324 de 2025 Cámara:</b> primera "
        "iniciativa de ley general de IA. Según la exposición de motivos de un proyecto "
        "posterior, fue archivado por no aprobarse en primer debate.",
        "<b>Nuevo proyecto de ley de IA (radicado en julio de 2026):</b> busca regular "
        "la IA de forma ética y responsable. Es solo un proyecto: <i>verifica su estado "
        "en la página del Congreso antes de la sustentación.</i>",
        "Según las fuentes consultadas, <b>no hay una ley general de IA vigente en "
        "Colombia</b>. Mientras tanto se aplican las normas existentes de protección de "
        "datos, consumidor y competencia.",
    ]), "card-norma")
    tarjeta("<h4>Referencia Internacional</h4>" + lista([
        "<b>Reglamento (UE) 2024/1689 (AI Act):</b> clasifica los sistemas de IA por "
        "nivel de riesgo y exige más controles a los de alto riesgo. Se usa aquí solo "
        "como referencia comparativa.",
    ]), "card-norma")
    tarjeta("<h4>Principios que Aplica este Proyecto</h4>" + lista([
        "<b>Transparencia:</b> se explica el modelo, sus métricas y sus límites.",
        "<b>Trazabilidad:</b> cada respuesta del RAG muestra los fragmentos y puntajes "
        "usados.",
        "<b>Supervisión humana:</b> la herramienta orienta, no decide.",
        "<b>Minimización de datos:</b> no se piden datos personales.",
    ]))
