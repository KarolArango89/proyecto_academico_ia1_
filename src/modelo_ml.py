"""
modelo_ml.py
------------
Modelo de Machine Learning supervisado (clasificación) que estima el
NIVEL OPERATIVO de un pequeño comercio colombiano: Bajo, Medio o Alto.

Modelo elegido: RandomForestClassifier pequeño (árboles poco profundos).
Es rápido, no necesita escalar datos y permite explicar qué variables pesan más.

IMPORTANTE (sesgo): la columna 'ciudad' NO se usa para entrenar.
Solo se usa después, para auditar si el modelo rinde distinto por ciudad.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Ruta del dataset, relativa a este archivo (funciona local y desplegado)
RUTA_DATOS = Path(__file__).resolve().parent.parent / "data" / "comercios_co.csv"

# Variables de entrada del modelo
COL_CATEGORICA = ["tipo_negocio"]
COL_NUMERICAS = [
    "ventas_mensuales_millones", "empleados", "antiguedad_anios",
    "registro_contable", "rut_camara_comercio", "pagos_digitales",
    "control_inventario", "margen_ganancia_pct",
]
FEATURES = COL_CATEGORICA + COL_NUMERICAS
OBJETIVO = "nivel_operativo"


def cargar_datos() -> pd.DataFrame:
    """Lee el CSV con los comercios de ejemplo."""
    return pd.read_csv(RUTA_DATOS)


def _crear_pipeline() -> Pipeline:
    """Pipeline = preprocesamiento (one-hot del tipo de negocio) + clasificador."""
    preprocesador = ColumnTransformer(
        [("tipo", OneHotEncoder(handle_unknown="ignore"), COL_CATEGORICA)],
        remainder="passthrough",  # las columnas numéricas pasan sin cambios
    )
    clasificador = RandomForestClassifier(
        n_estimators=100, max_depth=4, random_state=42
    )
    return Pipeline([("prep", preprocesador), ("clf", clasificador)])


def entrenar_modelo():
    """
    Entrena y evalúa el modelo.
    Devuelve: (modelo_entrenado, metricas)
    """
    df = cargar_datos()
    X, y = df[FEATURES], df[OBJETIVO]

    # 75 % entrenamiento / 25 % prueba, manteniendo la proporción de clases
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # 1) Evaluación simple con el conjunto de prueba
    modelo_eval = _crear_pipeline().fit(X_tr, y_tr)
    pred = modelo_eval.predict(X_te)
    metricas = {
        "accuracy": accuracy_score(y_te, pred),
        "reporte": classification_report(y_te, pred, zero_division=0),
        "n_entrenamiento": len(X_tr),
        "n_prueba": len(X_te),
    }

    # 2) Modelo final: se reentrena con TODOS los datos para usarlo en la app
    modelo = _crear_pipeline().fit(X, y)

    # Importancia de variables (qué tanto pesa cada una en la decisión)
    nombres = modelo.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(modelo.named_steps["clf"].feature_importances_, index=nombres)
    imp.index = [n.replace("remainder__", "").replace("tipo__", "") for n in imp.index]
    metricas["importancias"] = imp.sort_values(ascending=False)
    return modelo, metricas


def predecir(modelo, datos: dict):
    """
    Predicción en tiempo real para un comercio.
    datos: diccionario con las claves de FEATURES.
    Devuelve: (etiqueta, {clase: probabilidad})
    """
    fila = pd.DataFrame([datos])[FEATURES]
    etiqueta = modelo.predict(fila)[0]
    probs = modelo.predict_proba(fila)[0]
    return str(etiqueta), {c: float(p) for c, p in zip(modelo.classes_, probs)}


def auditar_sesgo(columna: str = "ciudad") -> pd.DataFrame:
    """
    Auditoría de sesgo sencilla: exactitud del modelo por grupo (p. ej. ciudad).
    Usa validación cruzada para que cada comercio se prediga sin haber sido
    visto en el entrenamiento. Con pocos datos por grupo, los resultados son
    solo indicativos.
    """
    df = cargar_datos()
    pred = cross_val_predict(_crear_pipeline(), df[FEATURES], df[OBJETIVO], cv=5)
    df["acierto"] = (pred == df[OBJETIVO]).astype(int)
    tabla = df.groupby(columna).agg(
        comercios=("acierto", "size"), exactitud=("acierto", "mean")
    )
    tabla["exactitud"] = tabla["exactitud"].round(2)
    return tabla.sort_values("exactitud")


if __name__ == "__main__":
    # Prueba rápida desde terminal: python src/modelo_ml.py
    modelo, m = entrenar_modelo()
    print(f"Exactitud en prueba: {m['accuracy']:.2f}")
    print(m["reporte"])
    print(m["importancias"].head(5))
    ejemplo = {
        "tipo_negocio": "panadería", "ventas_mensuales_millones": 20,
        "empleados": 3, "antiguedad_anios": 4, "registro_contable": 1,
        "rut_camara_comercio": 1, "pagos_digitales": 1,
        "control_inventario": 0, "margen_ganancia_pct": 18,
    }
    print(predecir(modelo, ejemplo))
