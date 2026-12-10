"""
rag_simple.py
-------------
RAG (Retrieval-Augmented Generation) simple y transparente, SIN APIs externas.

Pasos:
  1. Cargar la guía y dividirla en fragmentos (uno por sección '## ').
  2. Convertir fragmentos y pregunta a vectores TF-IDF.
  3. Recuperar los fragmentos más parecidos (similitud de coseno).
  4. Generar la respuesta SOLO con las frases más relevantes de esos
     fragmentos (generación extractiva) y citar las fuentes.

Si ningún fragmento es suficientemente parecido, el sistema lo dice
en lugar de inventar una respuesta.
"""

import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RUTA_GUIAS = Path(__file__).resolve().parent.parent / "data" / "guias_apoyo.md"

# Palabras muy comunes que no aportan significado a la búsqueda
STOPWORDS_ES = [
    "a", "al", "algo", "ante", "como", "con", "cual", "cuando", "de", "del", "debe",
    "deben", "desde", "donde", "el", "ella", "en", "entre", "es", "esta", "este",
    "esto", "la", "las", "le", "lo", "los", "me", "mi", "mis", "muy", "no", "nos",
    "o", "para", "pero", "por", "que", "qué", "se", "si", "sin", "sobre", "su",
    "sus", "tambien", "te", "tu", "tus", "un", "una", "uno", "unos", "y", "ya",
    "hay", "puedo", "puede", "hacer", "tengo", "tiene", "son", "ser", "cada",
]


class RagSimple:
    def __init__(self, ruta: Path = RUTA_GUIAS):
        texto = Path(ruta).read_text(encoding="utf-8")
        self.fragmentos = self._dividir(texto)
        # strip_accents unifica "matrícula" y "matricula"; ngram (1,2) captura frases cortas
        self.vectorizador = TfidfVectorizer(
            stop_words=STOPWORDS_ES, strip_accents="unicode",
            lowercase=True, ngram_range=(1, 2), sublinear_tf=True,
        )
        self.matriz = self.vectorizador.fit_transform(
            [f"{f['titulo']}. {f['texto']}" for f in self.fragmentos]
        )

    @staticmethod
    def _dividir(texto: str):
        """Un fragmento por sección '## Título' del archivo Markdown."""
        fragmentos = []
        for bloque in re.split(r"\n## ", texto)[1:]:
            titulo, _, cuerpo = bloque.partition("\n")
            fragmentos.append({"titulo": titulo.strip(), "texto": cuerpo.strip()})
        return fragmentos

    def recuperar(self, pregunta: str, k: int = 3, umbral: float = 0.05):
        """Devuelve hasta k fragmentos con su puntaje de similitud de coseno."""
        vec = self.vectorizador.transform([pregunta])
        puntajes = cosine_similarity(vec, self.matriz)[0]
        orden = puntajes.argsort()[::-1][:k]
        return [
            {**self.fragmentos[i], "puntaje": float(puntajes[i])}
            for i in orden if puntajes[i] >= umbral
        ]

    def responder(self, pregunta: str, k: int = 3, max_frases: int = 4):
        """
        Respuesta fundamentada: elige las frases más parecidas a la pregunta
        dentro de los fragmentos recuperados.
        Devuelve: (texto_respuesta, lista_de_fragmentos_fuente)
        """
        fuentes = self.recuperar(pregunta, k)
        if not fuentes:
            return ("No encontré información sobre eso en las guías disponibles. "
                    "Intenta reformular la pregunta o consulta a un asesor.", [])

        # Separar en frases todos los fragmentos recuperados
        frases = []
        for f in fuentes:
            for frase in re.split(r"(?<=[.!?])\s+", f["texto"]):
                if len(frase) > 20:
                    frases.append((frase.strip(), f["titulo"]))

        # Puntuar cada frase contra la pregunta y quedarse con las mejores
        vec_p = self.vectorizador.transform([pregunta])
        vec_f = self.vectorizador.transform([fr for fr, _ in frases])
        puntajes = cosine_similarity(vec_p, vec_f)[0]
        mejores = sorted(
            sorted(range(len(frases)), key=lambda i: -puntajes[i])[:max_frases]
        )  # se reordenan para conservar el orden original del texto

        lineas = [f"- {frases[i][0]} *(fuente: {frases[i][1]})*" for i in mejores]
        respuesta = "Según las guías de apoyo:\n\n" + "\n".join(lineas)
        return respuesta, fuentes


if __name__ == "__main__":
    # Prueba rápida desde terminal: python src/rag_simple.py
    rag = RagSimple()
    texto, fuentes = rag.responder("¿Cuándo debo renovar la matrícula mercantil?")
    print(texto)
    print([(f["titulo"], round(f["puntaje"], 2)) for f in fuentes])
