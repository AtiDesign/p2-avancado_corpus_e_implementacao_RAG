# Recuperação semântica auditável com filtro de relevância e composição de contexto
import json
from pathlib import Path
import numpy as np
from rag_ingest import INDICE_META_PATH, INDICE_NPZ_PATH, gerar_embedding


class RecuperadorRAG:
    def __init__(self):
        if not INDICE_NPZ_PATH.exists() or not INDICE_META_PATH.exists():
            raise FileNotFoundError(
                "Índice RAG não encontrado. Execute primeiro: python src/rag_ingest.py"
            )
        dados = np.load(INDICE_NPZ_PATH)
        self.embeddings: np.ndarray = dados["embeddings"]
        self.metadados: list[dict] = json.loads(INDICE_META_PATH.read_text(encoding="utf-8"))

    def recuperar(self, pergunta: str, top_k: int = 4, limiar_similaridade: float = 0.45) -> dict:
        """
        Recupera os top_k trechos mais similares por cosseno, descarta os que ficarem
        abaixo do limiar_similaridade e retorna diagnóstico completo para auditoria.
        """
        vetor_q = gerar_embedding(pergunta)
        scores = self.embeddings @ vetor_q  # Produto escalar de vetores L2 = similaridade de cosseno

        indices_ordenados = np.argsort(scores)[::-1]
        candidatos_top = indices_ordenados[:top_k]

        selecionados = []
        descartados = []

        for rank, idx in enumerate(candidatos_top, start=1):
            score = float(scores[idx])
            meta = self.metadados[int(idx)]
            registro = {
                "rank": rank,
                "chunk_id": meta["chunk_id"],
                "documento_id": meta["documento_id"],
                "arquivo": meta["arquivo"],
                "titulo_documento": meta["titulo_documento"],
                "secao": meta["secao"],
                "artigo": meta["artigo"],
                "paginas": f"p. {meta['pagina_inicio']}-{meta['pagina_fim']}"
                if meta["pagina_inicio"] != meta["pagina_fim"]
                else f"p. {meta['pagina_inicio']}",
                "similaridade_cosseno": round(score, 4),
                "texto": meta["texto"],
            }
            if score >= limiar_similaridade:
                selecionados.append(registro)
            else:
                descartados.append(registro)

        return {
            "top_k_solicitado": top_k,
            "limiar_similaridade": limiar_similaridade,
            "total_selecionados": len(selecionados),
            "trechos_selecionados": selecionados,
            "trechos_descartados_baixo_score": descartados,
        }

    @staticmethod
    def compor_contexto(trechos_selecionados: list[dict]) -> tuple[str, list[str]]:
        """
        Monta o bloco de contexto enviado ao LLM e a lista padronizada de fontes citáveis.
        """
        if not trechos_selecionados:
            return "", []

        blocos = []
        fontes = []
        for i, t in enumerate(trechos_selecionados, start=1):
            ref_fonte = f"[{i}] {t['titulo_documento']} — {t['artigo']} ({t['arquivo']}, {t['paginas']})"
            fontes.append(ref_fonte)
            blocos.append(
                f"--- TRECHO {i} (Similaridade: {t['similaridade_cosseno']}) ---\n"
                f"Fonte: {t['titulo_documento']} | {t['artigo']} ({t['paginas']})\n"
                f"Seção: {t['secao']}\n"
                f"Conteúdo:\n{t['texto']}"
            )
        return "\n\n".join(blocos), fontes