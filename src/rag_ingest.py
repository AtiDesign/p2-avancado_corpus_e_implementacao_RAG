# Ingestão, limpeza, particionamento normativo e indexação vetorial local
import json
import re
from datetime import datetime
from pathlib import Path
import numpy as np
import requests
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus_referencia"
MANIFESTO_PATH = BASE_DIR / "data" / "corpus_manifesto.json"
INDICE_NPZ_PATH = BASE_DIR / "data" / "indice_rag.npz"
INDICE_META_PATH = BASE_DIR / "data" / "indice_rag_meta.json"
LOG_INGESTAO_PATH = BASE_DIR / "outputs" / "log_ingestao_rag.json"

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"

# Padrões de ruído institucional repetitivo em cabeçalhos e rodapés da UNESP
PADROES_RUIDO = [
    r"unesp\s*UNIVERSIDADE ESTADUAL PAULISTA\s*[“\"]?JÚLIO DE MESQUITA FILHO[”\"]?",
    r"Gabinete do Reitor\s*Rua Quirino de Andrade,.*",
    r"Tel\.\s*0\(xx\)11-5627-0519.*",
    r"Campus de Botucatu\s*Instituto de Biociências",
    r"Instituto de Biociências, UNESP, Campus de Botucatu.*",
]


def limpar_texto_pagina(texto: str) -> str:
    linhas_limpas = []
    for linha in texto.splitlines():
        linha_strip = linha.strip()
        if not linha_strip:
            continue
        if any(re.search(padrao, linha_strip, re.IGNORECASE) for padrao in PADROES_RUIDO):
            continue
        if linha_strip in {"Reitoria", "AAA", "stituto de Biociências"}:
            continue
        linhas_limpas.append(linha_strip)
    return "\n".join(linhas_limpas)


def extrair_texto_pdf(caminho_pdf: Path, doc_id: str) -> tuple[list[dict], list[str]]:
    reader = PdfReader(str(caminho_pdf))
    paginas = []
    remocoes = []
    em_secao_fora_escopo = False

    for num_pag, page in enumerate(reader.pages, start=1):
        bruto = page.extract_text() or ""
        limpo = limpar_texto_pagina(bruto)

        # Na Res. 22/2019, remove o Título III (Lato Sensu, Arts. 69 a 73) por estar fora do escopo Stricto Sensu
        if doc_id == "RES_UNESP_22_2019":
            if "TÍTULO III" in limpo and "LATO SENSU" in limpo:
                antes, _ = limpo.split("TÍTULO III", 1)
                limpo = antes.strip()
                em_secao_fora_escopo = True
                remocoes.append(f"Página {num_pag}: removido início do Título III (Pós-Graduação Lato Sensu).")
            elif em_secao_fora_escopo:
                if "TÍTULO IV" in limpo:
                    _, depois = limpo.split("TÍTULO IV", 1)
                    limpo = "TÍTULO IV" + depois
                    em_secao_fora_escopo = False
                    remocoes.append(f"Página {num_pag}: removidos Arts. 72-73 do Título III; retomado a partir do Título IV.")
                else:
                    remocoes.append(f"Página {num_pag}: página integralmente removida (Título III - Lato Sensu).")
                    continue

        if limpo.strip():
            paginas.append({"pagina": num_pag, "texto": limpo})

    return paginas, remocoes


def particionar_por_artigos(paginas: list[dict], doc_meta: dict) -> list[dict]:
    """
    Estratégia de particionamento normativo:
    - Unidade base: Artigo completo (caput + parágrafos + incisos), preservando Título e Capítulo.
    - Subdivisão com sobreposição: artigos muito longos (> 1.600 caracteres, ex.: Art. 13 com 26 incisos)
      são divididos em blocos de até 8 incisos com sobreposição de 1 inciso e repetição do caput.
    """
    texto_unificado = ""
    mapa_paginas = []
    for p in paginas:
        inicio = len(texto_unificado)
        texto_unificado += p["texto"] + "\n"
        mapa_paginas.append((inicio, len(texto_unificado), p["pagina"]))

    def localizar_pagina(pos: int) -> int:
        for ini, fim, pag in mapa_paginas:
            if ini <= pos < fim:
                return pag
        return mapa_paginas[-1][2] if mapa_paginas else 1

    # Detecta início de artigos: "Art. 1º", "Art. 10.", "Artigo 1º"
    padrao_artigo = re.compile(r"(?m)^(?=(?:Art\.|Artigo)\s*\d+[º°o\.]?)")
    matches = list(padrao_artigo.finditer(texto_unificado))

    chunks = []
    titulo_atual = "Disposições Iniciais"
    capitulo_atual = "Geral"

    # Preâmbulo antes do Art. 1º
    if matches and matches[0].start() > 0:
        preambulo = texto_unificado[: matches[0].start()].strip()
        if len(preambulo) >= 60:
            chunks.append({
                "chunk_id": f"{doc_meta['documento_id']}_PREAMBULO",
                "documento_id": doc_meta["documento_id"],
                "arquivo": doc_meta["arquivo"],
                "titulo_documento": doc_meta["titulo"],
                "vigencia": doc_meta["vigencia"],
                "secao": "Preâmbulo / Ementa",
                "artigo": "Preâmbulo",
                "pagina_inicio": 1,
                "pagina_fim": localizar_pagina(matches[0].start()),
                "texto": preambulo,
            })

    for idx, m in enumerate(matches):
        ini = m.start()
        fim = matches[idx + 1].start() if idx + 1 < len(matches) else len(texto_unificado)
        bloco = texto_unificado[ini:fim].strip()

        # Atualiza contexto hierárquico (Título / Capítulo) se aparecer no trecho anterior ou no final do bloco
        cab_titulo = re.findall(r"(?m)^(TÍTULO\s+[IVX]+[^\n]*)", bloco)
        cab_cap = re.findall(r"(?m)^(CAPÍTULO\s+[IVX]+[^\n]*)", bloco)

        # Limpa marcadores de Título/Capítulo que pertencem ao artigo seguinte
        linhas_bloco = []
        prox_titulo = titulo_atual
        prox_cap = capitulo_atual
        for linha in bloco.splitlines():
            if re.match(r"^TÍTULO\s+[IVX]+", linha):
                prox_titulo = linha.strip()
            elif re.match(r"^CAPÍTULO\s+[IVX]+", linha):
                prox_cap = linha.strip()
            else:
                linhas_bloco.append(linha)

        texto_artigo = "\n".join(linhas_bloco).strip()
        m_art = re.match(r"^((?:Art\.|Artigo)\s*\d+[º°o\.]?)", texto_artigo)
        nome_artigo = m_art.group(1).rstrip(".") if m_art else f"Trecho_{idx + 1}"

        pag_ini = localizar_pagina(ini)
        pag_fim = localizar_pagina(fim - 1)

        # Se artigo for longo (> 1600 chars), subdivide em grupos de incisos com sobreposição de 1 inciso
        if len(texto_artigo) > 1600:
            linhas = texto_artigo.splitlines()
            caput = linhas[0]
            itens = linhas[1:]
            passo = 8
            sobreposicao = 1
            parte = 1
            for i in range(0, len(itens), passo - sobreposicao):
                sub_itens = itens[i : i + passo]
                if not sub_itens:
                    break
                sub_texto = f"{caput}\n" + "\n".join(sub_itens)
                chunks.append({
                    "chunk_id": f"{doc_meta['documento_id']}_{nome_artigo.replace(' ', '_')}_P{parte}",
                    "documento_id": doc_meta["documento_id"],
                    "arquivo": doc_meta["arquivo"],
                    "titulo_documento": doc_meta["titulo"],
                    "vigencia": doc_meta["vigencia"],
                    "secao": f"{titulo_atual} | {capitulo_atual}",
                    "artigo": f"{nome_artigo} (Parte {parte})",
                    "pagina_inicio": pag_ini,
                    "pagina_fim": pag_fim,
                    "texto": sub_texto,
                })
                parte += 1
        else:
            chunks.append({
                "chunk_id": f"{doc_meta['documento_id']}_{nome_artigo.replace(' ', '_')}",
                "documento_id": doc_meta["documento_id"],
                "arquivo": doc_meta["arquivo"],
                "titulo_documento": doc_meta["titulo"],
                "vigencia": doc_meta["vigencia"],
                "secao": f"{titulo_atual} | {capitulo_atual}",
                "artigo": nome_artigo,
                "pagina_inicio": pag_ini,
                "pagina_fim": pag_fim,
                "texto": texto_artigo,
            })

        titulo_atual = prox_titulo
        capitulo_atual = prox_cap

    return chunks


def gerar_embedding(texto: str) -> np.ndarray:
    resp = requests.post(
        OLLAMA_EMBED_URL,
        json={"model": EMBED_MODEL, "prompt": texto},
        timeout=120,
    )
    resp.raise_for_status()
    vetor = np.array(resp.json()["embedding"], dtype=np.float32)
    norma = np.linalg.norm(vetor)
    return vetor / norma if norma > 0 else vetor


def executar_ingestao() -> None:
    manifesto = json.loads(MANIFESTO_PATH.read_text(encoding="utf-8"))
    todos_chunks = []
    relatorio_docs = []

    print("Iniciando preparação e ingestão do corpus UNESP...")
    for doc in manifesto["documentos"]:
        caminho_pdf = CORPUS_DIR / doc["arquivo"]
        if not caminho_pdf.exists():
            raise FileNotFoundError(f"Arquivo do manifesto não encontrado: {caminho_pdf}")

        paginas, remocoes = extrair_texto_pdf(caminho_pdf, doc["documento_id"])
        chunks_doc = particionar_por_artigos(paginas, doc)
        todos_chunks.extend(chunks_doc)

        relatorio_docs.append({
            "documento_id": doc["documento_id"],
            "arquivo": doc["arquivo"],
            "paginas_uteis": len(paginas),
            "remocoes_escopo": remocoes,
            "total_chunks": len(chunks_doc),
            "media_caracteres_chunk": round(
                sum(len(c["texto"]) for c in chunks_doc) / max(len(chunks_doc), 1), 1
            ),
        })
        print(f"  -> {doc['arquivo']}: {len(paginas)} pág. úteis | {len(chunks_doc)} chunks gerados.")

    print(f"\nGerando embeddings locais com '{EMBED_MODEL}' para {len(todos_chunks)} chunks...")
    vetores = []
    for c in todos_chunks:
        texto_para_embedding = (
            f"Documento: {c['titulo_documento']}\n"
            f"Seção: {c['secao']} | {c['artigo']}\n"
            f"{c['texto']}"
        )
        vetores.append(gerar_embedding(texto_para_embedding))

    matriz = np.vstack(vetores)
    np.savez_compressed(INDICE_NPZ_PATH, embeddings=matriz)
    INDICE_META_PATH.write_text(json.dumps(todos_chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    log_ingestao = {
        "data_ingestao": datetime.now().isoformat(timespec="seconds"),
        "modelo_embeddings": EMBED_MODEL,
        "dimensao_vetor": int(matriz.shape[1]),
        "metrica_similaridade": "similaridade_de_cosseno (vetores normalizados L2)",
        "estrategia_particionamento": {
            "unidade": "Artigo normativo completo (caput + parágrafos + incisos)",
            "preservacao_hierarquia": "Prefixo com Título, Capítulo e identificação do Artigo",
            "sobreposicao": "Subdivisão de artigos > 1600 caracteres em blocos de 8 incisos com sobreposição de 1 inciso + repetição do caput",
        },
        "total_chunks_indexados": len(todos_chunks),
        "documentos_processados": relatorio_docs,
    }
    LOG_INGESTAO_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_INGESTAO_PATH.write_text(json.dumps(log_ingestao, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nÍndice salvo em: {INDICE_NPZ_PATH} (shape={matriz.shape})")
    print(f"Log de ingestão salvo em: {LOG_INGESTAO_PATH}")


if __name__ == "__main__":
    executar_ingestao()