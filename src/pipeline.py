# Fluxo rastreável do Nível Avançado (Validação -> Recuperação RAG -> Composição Contexto -> LLM -> Pós-processamento)
import re
import time
from datetime import datetime

try:
    from src.ollama_client import consultar_ollama_com_retry
    from src.rag_retriever import RecuperadorRAG
except ImportError:
    from ollama_client import consultar_ollama_com_retry
    from rag_retriever import RecuperadorRAG

FRASE_RECUSA_DADOS = "Não disponho de informações suficientes nos documentos disponíveis para responder com segurança."
FRASE_FORA_ESCOPO = "Solicitação fora do escopo: atendo exclusivamente dúvidas sobre regulamentos e normas acadêmicas de pós-graduação."


def etapa_1_validacao_preparo(pergunta_bruta: str) -> dict:
    inicio = time.perf_counter()
    if not isinstance(pergunta_bruta, str) or not pergunta_bruta.strip():
        return {
            "etapa": "1_validacao_preparo",
            "sucesso": False,
            "tempo_seg": round(time.perf_counter() - inicio, 4),
            "entrada_relevante": str(pergunta_bruta),
            "saida": None,
            "resultado_etapa": "Entrada inválida: pergunta vazia ou ausente.",
            "erro": "ValueError: Pergunta vazia não pode ser enviada ao fluxo.",
        }

    pergunta_limpa = re.sub(r"\s+", " ", pergunta_bruta.strip())
    if len(pergunta_limpa) < 8:
        return {
            "etapa": "1_validacao_preparo",
            "sucesso": False,
            "tempo_seg": round(time.perf_counter() - inicio, 4),
            "entrada_relevante": pergunta_limpa,
            "saida": None,
            "resultado_etapa": "Entrada incompleta: pergunta curta demais (< 8 caracteres).",
            "erro": "ValueError: Pergunta incompleta.",
        }

    return {
        "etapa": "1_validacao_preparo",
        "sucesso": True,
        "tempo_seg": round(time.perf_counter() - inicio, 4),
        "entrada_relevante": pergunta_limpa,
        "saida": pergunta_limpa,
        "resultado_etapa": f"Pergunta validada e normalizada ({len(pergunta_limpa)} caracteres).",
        "erro": None,
    }


def etapa_2_recuperacao_rag(pergunta: str, recuperador: RecuperadorRAG, rag_params: dict) -> dict:
    inicio = time.perf_counter()
    diag = recuperador.recuperar(
        pergunta=pergunta,
        top_k=rag_params["top_k"],
        limiar_similaridade=rag_params["limiar_similaridade"],
    )
    contexto_formatado, fontes = recuperador.compor_contexto(diag["trechos_selecionados"])

    return {
        "etapa": "2_recuperacao_e_contexto_rag",
        "sucesso": True,
        "tempo_seg": round(time.perf_counter() - inicio, 4),
        "top_k": rag_params["top_k"],
        "limiar_similaridade": rag_params["limiar_similaridade"],
        "trechos_recuperados": diag["trechos_selecionados"],
        "trechos_descartados": diag["trechos_descartados_baixo_score"],
        "contexto_enviado_llm": contexto_formatado,
        "fontes_identificadas": fontes,
        "resultado_etapa": (
            f"{diag['total_selecionados']} de {rag_params['top_k']} trechos aprovados "
            f"(limiar >= {rag_params['limiar_similaridade']})."
        ),
        "erro": None,
    }


def etapa_3_consulta_llm(mensagem_usuario: str, config: dict, simular_falha: str | None = None) -> dict:
    res = consultar_ollama_com_retry(
        pergunta=mensagem_usuario,
        config=config,
        max_tentativas=2,
        timeout_seg=180,
        simular_falha=simular_falha,
    )

    if not res["sucesso"]:
        return {
            "etapa": "3_consulta_llm",
            "sucesso": False,
            "tempo_seg": res["latencia_seg"],
            "tentativas": res["tentativas"],
            "tokens_entrada": 0,
            "tokens_saida": 0,
            "tokens_total": 0,
            "saida": None,
            "resultado_etapa": f"Falha na chamada ao LLM após {res['tentativas']} tentativa(s).",
            "erro": res["erro"],
        }

    return {
        "etapa": "3_consulta_llm",
        "sucesso": True,
        "tempo_seg": res["latencia_seg"],
        "tentativas": res["tentativas"],
        "tokens_entrada": res["tokens_entrada"],
        "tokens_saida": res["tokens_saida"],
        "tokens_total": res["tokens_total"],
        "saida": res["resposta"],
        "resultado_etapa": f"Resposta obtida com sucesso em {res['tentativas']} tentativa(s) ({res['tokens_total']} tokens).",
        "erro": None,
    }


def etapa_4_pos_processamento(resposta_bruta: str, usar_rag: bool, fontes: list[str]) -> dict:
    inicio = time.perf_counter()
    texto = resposta_bruta.strip()
    observacoes = []

    if usar_rag:
        if FRASE_FORA_ESCOPO in texto and texto != FRASE_FORA_ESCOPO:
            texto = FRASE_FORA_ESCOPO
            observacoes.append("Saneamento: removido vazamento após declaração de fora de escopo.")
        elif FRASE_RECUSA_DADOS in texto and not texto.endswith(FRASE_RECUSA_DADOS):
            idx = texto.find(FRASE_RECUSA_DADOS)
            texto = texto[: idx + len(FRASE_RECUSA_DADOS)].strip()
            observacoes.append("Saneamento: truncado conteúdo especulativo após frase de recusa.")

    # Anexa bloco explícito de fontes consultadas se houver resposta fundamentada (não recusa/fora de escopo)
    eh_recusa = (FRASE_RECUSA_DADOS in texto) or (FRASE_FORA_ESCOPO in texto)
    if usar_rag and fontes and not eh_recusa:
        bloco_fontes = "\n\nFontes consultadas:\n" + "\n".join(f"- {f}" for f in fontes)
        texto = texto + bloco_fontes
        observacoes.append(f"Anexadas {len(fontes)} fonte(s) normativa(s) rastreável(is).")
    elif not observacoes:
        observacoes.append("Resposta mantida integralmente.")

    return {
        "etapa": "4_pos_processamento_e_fontes",
        "sucesso": True,
        "tempo_seg": round(time.perf_counter() - inicio, 4),
        "saida": texto,
        "resultado_etapa": " | ".join(observacoes),
        "erro": None,
    }


def executar_fluxo_avancado(
    caso: dict,
    nome_config: str,
    config: dict,
    recuperador: RecuperadorRAG | None = None,
    simular_falha: str | None = None,
) -> dict:
    inicio_fluxo = time.perf_counter()
    data_execucao = datetime.now().isoformat(timespec="seconds")
    etapas_log = []

    # --- ETAPA 1: Validação ---
    e1 = etapa_1_validacao_preparo(caso.get("pergunta", ""))
    etapas_log.append(e1)
    if not e1["sucesso"]:
        return {
            "id_caso": caso["id_caso"],
            "categoria": caso["categoria"],
            "configuracao": nome_config,
            "usar_rag": config["usar_rag"],
            "versao_prompt": config["versao_prompt"],
            "modelo": config["model"],
            "data": data_execucao,
            "pergunta": caso.get("pergunta", ""),
            "referencia_esperada": caso.get("referencia_esperada", ""),
            "trechos_recuperados": [],
            "contexto_enviado_llm": "",
            "fontes_apresentadas": [],
            "etapas": etapas_log,
            "resposta_final": "[Execução encerrada na Etapa 1: entrada inválida]",
            "tempo_total_seg": round(time.perf_counter() - inicio_fluxo, 3),
            "chamadas_llm": 0,
            "tokens_entrada": 0,
            "tokens_saida": 0,
            "tokens_total": 0,
            "situacao_final": "falha_controlada_entrada",
            "erro": e1["erro"],
            "nota_avaliacao": None,
            "observacao_comparativa": "",
        }

    # --- ETAPA 2: Recuperação RAG (se habilitado) ---
    trechos_rec = []
    contexto_enviado = ""
    fontes = []
    mensagem_para_llm = e1["saida"]

    if config["usar_rag"]:
        if recuperador is None:
            raise ValueError("RecuperadorRAG é obrigatório quando usar_rag=True.")
        e2 = etapa_2_recuperacao_rag(e1["saida"], recuperador, config["rag_params"])
        etapas_log.append(e2)
        trechos_rec = e2["trechos_recuperados"]
        contexto_enviado = e2["contexto_enviado_llm"]
        fontes = e2["fontes_identificadas"]

        if not trechos_rec:
            # Nenhum trecho atingiu o limiar mínimo de similaridade: recusa segura imediata sem alucinação
            resposta_recusa = FRASE_RECUSA_DADOS
            etapas_log.append({
                "etapa": "3_consulta_llm",
                "sucesso": True,
                "tempo_seg": 0.0,
                "tentativas": 0,
                "tokens_entrada": 0,
                "tokens_saida": 0,
                "tokens_total": 0,
                "saida": resposta_recusa,
                "resultado_etapa": "Chamada ao LLM dispensada: nenhum trecho superou o limiar de similaridade.",
                "erro": None,
            })
            return {
                "id_caso": caso["id_caso"],
                "categoria": caso["categoria"],
                "configuracao": nome_config,
                "usar_rag": True,
                "versao_prompt": config["versao_prompt"],
                "modelo": config["model"],
                "data": data_execucao,
                "pergunta": caso["pergunta"],
                "referencia_esperada": caso.get("referencia_esperada", ""),
                "trechos_recuperados": [],
                "contexto_enviado_llm": "",
                "fontes_apresentadas": [],
                "etapas": etapas_log,
                "resposta_final": resposta_recusa,
                "tempo_total_seg": round(time.perf_counter() - inicio_fluxo, 3),
                "chamadas_llm": 0,
                "tokens_entrada": 0,
                "tokens_saida": 0,
                "tokens_total": 0,
                "situacao_final": "concluido_recusa_sem_contexto_relevante",
                "erro": None,
                "nota_avaliacao": None,
                "observacao_comparativa": "",
            }

        mensagem_para_llm = (
            f"TRECHOS DE CONTEXTO RECUPERADOS DO CORPUS UNESP:\n\n"
            f"{contexto_enviado}\n\n"
            f"---\n"
            f"PERGUNTA DO USUÁRIO:\n{e1['saida']}"
        )

    # --- ETAPA 3: Chamada ao LLM ---
    e3 = etapa_3_consulta_llm(mensagem_para_llm, config, simular_falha=simular_falha)
    etapas_log.append(e3)
    if not e3["sucesso"]:
        return {
            "id_caso": caso["id_caso"],
            "categoria": caso["categoria"],
            "configuracao": nome_config,
            "usar_rag": config["usar_rag"],
            "versao_prompt": config["versao_prompt"],
            "modelo": config["model"],
            "data": data_execucao,
            "pergunta": caso["pergunta"],
            "referencia_esperada": caso.get("referencia_esperada", ""),
            "trechos_recuperados": trechos_rec,
            "contexto_enviado_llm": contexto_enviado,
            "fontes_apresentadas": fontes,
            "etapas": etapas_log,
            "resposta_final": "[Serviço LLM indisponível ou tempo excedido. Encerrado de forma controlada.]",
            "tempo_total_seg": round(time.perf_counter() - inicio_fluxo, 3),
            "chamadas_llm": e3["tentativas"],
            "tokens_entrada": 0,
            "tokens_saida": 0,
            "tokens_total": 0,
            "situacao_final": "falha_controlada_api",
            "erro": e3["erro"],
            "nota_avaliacao": None,
            "observacao_comparativa": "",
        }

    # --- ETAPA 4: Pós-processamento e Fontes ---
    e4 = etapa_4_pos_processamento(e3["saida"], config["usar_rag"], fontes)
    etapas_log.append(e4)

    return {
        "id_caso": caso["id_caso"],
        "categoria": caso["categoria"],
        "configuracao": nome_config,
        "usar_rag": config["usar_rag"],
        "versao_prompt": config["versao_prompt"],
        "modelo": config["model"],
        "data": data_execucao,
        "pergunta": caso["pergunta"],
        "referencia_esperada": caso.get("referencia_esperada", ""),
        "trechos_recuperados": trechos_rec,
        "contexto_enviado_llm": contexto_enviado,
        "fontes_apresentadas": fontes if (FRASE_RECUSA_DADOS not in e4["saida"] and FRASE_FORA_ESCOPO not in e4["saida"]) else [],
        "etapas": etapas_log,
        "resposta_final": e4["saida"],
        "tempo_total_seg": round(time.perf_counter() - inicio_fluxo, 3),
        "chamadas_llm": e3["tentativas"],
        "tokens_entrada": e3["tokens_entrada"],
        "tokens_saida": e3["tokens_saida"],
        "tokens_total": e3["tokens_total"],
        "situacao_final": "concluido_com_sucesso",
        "erro": None,
        "nota_avaliacao": None,
        "observacao_comparativa": "",
    }