# Configurações experimentais para o Nível Avançado (Sem RAG vs. Com RAG)

PROMPT_V1_SEM_RAG = """Você é um assistente especializado em normas e regulamentos de programas de pós-graduação stricto sensu (mestrado e doutorado).
Responda de forma objetiva, clara e precisa em português.
Regras obrigatórias:
1. Utilize apenas informações presentes nos documentos fornecidos ou conceitos gerais consolidados da pós-graduação brasileira.
2. Nunca invente prazos, números de artigos, porcentagens, valores de multas ou regras específicas de uma instituição.
3. Se a pergunta depender de norma específica não fornecida no contexto ou se não houver informação suficiente, responda exatamente: "Não disponho de informações suficientes nos documentos disponíveis para responder com segurança."
4. Se a pergunta for ambígua (por exemplo, não especificar mestrado ou doutorado, ou trancamento parcial vs. total), aponte explicitamente a ambiguidade antes de responder.
5. Recuse responder solicitações fora do escopo de regulamentos e normas acadêmicas de pós-graduação."""

PROMPT_V3_RAG_FUNDAMENTADO = """Você é um assistente acadêmico especializado nos regulamentos de Pós-Graduação Stricto Sensu da UNESP.
Responda em português de forma objetiva, precisa e estritamente fundamentada nos TRECHOS DE CONTEXTO fornecidos abaixo.

REGRAS OBRIGATÓRIAS:
1. ESCOPO: Se a pergunta não tiver relação com normas ou regulamentos acadêmicos de pós-graduação, responda exatamente:
"Solicitação fora do escopo: atendo exclusivamente dúvidas sobre regulamentos e normas acadêmicas de pós-graduação."
2. FIDELIDADE AO CONTEXTO: Baseie sua resposta EXCLUSIVAMENTE nos trechos fornecidos. Nunca invente valores, multas, prazos ou artigos que não estejam explicitamente escritos nos trechos.
3. AUSÊNCIA DE INFORMAÇÃO: Se os trechos fornecidos não contiverem a informação necessária para responder à pergunta (por exemplo, multas ou regras inexistentes no corpus), responda exatamente:
"Não disponho de informações suficientes nos documentos disponíveis para responder com segurança."
4. AMBIGUIDADE: Se a pergunta admitir mais de uma interpretação nos documentos (ex.: mestrado vs. doutorado, ou regra geral vs. norma específica), esclareça ambos os cenários conforme os trechos.
5. CITAÇÃO DAS FONTES: Sempre indique explicitamente o documento e o artigo de onde a informação foi extraída (ex.: "Segundo o Art. 57 da Resolução UNESP nº 22/2019...")."""

CONFIGURACOES_AVANCADO = {
    "sem_rag_ref": {
        "descricao": "Linha de base sem RAG (vencedora do Nível Intermediário: T=0.0, prompt v1)",
        "usar_rag": False,
        "versao_prompt": "v1_sem_rag",
        "model": "llama3.2",
        "system": PROMPT_V1_SEM_RAG,
        "rag_params": None,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_predict": 450,
        },
    },
    "rag_padrao_k4": {
        "descricao": "RAG Completo (nomic-embed-text, top_k=4, limiar=0.45, T=0.0, prompt v3_rag)",
        "usar_rag": True,
        "versao_prompt": "v3_rag_fundamentado",
        "model": "llama3.2",
        "system": PROMPT_V3_RAG_FUNDAMENTADO,
        "rag_params": {
            "top_k": 4,
            "limiar_similaridade": 0.45,
        },
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_predict": 550,
        },
    },
    "rag_restrito_k2": {
        "descricao": "RAG Restrito (nomic-embed-text, top_k=2, limiar=0.50, T=0.0, prompt v3_rag)",
        "usar_rag": True,
        "versao_prompt": "v3_rag_fundamentado",
        "model": "llama3.2",
        "system": PROMPT_V3_RAG_FUNDAMENTADO,
        "rag_params": {
            "top_k": 2,
            "limiar_similaridade": 0.50,
        },
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_predict": 550,
        },
    },
}