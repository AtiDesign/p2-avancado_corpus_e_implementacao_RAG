# p2-avancado_corpus_e_implementacao_RAG
Nível Avançado — RAG e recomendação fundamentada

# Sistema de Apoio à Consulta de Regulamentos de Pós-Graduação via LLM e RAG

Assistente acadêmico desenvolvido para apoiar discentes, docentes e secretarias na consulta e interpretação fundamentada de normas de Pós-Graduação *Stricto Sensu* (Mestrado e Doutorado) com base nos documentos normativos oficiais da **UNESP**, executado 100% localmente via **Ollama**.

## Status do Desenvolvimento
- [x] **Nível Básico (`p2-basico`):** Protótipo inicial com conjunto de 8 casos de teste, comparação de temperatura (`0.7` vs `0.0`) e análise inicial de alucinações e recusas.
- [x] **Nível Intermediário (`p2-intermediario`):** Fluxo rastreável em 3 etapas, tratamento controlado de falhas (*retry* limitado e validação de entrada), ampliação para 10 casos de teste, comparação sistemática de 3 configurações e auditoria normativa na etapa de pós-processamento.
- [x] **Nível Avançado (`p2-avancado`):** Base de conhecimento auditada (3 documentos normativos públicos da UNESP), particionamento estruturado por artigo, indexação vetorial local (`nomic-embed-text` + `numpy`), recuperação semântica por similaridade de cosseno com limiar de relevância, citação explícita de fontes e avaliação comparativa (**Sem RAG vs. Com RAG `k=4` vs. Com RAG `k=2`**).

---

## Corpus de Referência (`data/corpus_referencia/`)

A base de conhecimento contém exclusivamente documentos normativos públicos e oficiais da UNESP, documentados formalmente em `data/corpus_manifesto.json`:

1. **`regimento_geral_pos.pdf`**: Resolução UNESP nº 22, de 13 de março de 2019 — *Regimento Geral da Pós-Graduação da Unesp* (removido o Título III — Arts. 69 a 73 referentes ao *Lato Sensu* na pré-ingestão por estarem fora do escopo *Stricto Sensu*).
2. **`normas_complementares_pos.pdf`**: Instrução Normativa nº 01/2019 STPG/IBB/UNESP — *Matrículas de Alunos Especiais* (norma complementar operacional).
3. **`portaria-unesp-110_2026-licencas-docente.pdf`**: Portaria UNESP nº 110, de 8 de setembro de 2026 — *Concessão de licenças maternidade, paternidade e adoção na Pós-Graduação Stricto Sensu* (complementa e atualiza o Art. 52 da Resolução UNESP nº 22/2019).

---

## Estrutura do Projeto

```text
.
├── data/
│   ├── corpus_referencia/
│   │   ├── regimento_geral_pos.pdf
│   │   ├── normas_complementares_pos.pdf
│   │   └── portaria-unesp-110_2026-licencas-docente.pdf
│   ├── casos_teste.json                    # 10 casos de teste padronizados (Q01 a Q10)
│   ├── corpus_manifesto.json               # Governança, vigência, escopo e hierarquia normativa
│   ├── indice_rag.npz                      # Matriz local de embeddings normalizados L2 (numpy)
│   └── indice_rag_meta.json                # Metadados e texto de cada chunk indexado
├── outputs/
│   ├── execucoes_intermediario.json        # Histórico rastreável do Nível Intermediário
│   ├── tabela_comparativa_interm.csv       # Resultados consolidados do Nível Intermediário
│   ├── log_ingestao_rag.json               # Auditoria da preparação, limpeza e chunking do corpus
│   ├── execucoes_avancado.json             # Logs completos (trechos, contexto, fontes, resposta)
│   └── tabela_comparativa_avanc.csv        # Tabela comparativa Sem RAG vs. Com RAG
├── src/
│   ├── __init__.py
│   ├── configs.py                          # Prompts versionados e configurações (sem_rag, k=4, k=2)
│   ├── ollama_client.py                    # Cliente HTTP local com retry, backoff e timeout
│   ├── rag_ingest.py                       # Leitura PDF, limpeza, particionamento por artigo e índice
│   ├── rag_retriever.py                    # Busca por cosseno, filtro de limiar e montagem de contexto
│   ├── pipeline.py                         # Orquestração rastreável em 4 etapas + citação de fontes
│   └── runner.py                           # Executor principal dos experimentos comparativos
├── .gitignore
├── README.md
├── RELATORIO_EXECUCAO.md                   # Relatório técnico completo e análise comparativa final
└── requirements.txt
```

---

## Pré-requisitos e Instalação

1. **Ollama instalado e ativo localmente** com os modelos de geração (`llama3.2`) e embeddings (`nomic-embed-text`):
```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
ollama list
```

2. **Python 3.11+** com ambiente virtual ativo e instalação das dependências (`requests`, `pypdf`, `numpy`):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Como Executar

### 1. Gerar / Atualizar o Índice Vetorial Local (Ingestão do Corpus)
```powershell
python src/rag_ingest.py
```

### 2. Executar a Avaliação Comparativa Completa (10 casos × 3 configurações)
```powershell
python src/runner.py
```

### 3. Opções Úteis de Execução
```powershell
# Forçar reindexação dos PDFs antes de rodar os experimentos
python src/runner.py --regerar-indice

# Rodar apenas uma configuração específica (ex.: rag_padrao_k4)
python src/runner.py --configs rag_padrao_k4
```

### Saídas Geradas
- `outputs/log_ingestao_rag.json`: Relatório da preparação do corpus, remoções de escopo e estatísticas dos *chunks*.
- `outputs/execucoes_avancado.json`: Registro auditável completo contendo separadamente os trechos recuperados, os trechos descartados por baixo *score*, o contexto exato enviado ao LLM, a resposta final e as fontes apresentadas.
- `outputs/tabela_comparativa_avanc.csv`: Planilha consolidada para comparação entre `sem_rag_ref`, `rag_padrao_k4` e `rag_restrito_k2`.

Para consultar a análise detalhada dos resultados, métricas e conclusões finais do projeto, acesse [`RELATORIO_EXECUCAO.md`](RELATORIO_EXECUCAO.md).