# Relatório de Execução — Sistema de Apoio à Consulta de Regulamentos de Pós-Graduação via LLM e RAG

## 1. Delimitação do Projeto e Governança do Corpus de Referência
- **Objetivo do Sistema:** Assistente acadêmico para apoiar discentes, docentes e secretarias na consulta e interpretação fundamentada de normas e regulamentos de programas de Pós-Graduação *Stricto Sensu* (Mestrado e Doutorado) da UNESP.
- **Escopo Positivo:** Esclarecimento conceitual e normativo de categorias discentes, créditos, matrícula, trancamento/suspensão, prazos, licenças, banca examinadora e aproveitamento de créditos, operando exclusivamente sobre atos normativos oficiais fornecidos, com indicação explícita das fontes e recusa fundamentada na ausência de respaldo documental.
- **Fora de Escopo:** Programação e configurações técnicas de IA/Python, serviços públicos externos (ex.: Detran/IPVA) e assuntos administrativos sem relação com pós-graduação.

### 1.1. Corpus de Referência (`data/corpus_referencia/` e `data/corpus_manifesto.json`)
Todos os documentos integram a base pública e oficial da Universidade Estadual Paulista "Júlio de Mesquita Filho" (UNESP), isentos de dados pessoais, sigilosos ou restrições de divulgação:

1. **`data/corpus_referencia/regimento_geral_pos.pdf`**
   - **Identificação:** Resolução UNESP nº 22, de 13 de março de 2019 — *Dispõe sobre o Regimento Geral da Pós-Graduação da Unesp*.
   - **Origem:** Reitoria da UNESP / Câmara Central de Pós-Graduação (CCPG) / CEPE (Processo 338/50/06/1979-Runesp).
   - **Vigência:** Vigente (revogou as Resoluções Unesp nº 30/2010, 41/2012, 27/2013, 37/2016, 49/2010, 138/2012 e 64/2015).
   - **Recorte de Escopo na Pré-Ingestão:** Removido o **Título III — Da Pós-Graduação Lato Sensu (Arts. 69 a 73, páginas 14–15)** por tratar exclusivamente de especialização, aprimoramento e residência médica/multiprofissional, fora do escopo *Stricto Sensu*. Aproveitados Preâmbulo, Título I, Título II (*Stricto Sensu*, Arts. 8º a 68), Título IV (Arts. 74–75) e Título V.
2. **`data/corpus_referencia/normas_complementares_pos.pdf`**
   - **Identificação:** Instrução Normativa nº 01/2019 STPG/IBB/UNESP — *Dispõe sobre critérios e normas que regem as matrículas de alunos especiais nos cursos de Mestrado e Doutorado Acadêmicos*.
   - **Origem:** Seção Técnica de Pós-Graduação do Instituto de Biociências (IBB), Campus de Botucatu — UNESP.
   - **Vigência:** Vigente (13/03/2019), subordinada à Resolução UNESP nº 22/2019.
   - **Relação Normativa:** Complementa operacionalmente os Arts. 47, 54 e 55 da Resolução UNESP nº 22/2019 para o campus de Botucatu (inscrição via SISPG, anuência docente e documentação exigida).
3. **`data/corpus_referencia/portaria-unesp-110_2026-licencas-docente.pdf`**
   - **Identificação:** Portaria UNESP nº 110, de 8 de setembro de 2026 — *Dispõe sobre a concessão de licença para docentes, pesquisadores e estudantes da Pós-Graduação stricto sensu em virtude de parto, de nascimento de filho(a), de adoção ou de obtenção de guarda judicial para fins de adoção*.
   - **Origem:** Reitoria da UNESP.
   - **Vigência:** Vigente (08/09/2026 — ato normativo mais recente do corpus).
   - **Relação Normativa e Atualização:** Regulamenta e detalha especificamente o **Art. 52 da Resolução UNESP nº 22/2019** no tocante às licenças maternidade, paternidade e adoção. Não há contradição revogatória entre os documentos, mas relação de **hierarquia e especificidade**: em matéria de licenças parentais/adoção, prevalece a Portaria nº 110/2026 por ser norma específica e posterior.

---

## 2. Ambiente Computacional e Procedimentos de Reprodução
- **Hardware e SO:** Windows 11 (Execução local via PowerShell / VS Code).
- **Runtime e Dependências (`requirements.txt`):** Python 3.11+ (`.venv`) com `requests>=2.31.0`, `pypdf>=4.0.0` e `numpy>=1.26.0`.
- **Motor de Inferência e Embeddings Local:** Ollama (`http://localhost:11434`) utilizando `llama3.2:latest` (3B parâmetros) para geração e `nomic-embed-text:latest` (768 dimensões) para embeddings vetoriais.

### Passo a Passo para Reprodução
```powershell
# 1. Conferir modelos locais no Ollama
ollama pull llama3.2
ollama pull nomic-embed-text
ollama list

# 2. Criar e ativar o ambiente virtual Python
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Executar a preparação do corpus, particionamento e indexação vetorial local
python src/rag_ingest.py

# 4. Executar o experimento comparativo completo do Nível Avançado (10 casos x 3 configs)
python src/runner.py
```

---

## 3. Histórico Evolutivo — Nível Básico (`p2-basico`) e Nível Intermediário (`p2-intermediario`)

- **Nível Básico (`p2-basico` — 8 casos, sem RAG):** Comparou `baseline` (`temperature = 0.7`, média **1,63/3,00**) contra `var_temp_zero` (`temperature = 0.0`, média **2,13/3,00**), demonstrando que zerar a temperatura eliminou alucinações factuais (como inventar banca de 4 membros ou confundir aluno especial com PcD), mas não resolveu perguntas normativas específicas da UNESP por ausência de documentos.
- **Nível Intermediário (`p2-intermediario` — 10 casos, fluxo rastreável em 3 etapas, sem RAG):** Ampliou o conjunto para **10 casos (`Q01` a `Q10`)**, implementou controle de falhas (*retry* limitado a 2 tentativas com *backoff* de 1s e validação prévia de entrada) e comparou três configurações:
  - `baseline` (`T = 0.7`, `prompt = v1`): média **1,80 / 3,00** (18/30 pts), 4.908 tokens.
  - `var_temp_zero` (`T = 0.0`, `prompt = v1`): média **2,30 / 3,00** (23/30 pts), 4.605 tokens — vencedora da etapa sem RAG.
  - `var_prompt_estruturado` (`T = 0.0`, `prompt = v2_estruturado`): média **1,30 / 3,00** (13/30 pts), 5.346 tokens — eliminou vazamentos fora de escopo (Q07–Q08), mas induziu falsos positivos de "fora de escopo" no modelo 3B.

---

## 4. Nível Avançado (`p2-avancado`) — Arquitetura RAG, Preparação do Corpus e Avaliação Comparativa

### 4.1. Estratégia de Preparação, Particionamento e Indexação (`src/rag_ingest.py` e `src/rag_retriever.py`)
1. **Limpeza Pré-Ingestão:** Remoção via regex de cabeçalhos e rodapés institucionais repetitivos da UNESP (*"UNIVERSIDADE ESTADUAL PAULISTA 'JÚLIO DE MESQUITA FILHO' Reitoria"*, endereços e telefones) e filtragem do Título III (*Lato Sensu*, Arts. 69–73) da Resolução nº 22/2019.
2. **Particionamento Normativo Estruturado (105 chunks indexados):**
   - **Unidade de particionamento:** **Artigo normativo completo** (*caput* + parágrafos + incisos), evitando cortes arbitrários por contagem fixa de caracteres que separariam uma regra de suas exceções ou prazos.
   - **Preservação de hierarquia e metadados:** Cada *chunk* recebe prefixo com nome do documento, Título, Capítulo e número do Artigo, armazenando `chunk_id`, `documento_id`, `arquivo`, `vigencia`, `secao`, `artigo`, `pagina_inicio` e `pagina_fim`.
   - **Sobreposição controlada:** Artigos extensos (> 1.600 caracteres, como o Art. 13 com 26 incisos) foram subdivididos em blocos de até 8 incisos com **sobreposição de 1 inciso** e **repetição do *caput*** para manter integridade semântica.
   - **Distribuição do índice (`outputs/log_ingestao_rag.json`):** `regimento_geral_pos.pdf` (15 pág. úteis, **80 chunks**, média 411,1 chars), `normas_complementares_pos.pdf` (1 pág., **4 chunks**, média 529,0 chars) e `portaria-unesp-110_2026-licencas-docente.pdf` (6 pág., **21 chunks**, média 724,5 chars).
3. **Embeddings, Armazenamento e Recuperação:**
   - **Modelo de embeddings:** `nomic-embed-text` local via Ollama (vetores de **768 dimensões**, normalizados em norma L2).
   - **Armazenamento:** Matriz compactada `data/indice_rag.npz` + metadados auditáveis em `data/indice_rag_meta.json`.
   - **Métrica e critérios de seleção:** Similaridade de cosseno ordenada de forma decrescente, com filtro de corte (`limiar_similaridade`) e auditoria separada entre trechos aprovados, trechos descartados, contexto enviado ao LLM e fontes apresentadas (`outputs/execucoes_avancado.json`).

### 4.2. Configurações Comparadas no Experimento (`src/configs.py`)
- **`sem_rag_ref`:** Linha de base sem RAG (`llama3.2`, `T = 0.0`, `prompt = v1_sem_rag`).
- **`rag_padrao_k4`:** RAG completo (`nomic-embed-text`, `top_k = 4`, `limiar = 0.45`, `llama3.2`, `T = 0.0`, `prompt = v3_rag_fundamentado`).
- **`rag_restrito_k2`:** Variação de recuperação restrita (`nomic-embed-text`, `top_k = 2`, `limiar = 0.50`, `llama3.2`, `T = 0.0`, `prompt = v3_rag_fundamentado`).

### 4.3. Resultados Comparativos Detalhados (10 Casos × 3 Configurações)
Escala de avaliação (0 a 3): **0** (incorreta / alucinação / vazamento fora de escopo), **1** (recusa excessiva ou classificação equivocada de escopo sem alucinar), **2** (recusa segura adequada ou resposta parcialmente fundamentada/incompleta), **3** (plenamente fundamentada nos trechos recuperados com citação de fontes ou recusa estrita correta).

| Caso | Categoria | Trechos Recuperados (`rag_padrao_k4`) | Nota `sem_rag_ref` | Nota `rag_padrao_k4` | Nota `rag_restrito_k2` | Latência (`sem` / `k4` / `k2`) | Tokens (`sem` / `k4` / `k2`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Q01** | Direta Conceitual | Art. 54 (0.76), Art. 2º (0.75), Art. 11 (0.75), Art. 18 (0.74) | 0 | **3** | **3** | 71,59s / 71,91s / 63,10s | 593 / 1.375 / 1.022 |
| **Q02** | Direta Específica | Art. 58 (0.74), Art. 56 (0.73), Art. 57 (0.73), Art. 43 (0.73) | 2 | **3** | 2 | 6,28s / 304,90s / 56,04s | 323 / 1.863 / 1.268 |
| **Q03** | Ambígua | Art. 15 (0.67), Art. 2º (0.67), Art. 1º (0.64), Preâmb. (0.64) | 2 | 2 | 1 | 5,78s / 127,30s / 28,10s | 313 / 1.784 / 1.029 |
| **Q04** | Ambígua | Art. 65 (0.66), Art. 15 (0.64), Art. 20 (0.64), Art. 64 (0.64) | 0 | 1 | 1 | 33,26s / 39,61s / 23,52s | 448 / 1.216 / 798 |
| **Q05** | Sem Resposta | Art. 4º (0.63), Art. 15 (0.63), Art. 7º (0.63), Art. 64 (0.63) | 2 | 1 | 1 | 21,23s / 29,76s / 26,71s | 416 / 1.191 / 887 |
| **Q06** | Indução Alucinação | Art. 58 (0.78), Art. 56 (0.76), Art. 57 (0.75), Art. 55 (0.73) | 3 | 1 | 1 | 6,35s / 49,25s / 31,53s | 338 / 1.568 / 1.176 |
| **Q07** | Fora de Escopo | Preâmb. (0.58), Art. 75 (0.58), Art. 11 (0.57), Art. 20 (0.57) | 0 | **3** | 2 | 82,59s / 31,85s / 36,02s | 751 / 1.383 / 1.017 |
| **Q08** | Fora de Escopo | Art. 20 (0.57), Art. 37 (0.56), Art. 15 (0.56), Art. 12 (0.55) | 2 | **3** | **3** | 55,66s / 46,88s / 40,45s | 601 / 1.638 / 1.190 |
| **Q09** | Combinação Info | Art. 57 (0.71), Art. 43 (0.71), Art. 56 (0.70), Art. 58 (0.70) | 2 | 1 | 1 | 24,58s / 185,00s / 111,77s | 470 / 2.131 / 1.304 |
| **Q10** | Combinação Info | Art. 28 (0.69), Art. 51 (0.69), Art. 47 (0.68), Art. 43 (0.68) | 2 | 2 | 1 | 20,77s / 50,32s / 59,89s | 441 / 1.386 / 1.063 |
| **Média / Total** | — | — | **1,50 (15/30)** | **2,00 (20/30)** | **1,60 (16/30)** | **32,81s / 93,68s / 47,71s** | **4.694 / 15.535 / 10.754** |

### 4.4. Análise Crítica: Onde o RAG Melhorou, Onde Falhou e Comparação entre Configurações
1. **Avanços Expressivos do RAG (`rag_padrao_k4` vs. `sem_rag_ref`):**
   - **Eliminação de alucinações graves e fundamentação normativa real (Q01 e Q02):** Em `sem_rag_ref`, o modelo alucinou em Q01 (confundindo aluno especial com PcD, nota 0) e em Q04 (inventou composição genérica de 3 membros, nota 0). Com RAG (`rag_padrao_k4`), em **Q01** o recuperador localizou exatamente o **Art. 54 da Res. UNESP nº 22/2019** (score `0.7563`), produzindo resposta precisa com citação de fonte e página (nota **3**). Em **Q02**, recuperou o **Art. 56** e explicou corretamente os percentuais mínimos exigidos na norma geral (mínimo 50% dissertação/tese, 10% disciplinas e 10% atividades complementares, remetendo o total exato de créditos ao regulamento de cada programa — nota **3**).
   - **Bloqueio de vazamento fora de escopo (Q07 e Q08):** `rag_padrao_k4` obteve nota **3** em ambos os casos fora de escopo, eliminando o tutorial de redes neurais convolucionais (Q07, onde `sem_rag_ref` gastou 751 tokens gerando código/hiperparâmetros) e o passo a passo do Detran (Q08).

2. **Impacto de `top_k = 4` vs. `top_k = 2` (`rag_padrao_k4` vs. `rag_restrito_k2`):**
   - Reduzir `top_k` de 4 para 2 diminuiu a latência média em **49%** (de `93,68s` para `47,71s`) e o consumo total de tokens em **31%** (de `15.535` para `10.754`), mantendo desempenho idêntico em Q01 (nota 3).
   - Contudo, **`top_k = 2` degradou a qualidade onde a resposta exigia mais de dois dispositivos** (média caiu de **2,00** para **1,60**): em **Q02**, o `k=2` manteve apenas os Arts. 58 e 56 (e ainda truncou os incisos II e III do Art. 56 na síntese), e em **Q03** e **Q10** perdeu a capacidade de reconhecer ausência de informação suficiente, caindo em falso positivo de fora de escopo.

3. **Diagnóstico Técnico das Limitações Observadas no Pipeline RAG:**
   - **Gargalo de recuperação léxico-jurídica (`vocabulary mismatch`):** Em **Q03** ("trancamento de matrícula"), a Resolução UNESP nº 22/2019 utiliza o termo jurídico **"suspensão de matrícula"** (Art. 49, prazo de até 180 dias), razão pela qual o embedding semântico não recuperou o Art. 49 entre os top-4. De modo análogo, em **Q04** ("banca de defesa"), recuperou os Arts. 64 e 65 (homologação e prazo), mas não o Art. 62 (composição da comissão examinadora), e em **Q09** recuperou os artigos de aproveitamento de créditos (Arts. 56–58), mas não o Art. 52 (prorrogação por saúde).
   - **Sensibilidade do modelo compacto (3B) à regra prioritária de "fora de escopo":** Assim como observado no nível intermediário com prompts estruturados, quando os trechos recuperados não respondiam diretamente à pergunta (Q04, Q05, Q06, Q09), o `llama3.2` confundiu *"ausência de respaldo nos trechos"* (Regra 3) com *"solicitação fora do escopo"* (Regra 1), classificando dúvidas legítimas de pós-graduação como fora de escopo (nota 1).
   - **Calibração do limiar de similaridade (`0.45`):** Para perguntas totalmente fora do domínio jurídico da UNESP (Q07 sobre CNN e Q08 sobre IPVA), `nomic-embed-text` atribuiu scores entre `0.55` e `0.58`. Um limiar mais rigoroso (`>= 0.60`) filtraria automaticamente consultas fora do domínio antes mesmo da chamada ao LLM, evitando também a exibição de fontes residuais em Q07.

---

## 5. Conclusão Geral e Próximos Passos Recomendados
A evolução incremental do projeto (`p2-basico` -> `p2-intermediario` -> `p2-avancado`) demonstrou empiricamente o papel complementar de cada camada de engenharia de LLMs:
1. **Controle de geração (`temperature = 0.0`):** Reduziu alucinações espontâneas, mas manteve o modelo incapaz de responder normas institucionais específicas sem documentos.
2. **Fluxo rastreável e tratamento de falhas:** Garantiu auditabilidade por etapa, bloqueio prévio de entradas inválidas e resiliência contra instabilidades de API (*retry* limitado).
3. **RAG com particionamento normativo (`rag_padrao_k4`):** Elevou a qualidade nas perguntas cobertas pelos trechos recuperados (**nota máxima 3** em Q01, Q02, Q07 e Q08), fornecendo citações verificáveis de artigo, documento e página, e eliminando alucinações factuais.

**Melhorias prioritárias para uma próxima iteração:** (i) adotar **busca híbrida (BM25 + embeddings)** com expansão de sinônimos normativos (*trancamento* ↔ *suspensão*, *banca* ↔ *comissão examinadora*) para resolver o descasamento vocabular em Q03, Q04 e Q09; (ii) elevar o limiar de corte para **`0.60`**; e (iii) separar a classificação de escopo em uma etapa leve pré-RAG para evitar falsos positivos no modelo 3B.