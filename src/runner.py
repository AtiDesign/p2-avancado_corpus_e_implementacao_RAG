# Executor principal do Nível Avançado (Sem RAG vs. Com RAG + Auditoria completa)
import argparse
import csv
import json
from pathlib import Path
from configs import CONFIGURACOES_AVANCADO
from pipeline import executar_fluxo_avancado
from rag_ingest import INDICE_NPZ_PATH, executar_ingestao
from rag_retriever import RecuperadorRAG

BASE_DIR = Path(__file__).resolve().parent.parent
CASOS_PATH = BASE_DIR / "data" / "casos_teste.json"
OUT_JSON_PATH = BASE_DIR / "outputs" / "execucoes_avancado.json"
OUT_CSV_PATH = BASE_DIR / "outputs" / "tabela_comparativa_avanc.csv"


def main():
    parser = argparse.ArgumentParser(description="Executa experimentos do Nível Avançado (RAG)")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(CONFIGURACOES_AVANCADO.keys()),
        choices=list(CONFIGURACOES_AVANCADO.keys()),
        help="Configurações a executar",
    )
    parser.add_argument(
        "--regerar-indice",
        action="store_true",
        help="Força a reindexação dos PDFs antes de rodar os testes",
    )
    args = parser.parse_args()

    if args.regerar_indice or not INDICE_NPZ_PATH.exists():
        executar_ingestao()

    recuperador = RecuperadorRAG()
    casos = json.loads(CASOS_PATH.read_text(encoding="utf-8"))
    resultados = []

    print(f"\nIniciando Nível Avançado: {len(casos)} casos em {len(args.configs)} configurações...")

    for nome_cfg in args.configs:
        cfg = CONFIGURACOES_AVANCADO[nome_cfg]
        print(f"\n=== Configuração: {nome_cfg} ({cfg['descricao']}) ===")
        for caso in casos:
            print(f"  -> {caso['id_caso']} ({caso['categoria']})...", end=" ", flush=True)
            res = executar_fluxo_avancado(caso, nome_cfg, cfg, recuperador=recuperador)
            resultados.append(res)
            print(
                f"[{res['situacao_final']}] "
                f"({res['tempo_total_seg']}s | {res['tokens_total']} tokens | "
                f"{len(res['trechos_recuperados'])} trechos)"
            )

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")

    colunas = [
        "id_caso",
        "categoria",
        "configuracao",
        "usar_rag",
        "versao_prompt",
        "situacao_final",
        "qtd_trechos_recuperados",
        "artigos_recuperados",
        "tempo_total_seg",
        "tokens_total",
        "pergunta",
        "resposta_final",
        "fontes_apresentadas",
        "nota_avaliacao",
        "observacao_comparativa",
    ]
    with OUT_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=colunas, delimiter=";")
        writer.writeheader()
        for r in resultados:
            artigos = ", ".join(f"{t['artigo']} ({t['similaridade_cosseno']})" for t in r["trechos_recuperados"])
            writer.writerow({
                "id_caso": r["id_caso"],
                "categoria": r["categoria"],
                "configuracao": r["configuracao"],
                "usar_rag": r["usar_rag"],
                "versao_prompt": r["versao_prompt"],
                "situacao_final": r["situacao_final"],
                "qtd_trechos_recuperados": len(r["trechos_recuperados"]),
                "artigos_recuperados": artigos,
                "tempo_total_seg": r["tempo_total_seg"],
                "tokens_total": r["tokens_total"],
                "pergunta": r["pergunta"],
                "resposta_final": r["resposta_final"],
                "fontes_apresentadas": " | ".join(r["fontes_apresentadas"]),
                "nota_avaliacao": r["nota_avaliacao"] if r["nota_avaliacao"] is not None else "",
                "observacao_comparativa": r["observacao_comparativa"],
            })

    print(f"\nConcluído! Artefatos salvos em:\n- {OUT_JSON_PATH}\n- {OUT_CSV_PATH}")


if __name__ == "__main__":
    main()