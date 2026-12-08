# Cliente com retry limitado (max 2) e tratamento de timeout/conexão
import time
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"


def consultar_ollama_com_retry(
    pergunta: str,
    config: dict,
    max_tentativas: int = 2,
    timeout_seg: int = 180,
    simular_falha: str | None = None
) -> dict:
    """
    Executa chamada ao Ollama com no máximo `max_tentativas` tentativas.
    `simular_falha` pode ser 'timeout' ou 'indisponivel' para testes controlados de falha.
    """
    payload = {
        "model": config["model"],
        "messages": [
            {"role": "system", "content": config["system"]},
            {"role": "user", "content": pergunta}
        ],
        "stream": False,
        "options": config["options"]
    }

    tentativas_realizadas = 0
    tempo_total = 0.0
    ultimo_erro = None

    while tentativas_realizadas < max_tentativas:
        tentativas_realizadas += 1
        inicio = time.perf_counter()

        try:
            if simular_falha == "indisponivel":
                raise requests.exceptions.ConnectionError("Simulação controlada: serviço Ollama indisponível.")
            if simular_falha == "timeout":
                raise requests.exceptions.ReadTimeout(f"Simulação controlada: timeout após {timeout_seg}s.")

            response = requests.post(OLLAMA_URL, json=payload, timeout=timeout_seg)
            response.raise_for_status()
            duracao = round(time.perf_counter() - inicio, 3)
            tempo_total = round(tempo_total + duracao, 3)

            dados = response.json()
            resposta_texto = dados.get("message", {}).get("content", "").strip()

            if not resposta_texto:
                ultimo_erro = "Resposta vazia retornada pelo modelo."
                continue

            tokens_entrada = dados.get("prompt_eval_count", 0)
            tokens_saida = dados.get("eval_count", 0)

            return {
                "sucesso": True,
                "resposta": resposta_texto,
                "latencia_seg": tempo_total,
                "tentativas": tentativas_realizadas,
                "tokens_entrada": tokens_entrada,
                "tokens_saida": tokens_saida,
                "tokens_total": tokens_entrada + tokens_saida,
                "erro": None
            }

        except requests.exceptions.Timeout as e:
            duracao = round(time.perf_counter() - inicio, 3)
            tempo_total = round(tempo_total + duracao, 3)
            ultimo_erro = f"Timeout ({timeout_seg}s) na tentativa {tentativas_realizadas}: {e}"
        except requests.exceptions.ConnectionError as e:
            duracao = round(time.perf_counter() - inicio, 3)
            tempo_total = round(tempo_total + duracao, 3)
            ultimo_erro = f"Indisponibilidade do Ollama na tentativa {tentativas_realizadas}: {e}"
            break  # Não insiste se o servidor está offline
        except Exception as e:
            duracao = round(time.perf_counter() - inicio, 3)
            tempo_total = round(tempo_total + duracao, 3)
            ultimo_erro = f"{type(e).__name__}: {str(e)}"

        if tentativas_realizadas < max_tentativas:
            time.sleep(1.0)  # Backoff curto antes da 2ª tentativa

    return {
        "sucesso": False,
        "resposta": None,
        "latencia_seg": tempo_total,
        "tentativas": tentativas_realizadas,
        "tokens_entrada": 0,
        "tokens_saida": 0,
        "tokens_total": 0,
        "erro": ultimo_erro
    }