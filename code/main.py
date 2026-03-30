import csv
import requests
from typing import List, Dict


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:0.5b"


PROMPTS = [
    "Привет",
    "Что такое Python?",
    "Объясни, что делает цикл for",
    "Какая сейчас погода",
    "Кто такой Исаак Ньютон?",
    "Какой сейчас день?",
    "Сколько будет 2 + 2?",
    "Как у тебя настроение",
    "Сколько букв в латинском алфавите?",
    "Почему небо голубое?"
]


def ask_llm(prompt: str) -> str:
    """
    Отправляет один запрос в локальный сервер Ollama
    и возвращает текст ответа модели.

    Args:
        prompt: Текст запроса к модели.

    Returns:
        Текст ответа модели.
    """
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False
        },
        timeout=60
    )

    response.raise_for_status()

    data = response.json()
    return data["message"]["content"].strip()


def run_inference(prompts: List[str]) -> List[Dict[str, str]]:
    """
    Выполняет серию запросов к модели.

    Args:
        prompts: Список запросов.

    Returns:
        Список словарей вида:
        {
            "prompt": "...",
            "answer": "..."
        }
    """
    results = []

    for index, prompt in enumerate(prompts, start=1):
        print(f"[{index}/10] Отправка запроса: {prompt}")

        try:
            answer = ask_llm(prompt)
        except Exception as error:
            answer = f"Ошибка: {error}"

        results.append(
            {
                "prompt": prompt,
                "answer": answer
            }
        )

        print(f"Ответ получен: {answer}\n")

    return results


def save_to_csv(results: List[Dict[str, str]], filename: str = "report.csv") -> None:
    """
    Сохраняет результаты инференса в CSV-таблицу.

    Args:
        results: Список запросов и ответов.
        filename: Имя выходного CSV-файла.
    """
    with open(filename, mode="w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")

        writer.writerow(["№", "Запрос", "Ответ"])

        for index, item in enumerate(results, start=1):
            writer.writerow([
                index,
                item["prompt"],
                item["answer"]
            ])


if __name__ == "__main__":
    inference_results = run_inference(PROMPTS)
    save_to_csv(inference_results)

    print("Готово. Таблица сохранена в файл report.csv")
