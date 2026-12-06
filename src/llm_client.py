
import json

import requests

from config import (
    LLM_MODEL,
    OLLAMA_BASE_URL
)


class OllamaClient:

    def __init__(
        self,
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        timeout=300
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def check_connection(self):
        try:
            response = self.session.get(
                f"{self.base_url}/api/tags",
                timeout=10
            )

            response.raise_for_status()

        except requests.RequestException as error:
            raise RuntimeError(
                "Ollama недоступна. "
                "Запустите приложение или ollama serve."
            ) from error

        models = {
            model.get("name")
            for model in response.json().get("models", [])
        }

        if self.model not in models:
            raise RuntimeError(
                f"Модель {self.model} не найдена. "
                f"Выполните ollama pull {self.model}"
            )

        return True

    def generate(self, messages, schema):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "keep_alive": "2m",
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 512,
                "seed": 42
            }
        }

        try:
            response = self.session.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

        except requests.RequestException as error:
            raise RuntimeError(
                f"Ошибка запроса к Ollama: {error}"
            ) from error

        data = response.json()

        if data.get("error"):
            raise RuntimeError(
                data["error"]
            )

        if data.get("done_reason") == "length":
            raise RuntimeError(
                "Ответ модели был обрезан."
            )

        content = data.get(
            "message", {}
        ).get("content", "")

        if not content.strip():
            raise RuntimeError(
                "Модель вернула пустой ответ."
            )

        try:
            result = json.loads(content)

        except json.JSONDecodeError as error:
            raise RuntimeError(
                "Модель вернула некорректный JSON."
            ) from error

        return {
            "result": result,
            "model": data.get(
                "model",
                self.model
            ),
            "prompt_tokens": data.get(
                "prompt_eval_count", 0
            ),
            "completion_tokens": data.get(
                "eval_count", 0
            ),
            "duration_ms": (
                data.get("total_duration", 0)
                / 1_000_000
            )
        }

    def unload(self):
        response = self.session.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "keep_alive": 0
            },
            timeout=30
        )

        response.raise_for_status()


if __name__ == "__main__":
    client = OllamaClient()

    client.check_connection()

    print("Ollama доступна.")
    print(f"Модель: {client.model}")
