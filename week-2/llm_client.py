
from abc import ABC, abstractmethod
from google import genai
from google.genai import errors
import requests

# Common interface
class LLMProvider(ABC):

    @abstractmethod
    def generate(self, prompt):
        pass


# Gemini cloud provider
class GeminiProvider(LLMProvider):

    def __init__(self, api_key):
        self.client = genai.Client(api_key=api_key)

    def generate(self, prompt):

        models = [
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3.5-flash-lite"
        ]

        for model in models:
            try:
                print(f"Trying Gemini model: {model}")

                response = self.client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                return response.text

            except errors.APIError as e:
                if e.code in (503, 404):
                    print(f"{model} unavailable. Trying next model...")
                    continue
                raise

        return "All Gemini models are currently unavailable. Please try again later."


# Ollama local provider
class OllamaProvider(LLMProvider):

    def __init__(self, model="llama3.2"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"

    def generate(self, prompt):
        response = requests.post(
            self.url,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()
        return response.json()["response"]


# Common client
class LLMClient:

    def __init__(self, provider):
        self.provider = provider

    def generate(self, prompt):
        return self.provider.generate(prompt)
