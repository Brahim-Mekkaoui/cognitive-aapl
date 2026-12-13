"""Client minimal de l'API Groq (format compatible OpenAI), sans dépendance en plus de requests.

Clé : GROQ_API_KEY, lue dans les secrets Streamlit (en ligne) ou le fichier .env (en local),
jamais dans le code. Modèle : GROQ_MODEL (défaut openai/gpt-oss-120b, qui appelle bien les outils).
Si le quota du modèle choisi est épuisé, le client bascule sur les modèles de secours
(chaque modèle a son propre quota chez Groq).
"""

from __future__ import annotations

import os
import time

import requests

from src.copilot.settings import get_setting

API_URL = os.getenv("GROQ_API_URL", "https://api.groq.com/openai/v1/chat/completions")
DEFAULT_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODELS = ("llama-3.3-70b-versatile", "openai/gpt-oss-20b")


class GroqError(RuntimeError):
    def __init__(self, message: str, quota: bool = False):
        super().__init__(message)
        self.quota = quota  # True : limite de débit ou quota épuisé (HTTP 429)


class GroqClient:
    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: float = 60.0,
                 max_wait_s: float = 65.0):
        self.api_key = api_key or get_setting("GROQ_API_KEY")
        self.model = model or get_setting("GROQ_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        self.max_wait_s = max_wait_s
        self.on_wait = None  # callback facultatif (secondes) pour afficher une attente dans l'interface
        self.on_fallback = None  # callback facultatif (ancien, nouveau modèle) lors d'une bascule
        self.last_model = self.model  # modèle qui a réellement répondu au dernier appel
        self._exhausted: set[str] = set()  # modèles dont le quota est épuisé pendant cette session

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0,
             max_tokens: int = 1800) -> dict:
        """Renvoie le message de l'assistant (dict avec content et éventuellement tool_calls).

        Essaie le modèle choisi, puis les modèles de secours si son quota est épuisé.
        """
        if not self.configured:
            raise GroqError("GROQ_API_KEY absente : ajoutez-la dans les secrets Streamlit ou le fichier .env.")
        candidates = [m for m in dict.fromkeys([self.model, *FALLBACK_MODELS, DEFAULT_MODEL])
                      if m not in self._exhausted]
        last_error: GroqError | None = None
        for model in candidates:
            try:
                msg = self._chat_model(model, messages, tools, temperature, max_tokens)
            except GroqError as exc:
                if not exc.quota:
                    raise
                self._exhausted.add(model)
                last_error = exc
                continue
            if model != self.last_model and self.on_fallback:
                self.on_fallback(self.last_model, model)
            self.last_model = model
            return msg
        raise GroqError(
            "Quota Groq épuisé pour tous les modèles disponibles. Réessayez plus tard."
            + (f" (dernier message : {last_error})" if last_error else ""),
            quota=True,
        )

    def _chat_model(self, model: str, messages: list[dict], tools: list[dict] | None, temperature: float,
                    max_tokens: int) -> dict:
        payload: dict = {"model": model, "messages": messages, "temperature": temperature,
                         "max_tokens": max_tokens}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        waited = 0.0
        for attempt in range(6):
            try:
                resp = requests.post(API_URL, json=payload, headers=headers, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt >= 2:
                    raise GroqError(f"API Groq injoignable : {exc}") from exc
                time.sleep(2)
                continue
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]
            if resp.status_code == 429 or resp.status_code >= 500:
                # Quota gratuit (jetons par minute) : on attend le délai indiqué par Groq.
                wait = float(resp.headers.get("retry-after", 5 * (attempt + 1)))
                if waited + wait > self.max_wait_s:
                    raise GroqError(f"Limite de débit Groq atteinte pour {model} (HTTP {resp.status_code}). "
                                    f"Réessayez dans {wait:.0f} s.", quota=resp.status_code == 429)
                if self.on_wait:
                    self.on_wait(wait)
                time.sleep(wait)
                waited += wait
                continue
            try:
                err = resp.json().get("error", {})
            except ValueError:
                err = {"message": resp.text[:300]}
            message = str(err.get("message", ""))
            malformed = err.get("code") in {"tool_use_failed", "output_parse_failed"} or "failed_generation" in str(err) \
                or "Parsing failed" in message or "could not be parsed" in message
            if resp.status_code == 400 and malformed and attempt < 3:
                # Le modèle a mal formé sa sortie (appel d'outil) : on relance avec un peu d'aléa
                # pour ne pas regénérer exactement la même sortie invalide.
                payload["temperature"] = min(0.6, 0.2 * (attempt + 1))
                continue
            raise GroqError(f"Erreur Groq HTTP {resp.status_code} : {err.get('message', err)}")
        raise GroqError("Échec de l'appel Groq après plusieurs tentatives.")
