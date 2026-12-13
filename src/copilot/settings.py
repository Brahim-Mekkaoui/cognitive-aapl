"""Lecture des réglages du Copilot : secrets Streamlit d'abord, puis variables d'environnement (.env).

En ligne (Streamlit Community Cloud), les valeurs viennent de « Settings > Secrets ».
En local, elles viennent du fichier .env. Aucune clé n'est jamais écrite dans le code.
"""

from __future__ import annotations

import os


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        from src.copilot.sources import ROOT

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def _from_streamlit_secrets(name: str) -> str | None:
    try:
        import streamlit as st

        value = st.secrets.get(name)
    except Exception:  # pas de streamlit, pas de secrets.toml, ou hors d'une application Streamlit
        return None
    return None if value is None else str(value)


def get_setting(name: str, default: str = "") -> str:
    """Valeur d'un réglage : st.secrets, sinon variable d'environnement (.env), sinon défaut."""
    value = _from_streamlit_secrets(name)
    if value is None or not value.strip():
        _load_dotenv()
        value = os.getenv(name, "")
    value = value.strip()
    return value or default


def get_bool(name: str, default: bool = False) -> bool:
    value = get_setting(name, "")
    if not value:
        return default
    return value.lower() in {"1", "true", "yes", "oui", "on"}


def get_int(name: str, default: int) -> int:
    try:
        return int(get_setting(name, str(default)))
    except ValueError:
        return default
