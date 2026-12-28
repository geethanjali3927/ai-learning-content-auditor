import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

SETTING_SOURCES: dict[str, str] = {}


def _streamlit_secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        return None
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _setting(name: str, default: str) -> str:
    secret_value = _streamlit_secret(name)
    if secret_value is not None:
        SETTING_SOURCES[name] = "Streamlit Secrets"
        return secret_value

    environment_value = os.getenv(name)
    if environment_value and environment_value.strip():
        SETTING_SOURCES[name] = "environment"
        return environment_value.strip()

    SETTING_SOURCES[name] = "default"
    return default


DATA_DIR = Path(_setting("AUDITOR_DATA_DIR", str(BASE_DIR / "data"))).expanduser().resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
REFERENCE_DIR = DATA_DIR / "references"
DATABASE_PATH = DATA_DIR / "auditor.db"

GEMINI_API_KEY = _setting("GEMINI_API_KEY", "")
GEMINI_MODEL = _setting("GEMINI_MODEL", "gemini-flash-latest")
GEMINI_API_KEY_SOURCE = SETTING_SOURCES["GEMINI_API_KEY"]
GEMINI_MODEL_SOURCE = SETTING_SOURCES["GEMINI_MODEL"]
GEMINI_TIMEOUT_SECONDS = int(_setting("GEMINI_TIMEOUT_SECONDS", "60"))
GEMINI_MAX_RETRIES = int(_setting("GEMINI_MAX_RETRIES", "2"))
GEMINI_RPM_LIMIT = int(_setting("GEMINI_RPM_LIMIT", "5"))
GEMINI_RPD_LIMIT = int(_setting("GEMINI_RPD_LIMIT", "20"))
GROQ_API_KEY = _setting("GROQ_API_KEY", "")
GROQ_MODEL = _setting("GROQ_MODEL", "")
GROQ_API_KEY_SOURCE = SETTING_SOURCES["GROQ_API_KEY"]
GROQ_MODEL_SOURCE = SETTING_SOURCES["GROQ_MODEL"]
GROQ_MAX_RETRIES = int(_setting("GROQ_MAX_RETRIES", "1"))
RETRIEVAL_THRESHOLD = float(_setting("RETRIEVAL_THRESHOLD", "0.15"))
MAX_UPLOAD_MB = int(_setting("MAX_UPLOAD_MB", "25"))

ALLOWED_EXTENSIONS = {".pdf", ".pptx", ".docx"}
