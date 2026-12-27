import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _streamlit_secret(name: str, default: str) -> str:
    try:
        value = st.secrets.get(name, default)
    except StreamlitSecretNotFoundError:
        return default
    return str(value) if value is not None else default


def _setting(name: str, default: str) -> str:
    value = os.getenv(name)
    if value:
        return value
    return _streamlit_secret(name, default)


DATA_DIR = Path(_setting("AUDITOR_DATA_DIR", str(BASE_DIR / "data"))).expanduser().resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
REFERENCE_DIR = DATA_DIR / "references"
DATABASE_PATH = DATA_DIR / "auditor.db"

GEMINI_API_KEY = _setting("GEMINI_API_KEY", "")
GEMINI_MODEL = _setting("GEMINI_MODEL", "gemini-flash-latest")
GEMINI_TIMEOUT_SECONDS = int(_setting("GEMINI_TIMEOUT_SECONDS", "60"))
GEMINI_MAX_RETRIES = int(_setting("GEMINI_MAX_RETRIES", "2"))
RETRIEVAL_THRESHOLD = float(_setting("RETRIEVAL_THRESHOLD", "0.15"))
MAX_UPLOAD_MB = int(_setting("MAX_UPLOAD_MB", "25"))

ALLOWED_EXTENSIONS = {".pdf", ".pptx", ".docx"}
