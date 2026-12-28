import streamlit as st

from audit_engine import run_audit
from ai_verifier import GeminiClient, GeminiRequestError, format_gemini_error
from config import (
    GEMINI_API_KEY,
    GROQ_API_KEY,
    GROQ_MODEL,
    GROQ_MODEL_SOURCE,
    RETRIEVAL_THRESHOLD,
)
from database import fetch_all, initialize_database

initialize_database()
st.title("Run AI Audit")

learning_documents = fetch_all(
    "SELECT * FROM documents WHERE reference_approved=0 AND extraction_status='Extracted'"
)
reference_documents = fetch_all(
    "SELECT * FROM documents WHERE reference_approved=1"
)

st.metric("Approved references", len(reference_documents))
st.metric(
    "References with extracted text",
    sum(document["extraction_status"] == "Extracted" for document in reference_documents),
)
st.metric("Learning documents ready", len(learning_documents))
st.caption(f"Retrieval similarity threshold: {RETRIEVAL_THRESHOLD}")
groq_model_display = GROQ_MODEL or "Not configured"
if GROQ_API_KEY:
    groq_model_display = groq_model_display.replace(GROQ_API_KEY, "[REDACTED]")
st.caption(
    f"Groq fallback model: {groq_model_display} "
    f"(configuration source: {GROQ_MODEL_SOURCE})"
)

if not GEMINI_API_KEY:
    st.error(
        "GEMINI_API_KEY is not configured. Add it to Streamlit Cloud Settings > Secrets "
        "or to your local .env file."
    )

if st.button("Test Gemini Connection", disabled=not GEMINI_API_KEY):
    gemini_client = GeminiClient()
    with st.spinner("Checking model access and sending a minimal Gemini request..."):
        try:
            available_model = gemini_client.test_connection()
        except GeminiRequestError as exc:
            st.error(
                f"Gemini connection failed using {gemini_client.credential_source}: "
                f"{format_gemini_error(exc)}"
            )
        else:
            st.success(
                f"Gemini connection succeeded using {gemini_client.credential_source}. "
                f"Model '{available_model}' is available and returned valid JSON."
            )

if st.button("Test Groq Connection", disabled=not GROQ_API_KEY):
    groq_client = GeminiClient()
    with st.spinner("Sending a minimal JSON request to Groq..."):
        try:
            available_model = groq_client.test_groq_connection()
        except GeminiRequestError as exc:
            st.error(
                f"Groq connection failed using {groq_client.groq_credential_source}: "
                f"{format_gemini_error(exc)}"
            )
        else:
            st.success(
                f"Groq connection succeeded using {groq_client.groq_credential_source}. "
                f"Model '{available_model}' returned valid JSON."
            )

selected = []
for document in learning_documents:
    if st.checkbox(document["filename"], key=f"select-{document['document_id']}"):
        selected.append(document["document_id"])

if st.button("Start evidence-grounded audit", type="primary", disabled=not GEMINI_API_KEY):
    if not selected:
        st.warning("Select at least one learning document.")
    elif not reference_documents:
        st.warning("Please upload and approve at least one reference document.")
    else:
        with st.spinner("Extracting claims, retrieving evidence, and checking consistency..."):
            try:
                audit_id = run_audit(selected)
                audit = fetch_all(
                    "SELECT api_request_count,provider_used FROM audits WHERE audit_id=?",
                    (audit_id,),
                )
                st.success("Audit completed.")
                st.caption(
                    f"Provider used for this audit: "
                    f"{audit[0]['provider_used'] if audit else 'Gemini'}"
                )
                st.caption(
                    f"Gemini API requests used for this audit: "
                    f"{audit[0]['api_request_count'] if audit else 0}"
                )
                st.session_state["last_audit_id"] = audit_id
                st.code(audit_id)
            except Exception as exc:
                st.error(str(exc))
