# AI Learning Content Consistency & Hallucination Auditor

A Streamlit portfolio application that audits educational documents for contradictions, unsupported statements, and potentially outdated information. It combines TF-IDF retrieval with Gemini structured analysis, Groq fallback, and approved-reference evidence.

> The included sample files are clearly labeled practice materials, not official AWS or vendor publications.

## Features

- PDF, PPTX, and DOCX upload and source-location extraction
- Duplicate detection and safe local filename handling
- Approved reference knowledge base
- TF-IDF and cosine-similarity passage retrieval
- Gemini claim extraction, cross-document comparison, and evidence verification, with Groq fallback for Gemini HTTP 429/503 responses
- SQLite audit persistence and historical record protection
- Filterable findings, review statuses, and CSV/JSON reports

## Technology

Python 3.11 or 3.12, Streamlit, Google `google-genai` and Groq SDKs, scikit-learn, PyMuPDF, python-pptx, python-docx, Pandas, and SQLite.

## Why the local URL was not public

Running `streamlit run app.py` starts a development server on your computer. Its localhost URL is only reachable from your computer (or local network); it does not host the app on the internet. Streamlit Community Cloud runs the app on its own server and provides a public `*.streamlit.app` URL, so your computer and VS Code do not need to stay on after deployment.

The app uses portable paths based on its project directory. Streamlit Community Cloud supplies the server binding and port; no Windows-specific path or local port-forwarding configuration is needed.

## Windows setup

```powershell
cd "C:\path\to\Gen ai project"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env
```

Set `GEMINI_API_KEY` in `.env`. Optionally set `GEMINI_MODEL`. Set `GROQ_API_KEY` and `GROQ_MODEL` to enable automatic Groq fallback when Gemini returns HTTP 429 or 503. The example model is [`openai/gpt-oss-120b`](https://console.groq.com/docs/model/openai/gpt-oss-120b), which Groq documents as supporting JSON Object Mode and JSON Schema Mode; confirm it is enabled for your Groq API key. The application has no fallback model default. The Gemini API key is still required as the primary provider.

For a local Streamlit Secrets alternative, create `.streamlit\secrets.toml` (never commit it):

```toml
GEMINI_API_KEY = "paste-your-key-here"
GEMINI_MODEL = "gemini-flash-latest"
GROQ_API_KEY = "paste-your-groq-key-here"
GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_RPM_LIMIT = 5
GEMINI_RPD_LIMIT = 20
```

## Run

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit. The multi-page navigation appears in the sidebar.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository. Keep `.env`, `.streamlit/secrets.toml`, `data/auditor.db`, and uploaded/reference documents out of Git.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) and choose **Create app**.
3. Select the repository, the `main` branch, and `app.py` as the app file.
4. In **Advanced settings**, choose Python **3.12** and add this under **Secrets**:

   ```toml
   GEMINI_API_KEY = "paste-your-key-here"
   GEMINI_MODEL = "gemini-flash-latest"
   GROQ_API_KEY = "paste-your-groq-key-here"
   GROQ_MODEL = "openai/gpt-oss-120b"
   GEMINI_RPM_LIMIT = 5
   GEMINI_RPD_LIMIT = 20
   ```

5. Deploy. Streamlit builds the dependencies from `requirements.txt` and displays a public `*.streamlit.app` URL when the app is ready. Save that URL; it works without VS Code or your laptop running.

Streamlit Secrets take precedence over environment variables, then the configured default. Locally, `.env` values are loaded as environment variables when no Streamlit Secret is set; a process-level `GROQ_MODEL` environment variable overrides `.env`. Set the exact available model ID in Streamlit Cloud **Secrets** or local `.env`. The Run Audit page displays the resolved model and configuration source. `GROQ_API_KEY` is optional; when present it is used immediately for Gemini HTTP 429 responses or after the configured Gemini retries for HTTP 503 responses. The Run Audit page has separate **Test Gemini Connection** and **Test Groq Connection** buttons. Each audit records its provider in audit history and reports. Errors show a sanitized HTTP status and provider message; API keys and document text are not logged.

Groq's connection test requests and validates `{"status":"ok"}`. For audit schemas whose expected root is an array, Groq receives a JSON object containing a `results` array; the app unwraps it and validates it against the existing audit schema. The configured `openai/gpt-oss-120b` model uses strict JSON Schema Mode for schema-bearing requests; other model IDs use JSON Object Mode with local validation when a schema is supplied. Malformed or schema-invalid output and Groq `json_validate_failed` responses receive only the configured bounded retries with a corrective prompt, then surface as an error.

### Gemini free-tier quota and request optimization

Set `GEMINI_MODEL` in Streamlit Secrets to any `generateContent` model enabled for
your API project. The installed model-list endpoint can establish model access,
but it does not report free-tier quotas. Google says limits vary by model and
project; check the project's current RPM/RPD in [AI Studio rate limits](https://aistudio.google.com/rate-limit)
before switching models. This app defaults to the observed 5 requests/minute and
20 requests/day and blocks additional app requests at those caps. A daily quota
429 is recorded and prevents further requests for the remainder of that
Pacific-time day.

Claims are extracted in bounded batches. TF-IDF retrieval and related-claim
candidate selection are local. Claims sharing the same retrieved evidence are
verified together, related cross-document pairs are compared in batches, and
successful verifications are cached by model, claim, and exact evidence.
Completed and failed audit history records the number of GenerateContent
requests actually reserved for that audit (including retries); cached results
do not add requests. A small audit typically needs one extraction request and
one batched verification request, plus one consistency request when comparable
cross-document claim pairs exist.

Do not put secrets into GitHub, source files, logs, or screenshots.

### SQLite and uploaded-file persistence

SQLite and uploads are initialized automatically in the configured data directory. Locally this defaults to the project's `data/` directory. Set `AUDITOR_DATA_DIR` to override it where a host provides a writable persistent volume.

Streamlit Community Cloud does not provide a durable local disk for app data. Its SQLite database and uploaded files may be lost when the app restarts, sleeps, or is redeployed. Treat a Community Cloud deployment as a demo, not durable storage; persistent user data requires a host with a persistent disk or a separate persistent database/storage service. The app continues using SQLite and does not silently claim that Cloud files are durable.

This app has no login or per-user data isolation. A public deployment is shared: anyone with its URL can interact with the same app data and consume the configured Gemini and Groq API quotas. Do not upload confidential documents or use production API keys with limits you cannot afford.

## Workflow

1. Upload learning documents.
2. Upload approved reference documents.
3. Select learning documents and run an audit.
4. Review findings and save review statuses.
5. Download CSV or JSON reports.

## Retrieval limitations

The reference search uses TF-IDF lexical matching. It is fast and dependency-light, but it may miss semantically equivalent text with different vocabulary. Cosine similarity identifies candidate passages; it does not prove that a claim is correct. Gemini (or Groq after the configured fallback conditions) verifies against only the retrieved approved evidence, and insufficient evidence is never converted into a fabricated correction.

## Safety and reliability

- API credentials come from environment variables or Streamlit Secrets.
- User-uploaded document content is treated as untrusted text.
- Gemini and Groq responses are parsed as JSON and checked for expected shapes and allowed classifications.
- Unsupported claims are classified for human review rather than asserted false.
- Requests have timeout and retry handling.
- Deleting a document removes its content and claims while preserving audit records by preserving audit findings and nulling document-linked claim references.

## Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

The tests mock Gemini and do not require API calls.

## GitHub

Do not commit `.env`, other `.env.*` files, `.streamlit/secrets.toml`, API keys, SQLite database/sidecar files, or uploaded/reference documents. The included `.gitignore` excludes them while retaining `.env.example`.
