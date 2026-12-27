

import logging

import streamlit as st

from config import BASE_DIR
from database import DatabaseInitializationError, fetch_all, initialize_database

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="AI Learning Content Auditor",
    page_icon=":material/shield:",
    layout="wide",
)

try:
    initialize_database()
except DatabaseInitializationError as exc:
    logger.exception("Application database startup failed")
    st.error(str(exc))
    st.stop()

css_path = BASE_DIR / "assets" / "style.css"
if css_path.is_file():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.markdown('<div class="app-header"><div><h1>AI Learning Content Consistency & Hallucination Auditor</h1><p>Evidence-grounded review for educational content</p></div></div>', unsafe_allow_html=True)

documents = fetch_all("SELECT * FROM documents")
claims = fetch_all("SELECT * FROM claims")
audits = fetch_all("SELECT * FROM audits")
findings = fetch_all("SELECT * FROM audit_findings")

counts = {
    "Documents": len(documents),
    "Claims Extracted": len(claims),
    "Audits": len(audits),
    "Open Findings": len([f for f in findings if f["review_status"] != "Reviewed"]),
    "Supported": len([f for f in findings if f["classification"] == "Supported"]),
    "Contradictions": len([f for f in findings if f["classification"] == "Contradicted"]),
    "Insufficient Evidence": len([f for f in findings if f["classification"] == "Insufficient Evidence"]),
    "High Severity": len([f for f in findings if f["severity"] == "High"]),
}

cols = st.columns(4)
for index, (label, value) in enumerate(counts.items()):
    cols[index % 4].metric(label, value)

st.divider()
left, right = st.columns([2, 1])
with left:
    st.subheader("Recent audits")
    if audits:
        st.dataframe(sorted(audits, key=lambda row: row["created_date"], reverse=True)[:10], use_container_width=True)
    else:
        st.info("No audits have been run yet.")
with right:
    st.subheader("Audit workflow")
    st.markdown("""
    1. Upload learning materials  
    2. Add approved reference documents  
    3. Run the AI audit  
    4. Review and export findings
    """)
