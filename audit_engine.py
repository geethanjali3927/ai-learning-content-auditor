import json
import logging
import uuid
from datetime import datetime, timezone

import database
from ai_verifier import GeminiClient, format_gemini_error, gemini_error_details, verify_claim
from claim_extractor import CLAIM_RESPONSE_JSON_SCHEMA, SYSTEM_PROMPT, parse_claim_response
from consistency_checker import classify_contradiction, find_related_claim_pairs
from database import fetch_all, get_connection
from retrieval_engine import ReferenceChunk, RetrievalEngine
from config import RETRIEVAL_THRESHOLD


logger = logging.getLogger(__name__)

MAX_CLAIM_BATCH_SEGMENTS = 8
MAX_CLAIM_BATCH_CHARS = 6000


class ClaimExtractionError(RuntimeError):
    """Raised when every claim-extraction batch fails."""


def _split_source_text(text: str, max_chars: int) -> list[str]:
    remaining = text.strip()
    parts = []
    while remaining:
        if len(remaining) <= max_chars:
            parts.append(remaining)
            break
        split_at = remaining.rfind(" ", 0, max_chars)
        if split_at < max_chars // 2:
            split_at = max_chars
        parts.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    return [part for part in parts if part]


def _build_claim_batches(
    rows: list,
    max_segments: int = MAX_CLAIM_BATCH_SEGMENTS,
    max_chars: int = MAX_CLAIM_BATCH_CHARS,
) -> list[list[dict]]:
    batches = []
    current_batch = []
    current_chars = 0
    for row in rows:
        row_data = dict(row)
        for part in _split_source_text(row_data.get("extracted_text") or "", max_chars):
            if current_batch and (
                len(current_batch) >= max_segments
                or current_chars + len(part) > max_chars
            ):
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append({**row_data, "extracted_text": part})
            current_chars += len(part)
    if current_batch:
        batches.append(current_batch)
    return batches


def extract_claims_for_audit(client: GeminiClient, document_id: str) -> list[dict]:
    rows = fetch_all(
        "SELECT * FROM extracted_content WHERE document_id=? ORDER BY location_number",
        (document_id,),
    )
    if not rows:
        logger.warning(
            "Claim extraction found no source segments document_id=%s",
            document_id,
        )
        return []
    batches = _build_claim_batches(rows)
    if not batches:
        logger.warning(
            "Claim extraction found no usable source text document_id=%s source_segments=%d",
            document_id,
            len(rows),
        )
        return []
    output = []
    successful_batches = 0
    failed_batches = 0
    last_error_detail = None
    for batch_number, batch in enumerate(batches, start=1):
        text = "\n\n".join(
            f"[Source: {row['location_type']} {row['location_number']}]\n{row['extracted_text']}"
            for row in batch
        )
        prompt = (
            f"{SYSTEM_PROMPT}\n\nExtract claims from the text below. "
            "Return a JSON array only.\n\n" + text
        )
        try:
            payload = client.generate_json(
                prompt,
                max_output_tokens=4096,
                response_json_schema=CLAIM_RESPONSE_JSON_SCHEMA,
            )
            raw = json.dumps(payload, ensure_ascii=False)
            parsed = parse_claim_response(raw)
            successful_batches += 1
        except Exception as exc:
            failed_batches += 1
            error_code, error_message = gemini_error_details(exc)
            last_error_detail = format_gemini_error(exc)
            logger.error(
                "Claim extraction batch failed document_id=%s batch=%d/%d "
                "error_type=%s error_code=%s error_message=%s",
                document_id,
                batch_number,
                len(batches),
                type(exc).__name__,
                error_code,
                error_message,
            )
            continue
        for claim in parsed:
            claim["document_id"] = document_id
            source_row = batch[0]
            statement = claim["original_statement"].lower()
            for candidate in batch:
                if statement and statement in candidate["extracted_text"].lower():
                    source_row = candidate
                    break
            claim["source_location"] = (
                source_row["location_type"] + " " + str(source_row["location_number"])
            )
            output.append(claim)
    logger.info(
        "Claim extraction complete document_id=%s source_segments=%d batches=%d "
        "successful_batches=%d failed_batches=%d claims=%d",
        document_id,
        len(rows),
        len(batches),
        successful_batches,
        failed_batches,
        len(output),
    )
    if successful_batches == 0 and failed_batches:
        detail = f" Last Gemini error: {last_error_detail}" if last_error_detail else ""
        raise ClaimExtractionError(
            f"Claim extraction failed for all {failed_batches} batch(es). "
            f"Check Gemini connectivity, quota, model access, and response format, then retry.{detail}"
        )
    return output


def build_reference_engine() -> RetrievalEngine:
    approved_documents = fetch_all(
        "SELECT * FROM documents WHERE reference_approved=1 "
        "AND extraction_status='Extracted'"
    )
    chunks = []
    extracted_segment_count = 0
    for document in approved_documents:
        content = fetch_all(
            "SELECT * FROM extracted_content WHERE document_id=? ORDER BY location_number",
            (document["document_id"],),
        )
        extracted_segment_count += len(content)
        for row in content:
            chunks.append(ReferenceChunk(
                text=row["extracted_text"],
                document_id=document["document_id"],
                filename=document["filename"],
                location_type=row["location_type"] or "Section",
                location_number=row["location_number"] or 0,
            ))
    engine = RetrievalEngine(chunks)
    approved_count = len(fetch_all(
        "SELECT document_id FROM documents WHERE reference_approved=1"
    ))
    logger.info(
        "Reference retrieval database=%s approved_documents=%d extracted_segments=%d valid_chunks=%d",
        database.DATABASE_PATH,
        approved_count,
        extracted_segment_count,
        len(engine.chunks),
    )
    return engine


def run_audit(document_ids: list[str]) -> str:
    if not document_ids:
        raise ValueError("Select at least one learning document.")

    approved_documents = fetch_all(
        "SELECT document_id FROM documents WHERE reference_approved=1"
    )
    if not approved_documents:
        raise RuntimeError("Please upload and approve at least one reference document.")
    reference_engine = build_reference_engine()
    if not reference_engine.chunks:
        raise RuntimeError(
            "Approved reference found, but no usable extracted text is available. "
            "Please check document extraction."
        )

    client = GeminiClient()
    if not client.client:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    audit_id = uuid.uuid4().hex
    created = datetime.now(timezone.utc).isoformat()
    all_claims = []
    with get_connection() as connection:
        connection.execute(
            "INSERT INTO audits(audit_id,created_date,status,documents_analyzed,reference_snapshot,total_claims)"
            " VALUES(?,?,?,?,?,0)",
            (audit_id, created, "Running", json.dumps(document_ids),
             json.dumps([c.filename for c in reference_engine.chunks]),
             ),
        )
        connection.commit()

    try:
        saved_claim_count = 0
        for document_id in document_ids:
            claims = extract_claims_for_audit(client, document_id)
            for claim in claims:
                claim_id = uuid.uuid4().hex
                claim["claim_id"] = claim_id
                all_claims.append(claim)
                with get_connection() as connection:
                    connection.execute(
                        "INSERT OR IGNORE INTO claims(claim_id,document_id,original_statement,topic,claim_type,source_location)"
                        " VALUES(?,?,?,?,?,?)",
                        (claim_id, document_id, claim["original_statement"], claim["topic"],
                         claim["claim_type"], claim["source_location"]),
                    )
                    connection.commit()
                saved_claim_count += 1

        saved_finding_count = 0
        for claim in all_claims:
            matches = reference_engine.retrieve(claim["original_statement"], RETRIEVAL_THRESHOLD)
            logger.info(
                "Claim evidence retrieval audit_id=%s claim_id=%s matches=%d",
                audit_id,
                claim["claim_id"],
                len(matches),
            )
            evidence = [
                {
                    "filename": chunk.filename,
                    "location_type": chunk.location_type,
                    "location_number": chunk.location_number,
                    "text": chunk.text,
                }
                for chunk, _ in matches
            ]
            verification = verify_claim(client, claim["original_statement"], evidence)
            finding_id = uuid.uuid4().hex
            evidence_json = json.dumps(evidence, ensure_ascii=False)
            with get_connection() as connection:
                connection.execute(
                    "INSERT INTO audit_findings(finding_id,audit_id,claim_id,classification,severity,"
                    "issue_category,explanation,suggested_correction,evidence_references,review_status)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (finding_id, audit_id, claim["claim_id"], verification["classification"],
                     verification["severity"], verification["classification"],
                     verification["explanation"], verification["suggested_correction"],
                     evidence_json, "Unreviewed"),
                )
                connection.commit()
            saved_finding_count += 1

        for left, right, _ in find_related_claim_pairs(all_claims):
            comparison = classify_contradiction(client, left["original_statement"], right["original_statement"])
            if comparison["contradictory"]:
                finding_id = uuid.uuid4().hex
                with get_connection() as connection:
                    connection.execute(
                        "INSERT INTO audit_findings(finding_id,audit_id,claim_id,classification,severity,"
                        "issue_category,explanation,suggested_correction,evidence_references,review_status)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (finding_id, audit_id, left["claim_id"], "Contradicted", "High",
                         "Cross-Document Contradiction", comparison["explanation"], None,
                         json.dumps([{
                             "statement": right["original_statement"],
                             "claim_id": right["claim_id"],
                         }]), "Unreviewed"),
                    )
                    connection.commit()
                saved_finding_count += 1

        with get_connection() as connection:
            connection.execute(
                "UPDATE audits SET status='Completed', total_claims=? WHERE audit_id=?",
                (len(all_claims), audit_id),
            )
            connection.commit()
        logger.info(
            "Audit completed audit_id=%s documents=%d claims=%d saved_claims=%d findings=%d",
            audit_id,
            len(document_ids),
            len(all_claims),
            saved_claim_count,
            saved_finding_count,
        )
        return audit_id
    except Exception as exc:
        with get_connection() as connection:
            connection.execute("UPDATE audits SET status=? WHERE audit_id=?", (f"Failed: {exc}", audit_id))
            connection.commit()
        raise
