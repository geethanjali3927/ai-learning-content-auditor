import hashlib
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from docx import Document
import fitz
from pptx import Presentation
from google.genai import errors, types

import audit_engine
import claim_extractor
import config
import database
import document_processor
import report_generator
from ai_verifier import GeminiClient, GeminiRequestError, verify_claim
from consistency_checker import classify_contradiction, classify_contradictions_batch
from retrieval_engine import ReferenceChunk, RetrievalEngine


class MockGemini:
    def __init__(self, payload):
        self.payload = payload

    def generate_json(self, prompt, **kwargs):
        return self.payload


class DocumentAndValidationTests(unittest.TestCase):
    def test_pdf_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            pdf = fitz.open()
            page = pdf.new_page()
            page.insert_text((72, 72), "Amazon S3 is an object storage service.")
            pdf.save(path)
            pdf.close()
            segments = document_processor.extract_pdf(path)
            self.assertTrue(segments)
            self.assertEqual(segments[0]["location_type"], "Page")

    def test_pptx_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pptx"
            presentation = Presentation()
            slide = presentation.slides.add_slide(presentation.slide_layouts[1])
            slide.shapes.title.text = "S3 Overview"
            slide.placeholders[1].text = "Amazon S3 is an object storage service."
            presentation.save(path)
            segments = document_processor.extract_pptx(path)
            self.assertTrue(segments)
            self.assertEqual(segments[0]["location_type"], "Slide")

    def test_docx_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.docx"
            document = Document()
            document.add_heading("AWS Storage", level=1)
            document.add_paragraph("Amazon S3 is a relational database service.")
            document.save(path)
            segments = document_processor.extract_docx(path)
            self.assertTrue(segments)
            self.assertIn("relational database", segments[0]["text"])

    def test_file_validation_and_safe_name(self):
        valid, _ = document_processor.validate_upload("AWS Lab Manual.docx", 1024)
        self.assertTrue(valid)
        valid, _ = document_processor.validate_upload("malware.exe", 1024)
        self.assertFalse(valid)
        valid, _ = document_processor.validate_upload("large.pdf", 26 * 1024 * 1024)
        self.assertFalse(valid)
        self.assertNotIn("/", document_processor.safe_filename("../bad.pdf"))

    def test_duplicate_hash_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "one.txt"
            path.write_bytes(b"same content")
            first = document_processor.file_hash(path)
            second = hashlib.sha256(b"same content").hexdigest()
            self.assertEqual(first, second)


class DeploymentConfigurationTests(unittest.TestCase):
    def test_streamlit_secret_takes_precedence_over_environment_setting(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "old-environment-value"}):
            with patch("config._streamlit_secret", return_value="new-cloud-secret"):
                value = config._setting("GEMINI_API_KEY", "")
        self.assertEqual(value, "new-cloud-secret")
        self.assertEqual(config.SETTING_SOURCES["GEMINI_API_KEY"], "Streamlit Secrets")

    def test_environment_is_fallback_when_streamlit_secret_is_missing(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "environment-value"}, clear=True):
            with patch("config._streamlit_secret", return_value=None):
                value = config._setting("GEMINI_API_KEY", "")
        self.assertEqual(value, "environment-value")
        self.assertEqual(config.SETTING_SOURCES["GEMINI_API_KEY"], "environment")


class RetrievalAndClaimTests(unittest.TestCase):
    def test_gemini_timeout_is_configured_on_client(self):
        sdk_client = Mock()
        sdk_client.models.generate_content.return_value = SimpleNamespace(text="[]")
        with (
            patch("ai_verifier.genai.Client", return_value=sdk_client) as client_factory,
            patch("database.reserve_gemini_request", return_value=0),
        ):
            client = GeminiClient(api_key="test-key", model="test-model")
            self.assertEqual(client.generate_json("return json"), [])

        options = client_factory.call_args.kwargs["http_options"]
        self.assertGreater(options.timeout, 0)
        sdk_client.models.generate_content.assert_called_once()
        self.assertNotIn(
            "http_options",
            sdk_client.models.generate_content.call_args.kwargs,
        )

    def test_gemini_connection_checks_model_and_parses_minimal_json(self):
        model = types.Model(
            name="models/gemini-flash-latest",
            display_name="Gemini Flash",
            supported_actions=["generateContent"],
        )
        models_api = Mock()
        models_api.list.return_value = [model]
        models_api.generate_content.return_value = SimpleNamespace(
            text='{"status":"ok"}',
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
        sdk_client = SimpleNamespace(models=models_api)

        with (
            patch("ai_verifier.genai.Client", return_value=sdk_client),
            patch("database.reserve_gemini_request", return_value=0),
        ):
            client = GeminiClient(api_key="test-key", model="gemini-flash-latest")
            available_model = client.test_connection()

        self.assertEqual(available_model, "models/gemini-flash-latest")
        models_api.list.assert_called_once()
        models_api.generate_content.assert_called_once()
        request_config = models_api.generate_content.call_args.kwargs["config"]
        self.assertEqual(request_config.max_output_tokens, 64)
        self.assertEqual(request_config.response_mime_type, "application/json")
        self.assertEqual(request_config.response_json_schema, {
            "type": "object",
            "properties": {"status": {"type": "string", "enum": ["ok"]}},
            "required": ["status"],
        })

    def test_gemini_connection_reports_unavailable_model(self):
        models_api = Mock()
        models_api.list.return_value = [
            types.Model(name="models/gemini-2.5-flash", supported_actions=["generateContent"])
        ]
        sdk_client = SimpleNamespace(models=models_api)

        with (
            patch("ai_verifier.genai.Client", return_value=sdk_client),
            patch("database.reserve_gemini_request", return_value=0),
        ):
            client = GeminiClient(api_key="test-key", model="gemini-flash-latest")
            with self.assertRaisesRegex(GeminiRequestError, "not available") as raised:
                client.test_connection()

        self.assertIn("gemini-2.5-flash", raised.exception.safe_message)
        models_api.generate_content.assert_not_called()

    def test_gemini_401_is_sanitized_and_not_retried(self):
        fake_key = "AIzaSyThisIsOnlyATestCredentialValue000"
        api_error = errors.APIError(
            401,
            {"error": {"message": f"API key not valid: {fake_key}"}},
        )
        models_api = Mock()
        models_api.list.return_value = [
            types.Model(name="models/gemini-flash-latest", supported_actions=["generateContent"])
        ]
        models_api.generate_content.side_effect = api_error
        sdk_client = SimpleNamespace(models=models_api)

        with (
            patch("ai_verifier.genai.Client", return_value=sdk_client),
            patch("database.reserve_gemini_request", return_value=0),
        ):
            client = GeminiClient(api_key=fake_key, model="gemini-flash-latest")
            with self.assertRaises(GeminiRequestError) as raised:
                client.test_connection()

        self.assertEqual(raised.exception.status_code, 401)
        self.assertNotIn(fake_key, str(raised.exception))
        self.assertIn("[REDACTED]", str(raised.exception))
        models_api.generate_content.assert_called_once()

    def test_daily_quota_429_is_not_retried_and_is_marked_for_the_day(self):
        api_error = errors.APIError(
            429,
            {"error": {
                "message": "Free tier requests per day limit exceeded.",
                "status": "RESOURCE_EXHAUSTED",
            }},
        )
        sdk_client = Mock()
        sdk_client.models.generate_content.side_effect = api_error
        with (
            patch("ai_verifier.genai.Client", return_value=sdk_client),
            patch("database.reserve_gemini_request", return_value=0),
            patch("database.mark_gemini_daily_quota_exhausted") as mark_exhausted,
        ):
            client = GeminiClient(api_key="test-key", model="test-model")
            with self.assertRaises(GeminiRequestError) as raised:
                client.generate_json("return JSON")

        self.assertTrue(raised.exception.daily_quota_exhausted)
        sdk_client.models.generate_content.assert_called_once()
        mark_exhausted.assert_called_once()

    def test_truncated_gemini_response_is_reported_without_parsing_partial_json(self):
        sdk_client = Mock()
        sdk_client.models.generate_content.return_value = SimpleNamespace(
            text='[{"original_statement":',
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)],
        )
        with (
            patch("ai_verifier.genai.Client", return_value=sdk_client),
            patch("database.reserve_gemini_request", return_value=0),
        ):
            client = GeminiClient(api_key="test-key", model="test-model")
            with self.assertRaisesRegex(GeminiRequestError, "truncated"):
                client.generate_json("return json", max_output_tokens=16)

        sdk_client.models.generate_content.assert_called_once()

    def test_batch_verification_uses_one_api_request_for_multiple_claims(self):
        entries = [
            {
                "claim_id": "claim-1",
                "statement": "S3 stores objects in buckets.",
                "evidence": [{
                    "evidence_id": "E1",
                    "filename": "approved.pdf",
                    "location_type": "Page",
                    "location_number": 1,
                    "text": "S3 stores data as objects in buckets.",
                }],
            },
            {
                "claim_id": "claim-2",
                "statement": "S3 is a relational database.",
                "evidence": [{
                    "evidence_id": "E1",
                    "filename": "approved.pdf",
                    "location_type": "Page",
                    "location_number": 1,
                    "text": "S3 stores data as objects in buckets.",
                }],
            },
        ]
        sdk_client = Mock()
        sdk_client.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps([
                {
                    "claim_id": item["claim_id"],
                    "classification": "Supported" if index == 0 else "Contradicted",
                    "severity": "Low" if index == 0 else "High",
                    "explanation": "Based on the supplied passage.",
                    "suggested_correction": "",
                    "evidence_ids": ["E1"],
                }
                for index, item in enumerate(entries)
            ]),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

        with (
            patch("ai_verifier.genai.Client", return_value=sdk_client),
            patch("database.reserve_gemini_request", return_value=0),
        ):
            client = GeminiClient(api_key="test-key", model="test-model")
            results = audit_engine.verify_claims_batch(client, entries)

        self.assertEqual(set(results), {"claim-1", "claim-2"})
        self.assertEqual(results["claim-2"]["classification"], "Contradicted")
        self.assertEqual(results["claim-2"]["evidence_ids"], ["E1"])
        sdk_client.models.generate_content.assert_called_once()

    def test_batch_verification_downgrades_uncited_positive_claim(self):
        sdk_client = Mock()
        sdk_client.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps([{
                "claim_id": "claim-1",
                "classification": "Supported",
                "severity": "Low",
                "explanation": "Looks true.",
                "suggested_correction": "An ungrounded correction.",
                "evidence_ids": ["not-provided"],
            }]),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
        entries = [{
            "claim_id": "claim-1",
            "statement": "S3 stores objects.",
            "evidence": [{"evidence_id": "E1", "text": "S3 stores objects."}],
        }]

        with (
            patch("ai_verifier.genai.Client", return_value=sdk_client),
            patch("database.reserve_gemini_request", return_value=0),
        ):
            results = audit_engine.verify_claims_batch(
                GeminiClient(api_key="test-key", model="test-model"),
                entries,
            )

        self.assertEqual(results["claim-1"]["classification"], "Insufficient Evidence")
        self.assertEqual(results["claim-1"]["evidence_ids"], [])
        self.assertIsNone(results["claim-1"]["suggested_correction"])

    def test_tfidf_retrieval_and_metadata(self):
        chunks = [
            ReferenceChunk("Amazon S3 is an object storage service in buckets.",
                           "doc-1", "approved.docx", "Page", 1),
            ReferenceChunk("EC2 provides virtual server instances.",
                           "doc-2", "ec2.docx", "Page", 2),
        ]
        engine = RetrievalEngine(chunks)
        matches = engine.retrieve("Is Amazon S3 object storage?", threshold=0.0)
        self.assertTrue(matches)
        chunk, score = matches[0]
        self.assertEqual(chunk.filename, "approved.docx")
        self.assertEqual(chunk.location_number, 1)

    def test_retrieval_keeps_nonempty_text_and_ignores_blank_chunks(self):
        chunks = [
            ReferenceChunk("Amazon S3 stores objects in buckets.",
                           "doc-1", "approved.pdf", "Page", 1),
            ReferenceChunk(" \n ", "doc-2", "blank.pdf", "Page", 2),
        ]
        engine = RetrievalEngine(chunks)
        matches = engine.retrieve("S3 objects", threshold=0.0)
        self.assertEqual(len(engine.chunks), 1)
        self.assertTrue(matches)
        self.assertEqual(matches[0][0].filename, "approved.pdf")

    def test_claim_batching_splits_large_source_segments_within_character_limit(self):
        source_text = "Claim sentence. " * 1000
        batches = audit_engine._build_claim_batches(
            [{
                "location_type": "Page",
                "location_number": 1,
                "extracted_text": source_text,
            }],
            max_chars=2000,
        )

        self.assertGreater(len(batches), 1)
        self.assertTrue(all(
            sum(len(row["extracted_text"]) for row in batch) <= 2000
            for batch in batches
        ))

    def test_claim_response_parsing(self):
        raw = json.dumps([
            {"claim_id": "1", "original_statement": "Python lists are mutable.",
             "topic": "Python", "claim_type": "Technical Claim"},
            {"original_statement": "short"},
        ])
        claims = claim_extractor.parse_claim_response(raw)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["topic"], "Python")

    def test_claim_parser_normalizes_unknown_claim_type(self):
        claims = claim_extractor.parse_claim_response(json.dumps([{
            "original_statement": "Amazon S3 stores objects in buckets.",
            "claim_type": "Unexpected Type",
        }]))
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["claim_type"], "Technical Claim")

    def test_contradiction_classification(self):
        mock = MockGemini({
            "contradictory": True,
            "equivalent": False,
            "explanation": "One says mutable and the other says immutable.",
        })
        mock.payload = [{
            "pair_id": "0",
            **mock.payload,
        }]
        result = classify_contradiction(mock, "Python lists are mutable.",
                                       "Python lists cannot be modified.")
        self.assertTrue(result["contradictory"])

    def test_related_claim_pairs_are_compared_in_one_batch_request(self):
        pairs = [
            (
                {"document_id": "doc-a", "original_statement": "S3 stores objects."},
                {"document_id": "doc-b", "original_statement": "S3 stores records in tables."},
                0.8,
            ),
            (
                {"document_id": "doc-c", "original_statement": "S3 data is stored in buckets."},
                {"document_id": "doc-d", "original_statement": "S3 data is stored in objects."},
                0.5,
            ),
        ]
        sdk_client = Mock()
        sdk_client.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps([
                {
                    "pair_id": "0",
                    "contradictory": True,
                    "equivalent": False,
                    "explanation": "The storage models conflict.",
                },
                {
                    "pair_id": "1",
                    "contradictory": False,
                    "equivalent": True,
                    "explanation": "The statements are compatible.",
                },
            ]),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
        with (
            patch("ai_verifier.genai.Client", return_value=sdk_client),
            patch("database.reserve_gemini_request", return_value=0),
        ):
            results = classify_contradictions_batch(
                GeminiClient(api_key="test-key", model="test-model"),
                pairs,
            )

        self.assertEqual(len(results), 2)
        self.assertTrue(results[0]["contradictory"])
        self.assertFalse(results[1]["contradictory"])
        sdk_client.models.generate_content.assert_called_once()

    def test_insufficient_evidence_handling(self):
        result = verify_claim(MockGemini({}), "Unrelated claim", [])
        self.assertEqual(result["classification"], "Insufficient Evidence")
        self.assertIsNone(result["suggested_correction"])


class DatabaseAndReportTests(unittest.TestCase):
    def test_sqlite_operations(self):
        database.initialize_database()
        database.execute(
            "INSERT OR IGNORE INTO documents(document_id,filename,stored_filename,document_type,"
            "upload_date,file_hash,reference_approved,extraction_status)"
            " VALUES(?,?,?,?,?,?,?,?)",
            ("test-doc", "test.pdf", "test.pdf", "pdf", "2026-01-01", "test-hash", 0, "Extracted"),
        )
        rows = database.fetch_all("SELECT * FROM documents WHERE document_id=?", ("test-doc",))
        self.assertTrue(rows)
        database.execute("DELETE FROM documents WHERE document_id=?", ("test-doc",))

    def test_csv_report_generation_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            pass
        csv_text = report_generator.to_csv("missing-audit")
        self.assertIsInstance(csv_text, str)


class ReferenceAuditRegressionTests(unittest.TestCase):
    @contextmanager
    def isolated_database(self):
        with tempfile.TemporaryDirectory() as directory:
            original_path = database.DATABASE_PATH
            database.DATABASE_PATH = Path(directory) / "auditor.db"
            try:
                database.initialize_database()
                yield
            finally:
                database.DATABASE_PATH = original_path

    @staticmethod
    def add_document(document_id, filename, approved, status="Extracted"):
        database.execute(
            "INSERT INTO documents(document_id,filename,stored_filename,document_type,upload_date,"
            "file_hash,reference_approved,extraction_status,extraction_message)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (
                document_id, filename, filename, "pdf", "2026-12-24",
                f"hash-{document_id}", int(approved), status, "",
            ),
        )

    @staticmethod
    def add_content(document_id, text, content_id):
        database.execute(
            "INSERT INTO extracted_content(content_id,document_id,location_type,location_number,"
            "section_heading,extracted_text) VALUES(?,?,?,?,?,?)",
            (content_id, document_id, "Page", 1, None, text),
        )

    def test_request_guard_enforces_minute_and_daily_limits(self):
        with self.isolated_database():
            with (
                patch.object(database, "GEMINI_RPM_LIMIT", 1),
                patch.object(database, "GEMINI_RPD_LIMIT", 20),
            ):
                self.assertEqual(
                    database.reserve_gemini_request("test-model", now=100000),
                    0,
                )
                self.assertGreater(
                    database.reserve_gemini_request("test-model", now=100000),
                    0,
                )

            with patch.object(database, "GEMINI_RPD_LIMIT", 0):
                with self.assertRaisesRegex(
                    database.GeminiRateLimitError, "daily request limit reached"
                ):
                    database.reserve_gemini_request("test-model", now=100001)

    def test_reference_engine_uses_only_approved_extracted_content(self):
        with self.isolated_database():
            self.add_document("approved", "approved.pdf", True)
            self.add_content("approved", "Amazon S3 is object storage.", "approved-content")
            self.add_document("learning", "learning.pdf", False)
            self.add_content("learning", "Unapproved text must not be evidence.", "learning-content")
            self.add_document("pending", "pending.pdf", True, "Processing")
            self.add_content("pending", "Pending reference must not be indexed.", "pending-content")
            self.add_document("blank", "blank.pdf", True)
            self.add_content("blank", "  ", "blank-content")

            engine = audit_engine.build_reference_engine()
            matches = engine.retrieve("Amazon S3 object storage", threshold=0.0)

            self.assertEqual(len(engine.chunks), 1)
            self.assertEqual(engine.chunks[0].document_id, "approved")
            self.assertEqual(matches[0][0].filename, "approved.pdf")

    def test_reference_reextraction_persists_missing_content(self):
        with self.isolated_database(), tempfile.TemporaryDirectory() as directory:
            reference_dir = Path(directory) / "references"
            reference_dir.mkdir()
            pdf_path = reference_dir / "approved.pdf"
            pdf = fitz.open()
            page = pdf.new_page()
            page.insert_text((72, 72), "Approved practice reference about S3 object storage.")
            pdf.save(pdf_path)
            pdf.close()
            self.add_document("approved", "approved.pdf", True)

            with patch.object(document_processor, "REFERENCE_DIR", reference_dir):
                count = document_processor.reextract_document("approved")

            rows = database.fetch_all(
                "SELECT extracted_text FROM extracted_content WHERE document_id=?",
                ("approved",),
            )
            document = database.fetch_all(
                "SELECT extraction_status FROM documents WHERE document_id=?",
                ("approved",),
            )[0]
            self.assertGreater(count, 0)
            self.assertEqual(len(rows), count)
            self.assertEqual(document["extraction_status"], "Extracted")
            self.assertTrue(audit_engine.build_reference_engine().chunks)

    def test_missing_reference_errors_are_distinct(self):
        with self.isolated_database():
            with self.assertRaisesRegex(
                RuntimeError, "Please upload and approve at least one reference document"
            ):
                audit_engine.run_audit(["learning"])

            self.add_document("approved", "approved.pdf", True)
            with self.assertRaisesRegex(
                RuntimeError,
                "Approved reference found, but no usable extracted text is available",
            ):
                audit_engine.run_audit(["learning"])

    def test_mocked_audit_sends_retrieved_evidence_and_saves_result(self):
        class MockAuditGemini:
            client = object()
            model = "test-model"

            def __init__(self, audit_id):
                self.audit_id = audit_id
                self.prompts = []

            def generate_json(self, prompt, **kwargs):
                database.reserve_gemini_request("test-model", self.audit_id)
                self.prompts.append(prompt)
                if "Extract claims from the text below." in prompt:
                    return [
                        {
                            "claim_id": "generated-claim-1",
                            "original_statement": "Amazon S3 is a relational database service.",
                            "topic": "Amazon S3",
                            "claim_type": "Definition",
                        },
                        {
                            "claim_id": "generated-claim-2",
                            "original_statement": "Amazon S3 stores data as objects.",
                            "topic": "Amazon S3",
                            "claim_type": "Technical Claim",
                        },
                    ]
                if "Verify each item independently." in prompt:
                    entries = json.loads(prompt.split("INPUT:\n", 1)[1])
                    return [
                        {
                            "claim_id": entry["claim_id"],
                            "classification": "Contradicted" if index == 0 else "Supported",
                            "severity": "High" if index == 0 else "Low",
                            "explanation": "The approved reference identifies S3 as object storage.",
                            "suggested_correction": "Amazon S3 is an object storage service.",
                            "evidence_ids": [
                                evidence["evidence_id"] for evidence in entry["evidence"]
                            ],
                        }
                        for index, entry in enumerate(entries)
                    ]
                self.fail("Unexpected Gemini request in single-document audit.")

        with self.isolated_database():
            self.add_document("learning", "AWS_Learning_Material_TEST.pdf", False)
            self.add_content(
                "learning",
                "Amazon S3 is a relational database service.",
                "learning-content",
            )
            self.add_document("reference", "AWS_Approved_Reference_TEST.pdf", True)
            self.add_content(
                "reference",
                "Amazon S3 is an object storage service that stores data as objects within buckets.",
                "reference-content",
            )
            clients = []

            def create_client(audit_id):
                client = MockAuditGemini(audit_id)
                clients.append(client)
                return client

            with patch.object(audit_engine, "GeminiClient", side_effect=create_client):
                audit_id = audit_engine.run_audit(["learning"])
                cached_audit_id = audit_engine.run_audit(["learning"])

            self.assertTrue(any(
                "Verify each item independently." in prompt
                and "Amazon S3 is an object storage service" in prompt
                for prompt in clients[0].prompts
            ))
            audit = database.fetch_all(
                "SELECT status,total_claims FROM audits WHERE audit_id=?",
                (audit_id,),
            )[0]
            findings = database.fetch_all(
                "SELECT classification,evidence_references FROM audit_findings WHERE audit_id=?",
                (audit_id,),
            )
            self.assertEqual(audit["status"], "Completed")
            self.assertEqual(audit["total_claims"], 2)
            self.assertEqual(findings[0]["classification"], "Contradicted")
            self.assertIn("AWS_Approved_Reference_TEST.pdf", findings[0]["evidence_references"])
            self.assertEqual(
                database.fetch_all(
                    "SELECT api_request_count FROM audits WHERE audit_id=?",
                    (audit_id,),
                )[0]["api_request_count"],
                2,
            )
            self.assertEqual(
                database.fetch_all(
                    "SELECT api_request_count FROM audits WHERE audit_id=?",
                    (cached_audit_id,),
                )[0]["api_request_count"],
                1,
            )
            self.assertEqual(len(clients[0].prompts), 2)
            self.assertEqual(len(clients[1].prompts), 1)

    def test_empty_claim_response_completes_with_zero_claims(self):
        class EmptyClaimGemini:
            client = object()

            def generate_json(self, prompt, **kwargs):
                if "Extract claims from the text below." in prompt:
                    return []
                self.fail("No claim verification should run for an empty claim response.")

        with self.isolated_database():
            self.add_document("learning", "learning.pdf", False)
            self.add_content("learning", "This page has no factual claims.", "learning-content")
            self.add_document("reference", "approved.pdf", True)
            self.add_content("reference", "Approved reference passage.", "reference-content")

            with patch.object(audit_engine, "GeminiClient", return_value=EmptyClaimGemini()):
                audit_id = audit_engine.run_audit(["learning"])

            audit = database.fetch_all(
                "SELECT status,total_claims FROM audits WHERE audit_id=?",
                (audit_id,),
            )[0]
            self.assertEqual(audit["status"], "Completed")
            self.assertEqual(audit["total_claims"], 0)
            self.assertEqual(
                database.fetch_all(
                    "SELECT claim_id FROM claims WHERE document_id=?",
                    ("learning",),
                ),
                [],
            )
            self.assertEqual(
                database.fetch_all(
                    "SELECT finding_id FROM audit_findings WHERE audit_id=?",
                    (audit_id,),
                ),
                [],
            )

    def test_claim_extraction_api_error_fails_audit_instead_of_succeeding_empty(self):
        class FailingGemini:
            client = object()

            def generate_json(self, prompt, **kwargs):
                raise RuntimeError("mock Gemini API failure")

        with self.isolated_database():
            self.add_document("learning", "learning.pdf", False)
            self.add_content("learning", "Amazon S3 stores objects in buckets.", "learning-content")
            self.add_document("reference", "approved.pdf", True)
            self.add_content("reference", "Amazon S3 is object storage.", "reference-content")

            with patch.object(audit_engine, "GeminiClient", return_value=FailingGemini()):
                with self.assertRaisesRegex(
                    audit_engine.ClaimExtractionError,
                    "failed for all 1 batch",
                ):
                    audit_engine.run_audit(["learning"])

            audit = database.fetch_all(
                "SELECT status,total_claims FROM audits ORDER BY created_date DESC LIMIT 1"
            )[0]
            self.assertTrue(audit["status"].startswith("Failed:"))
            self.assertEqual(audit["total_claims"], 0)
            self.assertEqual(
                database.fetch_all("SELECT claim_id FROM claims WHERE document_id=?", ("learning",)),
                [],
            )


if __name__ == "__main__":
    unittest.main()
