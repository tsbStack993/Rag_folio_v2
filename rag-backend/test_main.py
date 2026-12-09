import json
import os
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")
os.environ.setdefault("AUTH_SECRET", "unit-test-signing-secret-long-enough")

import main
import rag_service
import ingest_documents


class ApiHelpersTest(unittest.TestCase):
    def test_maps_nested_database_columns_to_camel_case(self) -> None:
        self.assertEqual(
            main.snake_to_camel(
                {
                    "vector_collection_name": "collection",
                    "rag_metadata": {"token_count": 12},
                }
            ),
            {
                "vectorCollectionName": "collection",
                "ragMetadata": {"tokenCount": 12},
            },
        )

    def test_password_hash_verifies_only_the_original_password(self) -> None:
        encoded = main.hash_password("a strong password")
        self.assertTrue(main.verify_password("a strong password", encoded))
        self.assertFalse(main.verify_password("a different password", encoded))

    def test_signed_token_round_trips_and_rejects_tampering(self) -> None:
        user_id = uuid4()
        token = main.encode_token(user_id)
        self.assertEqual(main.decode_token(token), user_id)
        with self.assertRaises(main.HTTPException):
            main.decode_token(token + "tampered")

    def test_session_request_accepts_frontend_camel_case_id(self) -> None:
        subject_id = uuid4()
        request = main.CreateSession.model_validate({"subjectId": str(subject_id)})
        self.assertEqual(request.subject_id, UUID(str(subject_id)))

    def test_sse_event_encodes_nested_uuids_and_datetimes(self) -> None:
        message_id = uuid4()
        session_id = uuid4()
        chunk_id = uuid4()
        created_at = datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc)

        event = main.sse_event(
            {
                "type": "sources",
                "sources": [{"id": chunk_id}],
                "userMessage": {
                    "id": message_id,
                    "session_id": session_id,
                    "created_at": created_at,
                },
            }
        )

        self.assertTrue(event.startswith("data: "))
        payload = json.loads(event.removeprefix("data: ").strip())
        self.assertEqual(payload["sources"][0]["id"], str(chunk_id))
        self.assertEqual(payload["userMessage"]["id"], str(message_id))
        self.assertEqual(payload["userMessage"]["session_id"], str(session_id))
        self.assertEqual(
            payload["userMessage"]["created_at"],
            "2026-09-30T12:00:00+00:00",
        )

    def test_sse_sources_include_snippet_and_first_markdown_heading(self) -> None:
        source = main.citation_from_chunk(
            {
                "id": uuid4(),
                "title": "Cloud textbook",
                "page": 7,
                "score": 0.25,
                "content": "Lead text.\n## IaaS audience\nMore detail.\n### Later heading",
            }
        )

        payload = json.loads(
            main.sse_event({"type": "sources", "sources": [source]})
            .removeprefix("data: ")
            .strip()
        )

        self.assertEqual(
            payload["sources"][0]["snippet"],
            "Lead text.\n## IaaS audience\nMore detail.\n### Later heading",
        )
        self.assertEqual(payload["sources"][0]["heading"], "IaaS audience")

    def test_api_exposes_requested_resource_endpoints(self) -> None:
        spec = main.fastapi_app.openapi()
        paths = set(spec["paths"])
        self.assertTrue(
            {
                "/api/v1/subjects",
                "/api/v1/subjects/{subject_id}/summarize",
                "/api/v1/subjects/{subject_id}/quiz",
                "/api/v1/auth/register",
                "/api/v1/auth/login",
                "/api/v1/auth/me",
                "/api/v1/chat-sessions",
                "/api/v1/chat-sessions/{session_id}/messages",
                "/api/v1/chats/{session_id}/stream",
            }.issubset(paths)
        )
        self.assertIn("HTTPBearer", spec["components"]["securitySchemes"])
        self.assertIn(
            "text/event-stream",
            spec["paths"]["/api/v1/chats/{session_id}/stream"]["post"]["responses"]["200"][
                "content"
            ],
        )

    def test_summarize_endpoint_returns_structured_markdown_for_subject_chunks(self) -> None:
        subject_id = uuid4()
        token = main.encode_token(uuid4())
        connection = MagicMock()
        connection.execute.return_value.fetchone.return_value = {"id": subject_id}
        chunks = [
            {
                "id": str(uuid4()),
                "title": "Cloud textbook",
                "page": 7,
                "score": 0.25,
                "content": "Cloud service models describe different levels of managed infrastructure.",
            }
        ]
        summary = (
            "# Cloud service models\n\n"
            "## Key Concepts\nIaaS, PaaS, and SaaS.\n\n"
            "## Core Definitions\nIaaS provides infrastructure resources.\n\n"
            "## Architecture Highlights\nThe provider manages more at each service level.\n\n"
            "## Common Use Cases\nUse each model according to control and management needs."
        )
        with (
            patch("main.check_database_connection"),
            patch("main.database") as database_mock,
            patch("main.rag_service.embed_query", new_callable=AsyncMock) as embed_query,
            patch("main.rag_service.retrieve_top_chunks", return_value=chunks) as retrieve,
            patch(
                "main.rag_service.generate_study_summary",
                new_callable=AsyncMock,
                return_value=summary,
            ) as generate_summary,
        ):
            database_mock.return_value.__enter__.return_value = connection
            embed_query.return_value = [0.0] * 768
            with TestClient(main.app) as client:
                response = client.post(
                    f"/api/v1/subjects/{subject_id}/summarize",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"topic": "Cloud service models"},
                )

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertIn("## Key Concepts", payload["summary"])
        self.assertIn("## Common Use Cases", payload["summary"])
        self.assertEqual(payload["sources"][0]["title"], "Cloud textbook")
        retrieve.assert_called_once_with(
            connection,
            str(subject_id),
            [0.0] * 768,
            query_text="Cloud service models",
            top_k=10,
        )
        generate_summary.assert_awaited_once_with("Cloud service models", chunks)

    def test_quiz_endpoint_returns_five_valid_mcqs_for_subject_chunks(self) -> None:
        subject_id = uuid4()
        token = main.encode_token(uuid4())
        connection = MagicMock()
        connection.execute.return_value.fetchone.return_value = {"id": subject_id}
        chunks = [
            {
                "id": str(uuid4()),
                "title": "Cloud textbook",
                "page": 7,
                "score": 0.25,
                "content": "Cloud service models describe different levels of managed infrastructure.",
            }
        ]
        questions = [
            {
                "question": f"Question {number}?",
                "options": {
                    "A": "Option A",
                    "B": "Option B",
                    "C": "Option C",
                    "D": "Option D",
                },
                "answer": "A",
                "explanation": "The excerpt explains this point. [Source 1, p. 7]",
                "source": {
                    "id": chunks[0]["id"],
                    "title": "Cloud textbook",
                    "page": 7,
                },
            }
            for number in range(1, 6)
        ]
        with (
            patch("main.check_database_connection"),
            patch("main.database") as database_mock,
            patch("main.rag_service.embed_query", new_callable=AsyncMock) as embed_query,
            patch("main.rag_service.retrieve_top_chunks", return_value=chunks),
            patch(
                "main.rag_service.generate_study_quiz",
                new_callable=AsyncMock,
                return_value=questions,
            ) as generate_quiz,
        ):
            database_mock.return_value.__enter__.return_value = connection
            embed_query.return_value = [0.0] * 768
            with TestClient(main.app) as client:
                response = client.post(
                    f"/api/v1/subjects/{subject_id}/quiz",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"topic": "Cloud service models", "mode": "mcq"},
                )

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["mode"], "mcq")
        self.assertEqual(len(payload["questions"]), 5)
        for question in payload["questions"]:
            self.assertEqual(set(question["options"]), {"A", "B", "C", "D"})
            self.assertIn(question["answer"], {"A", "B", "C", "D"})
            self.assertIn("[Source", question["explanation"])
            self.assertEqual(question["source"]["id"], chunks[0]["id"])
        generate_quiz.assert_awaited_once_with("Cloud service models", chunks, "mcq")

    def test_quiz_topic_with_no_matches_falls_back_to_subject_chunks(self) -> None:
        subject_id = uuid4()
        token = main.encode_token(uuid4())
        connection = MagicMock()
        connection.execute.return_value.fetchone.return_value = {"id": subject_id}
        chunks = [
            {
                "id": str(uuid4()),
                "title": "Cloud textbook",
                "page": 7,
                "score": 0.0,
                "content": "Cloud resources can be delivered through multiple service models.",
            }
        ]
        questions = [
            {
                "question": f"Question {number}?",
                "options": {
                    "A": "Option A",
                    "B": "Option B",
                    "C": "Option C",
                    "D": "Option D",
                },
                "answer": "A",
                "explanation": "The excerpt supports this answer.",
                "source": {
                    "id": chunks[0]["id"],
                    "title": "Cloud textbook",
                    "page": 7,
                },
            }
            for number in range(1, 6)
        ]
        with (
            patch("main.check_database_connection"),
            patch("main.database") as database_mock,
            patch("main.rag_service.embed_query", new_callable=AsyncMock) as embed_query,
            patch("main.rag_service.retrieve_top_chunks", return_value=[]),
            patch("main.rag_service.retrieve_random_chunks", return_value=chunks) as retrieve_random,
            patch(
                "main.rag_service.generate_study_quiz",
                new_callable=AsyncMock,
                return_value=questions,
            ) as generate_quiz,
        ):
            database_mock.return_value.__enter__.return_value = connection
            embed_query.return_value = [0.0] * 768
            with TestClient(main.app) as client:
                response = client.post(
                    f"/api/v1/subjects/{subject_id}/quiz",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"topic": "a topic absent from the source material"},
                )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["questions"]), 5)
        retrieve_random.assert_called_once_with(connection, str(subject_id), top_k=10)
        generate_quiz.assert_awaited_once_with(
            "a topic absent from the source material", chunks, "mcq"
        )

    def test_quiz_endpoint_can_select_random_chunks_and_return_flashcards(self) -> None:
        subject_id = uuid4()
        token = main.encode_token(uuid4())
        connection = MagicMock()
        connection.execute.return_value.fetchone.return_value = {"id": subject_id}
        chunks = [
            {
                "id": str(uuid4()),
                "title": "Cloud textbook",
                "page": 7,
                "score": 0.0,
                "content": "Cloud resources can be delivered through multiple service models.",
            }
        ]
        flashcards = [
            {
                "term": f"Term {number}",
                "definition": f"Definition {number}",
                "source": {
                    "id": chunks[0]["id"],
                    "title": "Cloud textbook",
                    "page": 7,
                },
            }
            for number in range(1, 6)
        ]
        with (
            patch("main.check_database_connection"),
            patch("main.database") as database_mock,
            patch("main.rag_service.retrieve_random_chunks", return_value=chunks) as retrieve_random,
            patch(
                "main.rag_service.generate_study_quiz",
                new_callable=AsyncMock,
                return_value=flashcards,
            ) as generate_quiz,
        ):
            database_mock.return_value.__enter__.return_value = connection
            with TestClient(main.app) as client:
                response = client.post(
                    f"/api/v1/subjects/{subject_id}/quiz",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"mode": "flashcards"},
                )

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["mode"], "flashcards")
        self.assertEqual(len(payload["flashcards"]), 5)
        self.assertEqual(
            set(payload["flashcards"][0]), {"term", "definition", "source"}
        )
        retrieve_random.assert_called_once_with(connection, str(subject_id), top_k=10)
        generate_quiz.assert_awaited_once_with(None, chunks, "flashcards")

    def test_unhandled_errors_return_json_with_frontend_cors_headers(self) -> None:
        @main.fastapi_app.get("/test-unhandled-error")
        def raise_unhandled_error() -> None:
            raise RuntimeError("simulated route failure")

        with patch("main.check_database_connection"):
            with TestClient(main.app, raise_server_exceptions=False) as client:
                response = client.get(
                    "/test-unhandled-error",
                    headers={"Origin": "http://localhost:5173"},
                )
        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.headers["access-control-allow-origin"],
            "http://localhost:5173",
        )
        self.assertEqual(response.json()["detail"], "Internal server error")
        self.assertEqual(response.json()["error"], "simulated route failure")

    def test_stream_auth_errors_and_preflight_include_cors_headers(self) -> None:
        with patch("main.check_database_connection"):
            with TestClient(main.app, raise_server_exceptions=False) as client:
                preflight = client.options(
                    f"/api/v1/chats/{uuid4()}/stream",
                    headers={
                        "Origin": "http://localhost:5173",
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "authorization,content-type",
                    },
                )
                unauthorized = client.post(
                    f"/api/v1/chats/{uuid4()}/stream",
                    headers={
                        "Origin": "http://localhost:5173",
                        "Authorization": "Bearer invalid-token",
                    },
                    json={"content": "test"},
                )

        self.assertEqual(preflight.status_code, 200)
        self.assertEqual(
            preflight.headers["access-control-allow-origin"],
            "http://localhost:5173",
        )
        self.assertEqual(unauthorized.status_code, 401)
        self.assertEqual(
            unauthorized.headers["access-control-allow-origin"],
            "http://localhost:5173",
        )
        self.assertEqual(unauthorized.json()["detail"], "Invalid or expired access token")

    def test_lan_login_preflight_allows_credentials_methods_and_headers(self) -> None:
        with patch("main.check_database_connection"):
            with TestClient(main.app, raise_server_exceptions=False) as client:
                response = client.options(
                    "/api/v1/auth/login",
                    headers={
                        "Origin": "http://192.168.1.42:5173",
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "accept,authorization,content-type",
                    },
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers["access-control-allow-origin"],
            "http://192.168.1.42:5173",
        )
        self.assertEqual(response.headers["access-control-allow-credentials"], "true")
        self.assertIn("POST", response.headers["access-control-allow-methods"])
        allowed_headers = response.headers["access-control-allow-headers"].lower()
        self.assertIn("accept", allowed_headers)
        self.assertIn("authorization", allowed_headers)
        self.assertIn("content-type", allowed_headers)

    def test_database_connections_use_configured_ssl_and_short_timeout(self) -> None:
        with patch("main.psycopg.connect") as connect:
            with main.database():
                pass
        kwargs = {"row_factory": main.dict_row, "connect_timeout": 5}
        sslmode = os.getenv("DB_SSLMODE", "prefer")
        if sslmode:
            kwargs["sslmode"] = sslmode
        connect.assert_called_once_with(main.DATABASE_URL, **kwargs)

    def test_lifespan_reports_successful_database_check(self) -> None:
        output = StringIO()
        with patch("main.check_database_connection") as check_database:
            with redirect_stdout(output):
                with TestClient(main.app):
                    pass
        check_database.assert_called_once_with()
        self.assertIn("[SUCCESS] Connected to DB", output.getvalue())

    def test_vector_literal_requires_768_finite_values(self) -> None:
        self.assertTrue(rag_service.vector_literal([0.0] * 768).startswith("[0.0,"))
        with self.assertRaises(ValueError):
            rag_service.vector_literal([0.0])
        with self.assertRaises(ValueError):
            rag_service.vector_literal([float("nan")] * 768)

    def test_retrieved_citation_fields_match_stream_source_types(self) -> None:
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        first_id = uuid4()
        cursor.fetchall.return_value = [
            {
                "id": first_id,
                "content": "Chunk content",
                "metadata": {"document_title": "Lecture", "page_number": 4},
                "rrf_score": 0.016393,
                "cosine_score": 0.9,
            },
            {
                "id": uuid4(),
                "content": "Other content",
                "metadata": {"document_title": 42, "page_number": "4"},
                "rrf_score": float("nan"),
                "cosine_score": None,
            },
        ]

        chunks = rag_service.retrieve_top_chunks(connection, "subject", [0.0] * 768)

        self.assertEqual(chunks[0]["title"], "Lecture")
        self.assertEqual(chunks[0]["page"], 4)
        self.assertEqual(chunks[0]["id"], str(first_id))
        self.assertEqual(chunks[0]["score"], 0.016393)
        self.assertEqual(chunks[1]["title"], "Course Document")
        self.assertEqual(chunks[1]["page"], 1)
        self.assertEqual(chunks[1]["score"], 0.0)
        for chunk in chunks:
            self.assertIsInstance(chunk["id"], str)
            self.assertIsInstance(chunk["title"], str)
            self.assertIsInstance(chunk["page"], int)
            self.assertIsInstance(chunk["score"], float)

    def test_rag_prompt_includes_history_and_retrieved_content(self) -> None:
        question = "What does it explain?"
        messages = rag_service.build_messages(
            question,
            [{"title": "Lecture", "page": 4, "content": "Relevant fact."}],
            [
                {"role": "user", "content": question},
                {
                    "role": "assistant",
                    "content": "I don't know based on the provided documents.",
                },
                {"role": "user", "content": "Earlier question."},
            ],
        )
        self.assertIn("textbook context", messages[0]["content"])
        self.assertEqual(messages[1]["content"], "Earlier question.")
        self.assertIn("Context:\n[Source 1: Lecture, p. 4]\nRelevant fact.", messages[2]["content"])
        self.assertTrue(messages[2]["content"].endswith("Question:\nWhat does it explain?"))

    def test_starter_documents_cover_all_subjects_and_chunk_into_target_size(self) -> None:
        self.assertEqual(
            set(ingest_documents.STARTER_DOCUMENTS),
            {
                "embedded-system",
                "cloud-technology",
                "digital-image-processing",
                "digital-signal-processing",
                "software-engineering",
            },
        )
        for _, text in ingest_documents.STARTER_DOCUMENTS.values():
            chunks = ingest_documents.chunk_text(text)
            self.assertTrue(chunks)
            self.assertTrue(
                all(
                    ingest_documents.CHUNK_MIN_WORDS
                    <= len(chunk.split())
                    <= ingest_documents.CHUNK_MAX_WORDS
                    for chunk in chunks
                )
            )

    def test_long_starter_text_chunks_overlap_and_stay_within_bounds(self) -> None:
        words = [f"word{index}." for index in range(1100)]
        chunks = ingest_documents.chunk_text(" ".join(words))
        self.assertTrue(
            all(
                ingest_documents.CHUNK_MIN_WORDS
                <= len(chunk.split())
                <= ingest_documents.CHUNK_MAX_WORDS
                for chunk in chunks
            )
        )
        self.assertEqual(
            chunks[0].split()[-ingest_documents.CHUNK_OVERLAP_WORDS :],
            chunks[1].split()[: ingest_documents.CHUNK_OVERLAP_WORDS],
        )


class ChatStreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_quiz_command_is_rejected_before_chat_database_access(self) -> None:
        with patch("main.database") as database_mock:
            with self.assertRaises(main.HTTPException) as raised:
                await main.stream_chat(
                    uuid4(),
                    main.CreateMessage(content=" /QuIz topic "),
                    user_id=uuid4(),
                )

        self.assertEqual(raised.exception.status_code, 400)
        database_mock.assert_not_called()


class RagServiceQueryTest(unittest.IsolatedAsyncioTestCase):
    async def test_condense_followup_without_history_expands_short_query(self) -> None:
        with patch("rag_service.httpx.AsyncClient") as async_client:
            query = await rag_service.condense_followup_query("IaaS", [])

        self.assertEqual(query, "What is IaaS?")
        async_client.assert_not_called()

    async def test_condense_followup_uses_last_four_history_messages(self) -> None:
        history = [
            {"role": "user", "content": "Earlier 0"},
            {"role": "assistant", "content": "Earlier 1"},
            {"role": "user", "content": "Earlier 2"},
            {"role": "assistant", "content": "Earlier 3"},
            {"role": "user", "content": "Earlier 4"},
        ]
        response = MagicMock()
        response.json.return_value = {
            "message": {"content": "Infrastructure as a Service disadvantages"}
        }
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.post = AsyncMock(return_value=response)

        with patch("rag_service.httpx.AsyncClient", return_value=client) as client_factory:
            query = await rag_service.condense_followup_query(
                "What about its disadvantages?",
                history,
            )

        self.assertEqual(query, "Infrastructure as a Service disadvantages")
        client_factory.assert_called_once_with(timeout=30.0)
        response.raise_for_status.assert_called_once_with()
        payload = client.post.await_args.kwargs["json"]
        self.assertEqual(payload["model"], "qwen2.5:3b")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"], {"temperature": 0.0})
        self.assertEqual(payload["messages"][1:5], history[-4:])
        self.assertEqual(
            payload["messages"][-1],
            {"role": "user", "content": "What about its disadvantages?"},
        )


class RagServiceStudyTest(unittest.IsolatedAsyncioTestCase):
    def make_client(self, content: str) -> MagicMock:
        response = MagicMock()
        response.json.return_value = {"message": {"content": content}}
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.post = AsyncMock(return_value=response)
        return client

    def test_study_array_unwraps_single_key_list_wrapper(self) -> None:
        items = [{"term": "Term", "definition": "Definition", "source_index": 1}]
        self.assertEqual(
            rag_service._parse_study_array(
                json.dumps({"result": items}),
                expected_count=1,
                item_name="flashcards",
            ),
            items,
        )

    async def test_study_summary_uses_qwen_and_revision_sections(self) -> None:
        summary = (
            "# Topic\n## Key Concepts\nConcepts\n## Core Definitions\nDefinitions"
            "\n## Architecture Highlights\nArchitecture"
            "\n## Common Use Cases\nUse cases"
        )
        client = self.make_client(summary)
        chunks = [{"title": "Lecture", "page": 3, "content": "Textbook excerpt."}]
        with patch("rag_service.httpx.AsyncClient", return_value=client):
            result = await rag_service.generate_study_summary("Topic", chunks)

        self.assertIn("## Architecture Highlights", result)
        payload = client.post.await_args.kwargs["json"]
        self.assertEqual(payload["model"], "qwen2.5:3b")
        self.assertEqual(payload["options"]["temperature"], 0.3)
        self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertIn("[Source 1: Lecture, p. 3]\nTextbook excerpt.", payload["messages"][1]["content"])

    async def test_study_quiz_uses_schema_for_five_cited_mcqs(self) -> None:
        questions = [
            {
                "question": f"Question {number}?",
                "options": {"A": "One", "B": "Two", "C": "Three", "D": "Four"},
                "answer": "A",
                "explanation": "The excerpt supports this answer.",
                "source_index": 1,
            }
            for number in range(1, 6)
        ]
        client = self.make_client(json.dumps({"questions": questions}))
        chunks = [
            {
                "id": "chunk-123",
                "title": "Lecture",
                "page": 3,
                "content": "Textbook excerpt.",
            }
        ]
        with patch("rag_service.httpx.AsyncClient", return_value=client):
            result = await rag_service.generate_study_quiz("Topic", chunks)

        self.assertEqual(len(result), 5)
        self.assertEqual(result[0]["answer"], "A")
        self.assertEqual(result[0]["source"], {"id": "chunk-123", "title": "Lecture", "page": 3})
        self.assertIn("[Source chunk-123: Lecture, p. 3]", result[0]["explanation"])
        payload = client.post.await_args.kwargs["json"]
        self.assertEqual(payload["model"], "qwen2.5:3b")
        self.assertEqual(payload["options"]["temperature"], 0.2)
        self.assertGreaterEqual(payload["options"]["num_predict"], 700)
        self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertEqual(payload["format"]["type"], "object")
        self.assertEqual(payload["format"]["required"], ["questions"])
        questions_schema = payload["format"]["properties"]["questions"]
        self.assertEqual(questions_schema["minItems"], 5)
        self.assertEqual(questions_schema["maxItems"], 5)
        self.assertFalse(questions_schema["items"]["additionalProperties"])
        self.assertIn('"questions"', payload["messages"][0]["content"])
        self.assertIn("id=chunk-123", payload["messages"][1]["content"])
        self.assertIn("title=Lecture", payload["messages"][1]["content"])
        self.assertIn("page=3", payload["messages"][1]["content"])
        self.assertIn("Never refuse", payload["messages"][0]["content"])
        self.assertNotIn(
            "I don't know based on the provided documents",
            payload["messages"][0]["content"],
        )

    async def test_study_quiz_retries_a_refusal_when_chunks_are_present(self) -> None:
        refusal = MagicMock()
        refusal.json.return_value = {
            "message": {"content": "I don't know based on the provided documents."}
        }
        questions = [
            {
                "question": f"Question {number}?",
                "options": {"A": "One", "B": "Two", "C": "Three", "D": "Four"},
                "answer": "A",
                "explanation": "The excerpt supports this answer.",
                "source_index": 1,
            }
            for number in range(1, 6)
        ]
        valid = MagicMock()
        valid.json.return_value = {"message": {"content": json.dumps(questions)}}
        client = self.make_client("")
        client.post = AsyncMock(side_effect=[refusal, valid])
        chunks = [
            {
                "id": "chunk-123",
                "title": "Lecture",
                "page": 3,
                "content": "Textbook excerpt.",
            }
        ]

        with patch("rag_service.httpx.AsyncClient", return_value=client):
            result = await rag_service.generate_study_quiz("Topic", chunks)

        self.assertEqual(len(result), 5)
        self.assertNotIn("I don't know", json.dumps(result))
        self.assertEqual(client.post.await_count, 2)
        first_payload = client.post.await_args_list[0].kwargs["json"]
        self.assertIn("Never refuse", first_payload["messages"][0]["content"])
        retry_prompt = client.post.await_args_list[1].kwargs["json"]["messages"][1]["content"]
        self.assertIn("failed JSON/schema validation", retry_prompt)

    async def test_study_flashcards_return_five_term_definition_pairs(self) -> None:
        flashcards = [
            {
                "term": f"Term {number}",
                "definition": f"Definition {number}",
                "source_index": 1,
            }
            for number in range(1, 6)
        ]
        client = self.make_client(json.dumps({"cards": flashcards}))
        chunks = [
            {
                "id": "chunk-123",
                "title": "Lecture",
                "page": 3,
                "content": "Textbook excerpt.",
            }
        ]
        with patch("rag_service.httpx.AsyncClient", return_value=client):
            result = await rag_service.generate_study_quiz(
                None,
                chunks,
                mode="flashcards",
            )

        self.assertEqual(len(result), 5)
        self.assertEqual(set(result[0]), {"term", "definition", "source"})
        self.assertEqual(result[0]["source"]["id"], "chunk-123")
        payload = client.post.await_args.kwargs["json"]
        self.assertEqual(payload["options"]["temperature"], 0.2)
        self.assertEqual(payload["format"], "json")


if __name__ == "__main__":
    unittest.main()
