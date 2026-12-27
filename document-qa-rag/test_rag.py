import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from rag import NO_ANSWER, Assistant, Index, load_chunks, load_questions, valid_citations  # noqa: E402


@pytest.fixture(scope="module")
def index():
    return Index(load_chunks())


@pytest.fixture
def llm(monkeypatch):
    """A local stand-in for an OpenAI-compatible server, so the HTTP path is tested without a key."""
    seen = {"reply": "", "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["requests"].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": seen["reply"]}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("LLM_MODEL", "stub")
    yield seen
    server.shutdown()


def test_every_labelled_source_exists():
    ids = {c.id for c in load_chunks()}
    assert all(q["source"] in ids for q in load_questions() if q["source"])


def test_retrieval_quality_does_not_drop(index):
    from evaluate import retrieval
    assert retrieval(index, load_questions("test"), "hybrid")["top 3"] >= 0.85


def test_citation_check():
    assert valid_citations("20 days [1].", 3)
    assert not valid_citations("20 days.", 3)
    assert not valid_citations("20 days [7].", 3)


def test_llm_answer_with_citation_is_returned(llm):
    llm["reply"] = "You earn 20 days a year [1]."
    out = Assistant().answer("How many vacation days do I get?")
    assert out["sources"] == [{"n": 1, "id": "leave#Vacation"}]
    assert "20 vacation days" in llm["requests"][0]["messages"][1]["content"]


def test_llm_answer_without_valid_citation_is_hidden(llm):
    llm["reply"] = "Probably 40 days."
    assert Assistant().answer("How many vacation days do I get?")["answer"] == NO_ANSWER


def test_api(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    from fastapi.testclient import TestClient
    from api import app
    with TestClient(app) as client:
        assert "$15" in client.post("/ask", json={"question": "How much does express delivery cost?"}).json()["answer"]
        assert client.post("/ask", json={"question": ""}).status_code == 422
