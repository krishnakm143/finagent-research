from fastapi.testclient import TestClient

from finagent.api import app

client = TestClient(app)


def test_health_and_companies():
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["companies"] == 6 and h["llm_mode"] == "offline-heuristic"
    cos = client.get("/companies").json()
    assert {c["ticker"] for c in cos} == {"NOVQ", "CRSN", "PXLR", "KSTL", "GRWD", "BRMB"}


def test_research_then_trace():
    resp = client.post("/research", json={"ticker": "novq"})
    assert resp.status_code == 200
    rep = resp.json()
    assert rep["ticker"] == "NOVQ" and rep["rating"] in {"buy", "hold", "sell"}
    assert rep["groundedness"]["rate"] == 1.0
    tr = client.get(f"/trace/{rep['run_id']}").json()
    assert tr["path"][0] == "planner" and tr["path"][-1] == "finalize"
    assert len(tr["spans"]) == len(tr["path"])


def test_errors_and_graph():
    assert client.post("/research", json={"ticker": "ZZZZ"}).status_code == 404
    assert client.get("/trace/nope").status_code == 404
    g = client.get("/graph").text
    assert "planner --> fundamentals" in g and "critic -.-> synthesizer" in g


def test_cli_prints_markdown(capsys):
    from finagent.cli import main
    assert main(["research", "BRMB"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Bramble Machinery (BRMB)") and "## Investment thesis" in out
    assert main(["research", "NOPE"]) == 2
