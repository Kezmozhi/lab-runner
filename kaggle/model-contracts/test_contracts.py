"""Offline tests of contracts.py: which work is next, add-only commits, resume, the answer form fallback. Made-up requests, a made-up server on this machine, no archive.
Run: python3 -m pytest -q kaggle/model-contracts/test_contracts.py"""
import http.server, io, json, os, sys, threading, types

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import contracts as K

B, Q = K.ROOT + "bakeoff/", K.ROOT + "requests/"
QWEN, GEMMA = K.MODELS


def blocks(folder, n, size=4):
    f = {}
    for i in range(n):
        b = io.BytesIO()
        pd.DataFrame({"key": ["k%d_%d" % (i, j) for j in range(size)], "user": ["u%d" % j for j in range(size)]}).to_parquet(b, index=False)
        f["%sblock_%04d.parquet" % (folder, i)] = b.getvalue()
    f[folder + "manifest.json"] = json.dumps({"blocks": n, "system": "s", "schema": {"type": "object"}, "max_tokens": 50, "prompt_sha256": "p", "block_sha256": [K.sha(x) for x in f.values()]}).encode()
    return f


def test_the_bakeoff_comes_first_then_the_chosen_model_only():
    man, ch = {B: {"blocks": 2}, Q: {"blocks": 3, "prompt_sha256": "p"}}, {"model": GEMMA, "prompt_sha256": "p"}
    assert K.next_work(set(), man, ch) == [(B, QWEN, [0, 1]), (B, GEMMA, [0, 1])]
    have = {K.names(B, m, i)[0] for m in K.MODELS for i in range(2)}
    assert K.next_work(have - {K.names(B, GEMMA, 1)[0]}, man, ch) == [(B, GEMMA, [1])]
    assert K.next_work(have, man, None) == [] and K.next_work(have, man, dict(ch, prompt_sha256="other")) == [] and K.next_work(have, man, dict(ch, model="x")) == []
    assert K.next_work(have | {K.names(Q, GEMMA, 0)[0]}, man, ch) == [(Q, GEMMA, [1, 2])]


class Server(http.server.BaseHTTPRequestHandler):
    refuse, seen, fail = 0, [], set()

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Server.seen.append(b)
        user = b["messages"][1]["content"]
        code = 400 if (Server.refuse and "json_schema" in b["response_format"]) or user in Server.fail else 200
        out = json.dumps({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 2}}).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def port(monkeypatch):
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    Server.refuse, Server.seen, Server.fail, K.FORM[0], K.DONE[0] = 0, [], set(), 0, 0
    monkeypatch.setattr(K, "PORT", s.server_address[1])
    yield
    s.shutdown()


MAN = {"system": "s", "schema": {"type": "object"}, "max_tokens": 50}


def test_an_answer_and_the_form_fallback(port):
    r = K.ask(MAN, {"reasoning_effort": "off"}, "k", "u")
    assert r["reply"] == "{}" and r["error"] == "" and r["prompt_tokens"] == 9 and Server.seen[0]["temperature"] == 0 and Server.seen[0]["reasoning_effort"] == "off" and Server.seen[0]["max_tokens"] == 50
    Server.fail = {"bad"}
    assert K.ask(MAN, {}, "k", "bad")["error"] == "HTTP 400" and K.FORM[0] == 0         # one bad request does not change the form of the others
    Server.fail, Server.refuse, K.DONE[0] = set(), 1, 0
    assert K.ask(MAN, {}, "k", "u")["reply"] == "{}" and K.FORM[0] == 1


class Api:
    def __init__(self, d):
        self.d, self.commits = d, []

    def list_repo_files(self, *a, **k):
        return list(self.d)

    def create_commit(self, repo, operations, **k):
        new = {o.path_in_repo: o.path_or_fileobj for o in operations}
        assert not set(new) & set(self.d)
        self.d.update(new)
        self.commits.append(sorted(new))


REAL = K.Archive


def archive(d):
    a = REAL.__new__(REAL)
    a.api, a.pending, a.last, a.counted = Api(d), {}, K.time.time(), K.time.time()
    a.read = lambda p: d[p]
    return a


@pytest.fixture
def world(port, monkeypatch, capsys):
    d = dict(blocks(B, 2), **blocks(Q, 3))
    procs = types.SimpleNamespace(kill=lambda: None, wait=lambda: None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(CommitOperationAdd=lambda p, b: types.SimpleNamespace(path_in_repo=p, path_or_fileobj=b)))
    monkeypatch.setattr(K.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(K, "Archive", lambda: archive(d))
    monkeypatch.setattr(K, "start", lambda a, m: (procs, "rev", "/tmp/none_such"))
    return d, lambda: (K.main(), json.loads(capsys.readouterr().out.split("CONTRACTS_RESULT ")[1]))[1]


def test_a_session_resumes_and_writes_nothing_twice(world):
    d, run = world
    before = dict(d)
    r = run()
    assert r["finished"] and r["blocks_done"] == 4 and r["requests"] == 16 and r["errors"] == 0
    m = json.loads(d[K.names(B, QWEN, 1)[0]])
    assert m["replies_sha256"] == K.sha(d[K.names(B, QWEN, 1)[1]]) and m["model_version"] == "rev" and m["prompt_sha256"] == "p"
    assert run()["blocks_done"] == 0                                         # no model is chosen: nothing to do
    d[K.ROOT + "choice.json"] = json.dumps({"model": QWEN, "prompt_sha256": "p"}).encode()
    r = run()
    assert r["blocks_done"] == 3 and K.names(Q, QWEN, 2)[0] in d and not any("replies/" + GEMMA in p for p in d if p.startswith(Q))
    assert all(d[k] == v for k, v in before.items()) and all(p.startswith(K.ROOT) for p in d) and any("/budget/" in p for p in d)
    A = pd.read_parquet(io.BytesIO(d[K.names(Q, QWEN, 0)[1]]))
    assert list(A.key) == ["k0_0", "k0_1", "k0_2", "k0_3"]


def test_a_used_week_starts_nothing(world):
    d, run = world
    d[K.ROOT + "budget/" + K.week() + "/1.json"] = json.dumps({"hours": K.WEEK_HOURS}).encode()
    r = run()
    assert r["blocks_done"] == 0 and not r["finished"]


def test_many_errors_stop_a_model_and_store_nothing(world):
    d, run = world
    Server.fail = {"u1", "u2"}
    r = run()
    assert r["stopped_bakeoff"] == "RuntimeError" and not any("replies/" in p for p in d)


def test_a_changed_block_is_refused(world):
    d, run = world
    d[B + "block_0000.parquet"] += b"x"
    assert run()["blocks_done"] == 0


def test_this_public_file_holds_no_prompt():
    s = open(K.__file__).read()
    assert "PARAGRAPH" not in s and "standstill" not in s
