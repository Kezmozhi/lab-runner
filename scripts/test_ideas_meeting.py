"""Tests of ideas_meeting.py: a fake local HTTP server (providers and the lab repo's contents) and a fake archive, no outside network. usage: python -m pytest scripts/test_ideas_meeting.py"""
import http.server, json, os, sys, threading
import pytest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ideas_meeting as im
PROMPT, ANSWER, KEYS = "PROMPT-SECRET-TEXT", "ANSWER-SECRET-TEXT " * 20, {"HF_TOKEN": "hf_fakekey1", "LAB_REPO_TOKEN": "ghp_fakekey4", "GROQ_API_KEY": "gsk_fakekey2", "OPENROUTER_API_KEY": "sk-or-fakekey3"}
SHA = "0123456789abcdef0123456789abcdef01234567"


def om(mid, ctx=1000, price="0", **k): return {"id": mid, "context_length": ctx, "pricing": {"prompt": "0", "completion": price}, **k}


GROQ = [{"id": i, "active": True, "context_window": 131072, "pricing": {"prompt": "0.0000001", "completion": "0.0000006"}} for i in ("whisper-large-v3", "openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3-32b", "qwen/qwen3.8-27b",
        "llama-3.1-8b-instant", "llama-3.3-70b-versatile", "moonshotai/kimi-k2", "deepseek-r1-distill-llama-70b", "allam-2-7b", "meta-llama/llama-guard-4-12b", "groq/compound")]
OR = [om("google/gemini-3-flash:free", 9999999), om("google/gemma-4-31b-it:free", 9999998), om("qwen/small:free", 10), om("qwen/big:free", 5000), om("x-ai/grok-5:free"),
      om("deepseek/v4:free"), om("deepseek/v4"), om("z-ai/glm-5:free", reasoning={"supported_efforts": ["max", "low"]}), om("mistralai/large:free", price="0.000001"),
      om("nvidia/n-49b:free"), om("nvidia/n-550b:free"), om("aaa/new:free", 99999), om("openrouter/free:free", 99999), om("bad/id\n::error::x:free"), om("~z-ai/latest:free", 99999)]


class FakeArchive:
    commits, boom = [], False
    def __init__(self, tok): assert tok == KEYS["HF_TOKEN"]
    def write(self, files, msg):
        if self.boom: raise RuntimeError("message with " + KEYS["HF_TOKEN"])
        self.commits.append(files)


@pytest.fixture
def lab(monkeypatch):
    class S: pass
    s = S(); s.calls, s.script, s.sleeps, s.groq, s.orl = [], {}, [], GROQ, OR
    s.lab, s.reads = {"/lab/meeting/2026-12-23/round1_prompt.md?ref=" + SHA: (200, PROMPT)}, []
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def send(self, code, o, head=()):
            b = json.dumps(o).encode(); self.send_response(code)
            for h in head: self.send_header(*h)
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            if self.path.startswith("/lab/"):
                s.reads.append((self.path, self.headers["Authorization"], self.headers["Accept"]))
                code, text = s.lab.get(self.path, (404, "Not Found")); b = text.encode()
                self.send_response(code); self.send_header("Content-Length", str(len(b)))
                if code == 302: self.send_header("Location", s.url + "/elsewhere")
                self.end_headers(); self.wfile.write(b); return
            s.calls.append((self.path, self.headers["Authorization"], None)); self.send(200, {"data": s.groq if "groq" in self.path else s.orl})
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); s.calls.append((self.path, self.headers["Authorization"], body))
            todo = s.script.get(body["model"])
            self.send(*(todo.pop(0) if todo else (200, {"choices": [{"message": {"content": ANSWER}}]})))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    s.url = "http://127.0.0.1:%d" % srv.server_port
    monkeypatch.setenv("no_proxy", "127.0.0.1"); monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(im, "BASE", {p: s.url + "/" + p for p in ("groq", "openrouter")})
    monkeypatch.setattr(im, "LAB", s.url + "/lab/")
    monkeypatch.setattr(im.time, "sleep", s.sleeps.append)
    for k, v in {**KEYS, "MEETING": "2026-12-23", "ROUND": "1", "COMMIT": SHA}.items(): monkeypatch.setenv(k, v)
    monkeypatch.delenv("MEETING_MODELS", raising=False)
    monkeypatch.setattr(FakeArchive, "commits", [])
    s.asked = lambda: [c[2]["model"] for c in s.calls if c[2]]
    yield s
    srv.shutdown(); srv.server_close()


def ids(p, l, cap=None): return [m["id"] for m in im.choose(p, l, cap or im.CAP[p])]


def index(): return {r["model"]: r for r in json.loads(next(v for f, v in FakeArchive.commits[-1].items() if "/round1/index_" in f))}


def test_choice_vendors_differ_qwen_first():
    assert ids("groq", GROQ) == ["qwen/qwen3-32b", "openai/gpt-oss-120b", "moonshotai/kimi-k2", "llama-3.3-70b-versatile"]
    got = ids("openrouter", OR)
    assert got == ["qwen/big:free", "x-ai/grok-5:free", "deepseek/v4:free", "z-ai/glm-5:free", "nvidia/n-550b:free", "aaa/new:free"]
    assert len({im.vendor(i) for i in got}) == len(got)


def test_never_gemini_never_paid():
    assert ids("openrouter", [om("google/gemini-3:free"), om("google/gemma-4:free"), om("x-ai/grok-4", price="0.1"), om("x-ai/grok-4:free", price="0.1"), {"id": "x-ai/a:free"}]) == []
    assert ids("groq", [{"id": "gemini-x"}]) == []


def saved(stem): return next(f for f in FakeArchive.commits[0] if f.startswith("studies/ideas_meeting/2026-12-23/round1/%s_20" % stem) and f.endswith("Z.md"))


def test_groq_ignores_price_and_skips_tiny_models():
    small = [{"id": i} for i in ("allam-2-7b", "allam-3-70b", "llama-3.1-8b-instant", "qwen/qwen3-14b", "x/y-1.5b")]
    assert ids("groq", small) == []
    assert ids("groq", small + [{"id": "qwen/qwen3.8-27b"}, {"id": "a/b-20b"}, {"id": "moonshotai/kimi-k2"}]) == ["qwen/qwen3.8-27b", "moonshotai/kimi-k2", "a/b-20b"]


def test_too_short_is_not_written(lab, capsys):
    lab.script["qwen/qwen3-32b"] = [(200, {"choices": [{"message": {"content": "x" * 199}}]})]
    lab.script["qwen/big:free"] = [(200, {"choices": [{"message": {"content": "x" * 200}}]})]
    im.main(FakeArchive); i = index()
    assert i["qwen/qwen3-32b"]["status"] == "too-short" and i["qwen/big:free"]["status"] == "answered"
    assert not any("qwen3-32b" in f for f in FakeArchive.commits[0]) and "groq qwen/qwen3-32b too-short 199" in capsys.readouterr().out


def tried(lab): return [m for m in lab.asked() if m.endswith(":free")]


@pytest.mark.parametrize("gone,calls", [(0, 6), (3, 9), (4, 10), (12, 10)])
def test_404_moves_on_to_the_next_vendor(lab, gone, calls):
    lab.orl = [om("v%02d/m:free" % i) for i in range(12)]
    lab.script.update({"v%02d/m:free" % i: [(404, {})] for i in range(gone)})
    im.main(FakeArchive)
    # 0 gone: the 6 seats; 3 or 4 gone: one replacement each, as fewer than 3 had answered then; all gone: it stops at 10
    assert tried(lab) == ["v%02d/m:free" % i for i in range(calls)]


def test_404_after_three_answers_is_not_replaced(lab):
    lab.orl = [om("v%02d/m:free" % i) for i in range(12)]; lab.script["v04/m:free"] = [(404, {})]
    im.main(FakeArchive); assert len(tried(lab)) == 6


def test_second_run_keeps_the_first(lab, monkeypatch):
    names = []
    for t in ("20261223T180000Z", "20261223T190000Z"):
        monkeypatch.setattr(im.time, "strftime", lambda *a, t=t: t); im.main(FakeArchive); names.append(set(FakeArchive.commits[-1]))
    assert len(names[0]) == 11 and not names[0] & names[1]


@pytest.mark.parametrize("bad", ["groq:a b", "groq:a\n", "groq:$(id)", "a" * 401])
def test_models_input_check(lab, monkeypatch, capsys, bad):
    monkeypatch.setenv("MEETING_MODELS", bad)
    assert im.main(FakeArchive) == 2 and lab.calls == [] and lab.reads == [] and bad not in capsys.readouterr().out


def test_workflow_wires_the_models_input():
    y = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows", "ideas_meeting.yml")).read()
    assert "      models: {" in y and "MEETING_MODELS: ${{ inputs.models }}" in y and y.count("${{ inputs.") == 4


def test_full_run_one_commit_and_requests(lab, capsys):
    assert im.main(FakeArchive) == 0
    out = capsys.readouterr().out.splitlines()
    assert lab.reads == [("/lab/meeting/2026-12-23/round1_prompt.md?ref=" + SHA, "Bearer ghp_fakekey4", "application/vnd.github.raw+json")]
    assert len(FakeArchive.commits) == 1 and len(FakeArchive.commits[0]) == 11
    assert FakeArchive.commits[0][saved("openrouter__z-ai_glm-5_free")] == ANSWER.encode()
    assert set(index()["qwen/big:free"]) == {"provider", "model", "status", "characters", "seconds"}
    for path, auth, b in lab.calls:
        assert auth == "Bearer " + KEYS["GROQ_API_KEY" if path.startswith("/groq") else "OPENROUTER_API_KEY"]
        if not b: continue
        assert (b["temperature"], b["max_tokens"], b["messages"][1]["content"], b["messages"][0]["content"]) == (0.9, 2200, PROMPT, im.SYSTEM)
        if path.startswith("/openrouter"): assert b["provider"]["data_collection"] == "deny" and "google-ai-studio" in b["provider"]["ignore"]
        else: assert "provider" not in b
    assert lab.sleeps == [3] * 9
    assert out[-1] == 'IDEAS_MEETING_RESULT {"meeting": "2026-12-23", "round": 1, "answered": 10, "failed": 0}'
    assert "openrouter grok: found x-ai/grok-5:free" in out and "groq grok: not listed" in out and "groq qwen/qwen3-32b answered %d" % len(ANSWER) in out


def test_says_when_qwen_and_grok_are_not_free(lab, capsys):
    lab.orl = [om("x-ai/grok-5", price="0.1"), om("z-ai/glm-5:free")]
    im.main(FakeArchive); out = capsys.readouterr().out
    assert "openrouter grok: not available for free\n" in out and "openrouter qwen: not listed\n" in out and "x-ai/grok-5" not in lab.asked()


def test_override(lab, monkeypatch, capsys):
    monkeypatch.setenv("MEETING_MODELS", "groq:openai/gpt-oss-20b,openrouter:qwen/small:free,openrouter:deepseek/v4,openrouter:google/gemini-3-flash:free,gemini:x,openrouter:no/such:free")
    assert im.main(FakeArchive) == 0
    assert lab.asked() == ["openai/gpt-oss-20b", "qwen/small:free"]
    i = index(); assert i["deepseek/v4"]["status"] == "not-free" and i["google/gemini-3-flash:free"]["status"] == "refused" and i["no/such:free"]["status"] == "not-listed"
    assert '"answered": 2, "failed": 4' in capsys.readouterr().out


def test_429_then_success(lab):
    lab.script["qwen/big:free"] = [(429, {}, [("Retry-After", "7")]), (200, {"error": {"code": 429}})]
    im.main(FakeArchive)
    assert index()["qwen/big:free"]["status"] == "answered" and lab.asked().count("qwen/big:free") == 3 and 8 in lab.sleeps and 40 in lab.sleeps


def test_429_gives_up(lab):
    lab.script.update({"qwen/big:free": [(429, {})] * 9, "qwen/qwen3-32b": [(429, {})] * 9})
    im.main(FakeArchive)
    assert index()["qwen/big:free"]["status"] == "HTTP 429" and lab.asked().count("qwen/big:free") == 5
    assert lab.asked().count("qwen/qwen3-32b") == 4 and [s for s in lab.sleeps if s != 3] == [20, 40, 60, 20, 40, 60, 60]


def test_errors_recorded_and_job_goes_on(lab, capsys):
    lab.script.update({"qwen/qwen3-32b": [(500, {"error": "x"})], "openai/gpt-oss-120b": [(200, {"error": {"code": 502}})], "moonshotai/kimi-k2": [(200, {"choices": []})],
                       "x-ai/grok-5:free": [(200, {"choices": [{"message": {"content": None}}]})]})
    assert im.main(FakeArchive) == 0
    i = index(); assert [i[m]["status"] for m in ("qwen/qwen3-32b", "openai/gpt-oss-120b", "moonshotai/kimi-k2", "x-ai/grok-5:free", "aaa/new:free")] == ["HTTP 500", "HTTP 502", "bad-reply", "empty", "answered"]
    assert not any("qwen3-32b" in f for f in FakeArchive.commits[0]) and '"answered": 6, "failed": 4' in capsys.readouterr().out


def test_redirect_never_carries_the_key(lab):
    lab.script["qwen/qwen3-32b"] = [(302, {}, [("Location", lab.url + "/elsewhere")])]
    im.main(FakeArchive)
    assert index()["qwen/qwen3-32b"]["status"] == "HTTP 302" and not any(c[0] == "/elsewhere" for c in lab.calls)


def test_long_answer_is_cut(lab):
    lab.script["qwen/big:free"] = [(200, {"choices": [{"message": {"content": "x" * 20000}}]})]
    im.main(FakeArchive); assert index()["qwen/big:free"]["characters"] == 12000


def test_no_time_left_still_commits(lab, monkeypatch):
    monkeypatch.setattr(im, "BUDGET_S", -1); assert im.main(FakeArchive) == 0
    assert lab.asked() == [] and {r["status"] for r in index().values()} == {"no-time-left"}


@pytest.mark.parametrize("slug,rnd", [("", "1"), ("../x", "1"), ("a b", "1"), ("a\n", "1"), ("a" * 41, "1"), ("$(id)", "1"), ("ok", "3"), ("ok", "")])
def test_slug_and_round_check(lab, monkeypatch, slug, rnd):
    monkeypatch.setenv("MEETING", slug); monkeypatch.setenv("ROUND", rnd)
    assert im.main(FakeArchive) == 2 and lab.calls == [] and lab.reads == []


@pytest.mark.parametrize("sha", ["", "main", SHA[:39], SHA + "0", SHA.upper(), SHA + "\n", SHA[:38] + "&x"])
def test_commit_check(lab, monkeypatch, sha):
    monkeypatch.setenv("COMMIT", sha)
    assert im.main(FakeArchive) == 2 and lab.calls == [] and lab.reads == []


@pytest.mark.parametrize("code,word", [(401, "HTTP 401"), (500, "HTTP 500"), (302, "HTTP 302")])
def test_prompt_read_failure_is_not_called_missing(lab, capsys, code, word):
    lab.lab = {k: (code, PROMPT) for k in lab.lab}
    assert im.main(FakeArchive) == 1 and lab.calls == [] and capsys.readouterr().out == "prompt read failed: %s\n" % word


def test_missing_prompt_and_missing_secrets(lab, monkeypatch, capsys):
    monkeypatch.setenv("ROUND", "2")
    assert im.main(FakeArchive) == 0 and lab.calls == [] and capsys.readouterr().out == "missing: meeting/2026-12-23/round2_prompt.md\n"
    monkeypatch.setenv("ROUND", "1"); monkeypatch.delenv("GROQ_API_KEY")
    assert im.main(FakeArchive) == 0 and "skipped: GROQ_API_KEY not set" in capsys.readouterr().out and len(lab.asked()) == 6
    monkeypatch.delenv("HF_TOKEN")
    assert im.main(FakeArchive) == 0 and capsys.readouterr().out == "skipped: HF_TOKEN not set\n"
    monkeypatch.delenv("LAB_REPO_TOKEN")
    assert im.main(FakeArchive) == 0 and capsys.readouterr().out == "skipped: LAB_REPO_TOKEN not set\n"


@pytest.mark.parametrize("boom", [False, True])
def test_output_holds_no_secret_prompt_or_answer(lab, monkeypatch, capfd, boom):
    lab.script["qwen/big:free"] = [(500, {"error": {"message": KEYS["OPENROUTER_API_KEY"] + PROMPT}})]
    monkeypatch.setattr(FakeArchive, "boom", boom)
    assert im.main(FakeArchive) == int(boom)
    c = capfd.readouterr(); out = c.out + c.err
    assert out and not any(s in out for s in (*KEYS.values(), PROMPT, ANSWER[:18], "Bearer", "http://", "::error::"))
