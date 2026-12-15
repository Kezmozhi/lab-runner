"""Reddit reading bake-off (15 Dec 2026). Research only, not trading advice. Inference only: no model is trained on Reddit text.

Two open models from the 14 Dec bake-off (Qwen4-35B-A3B IQ3_XXS, Gemma-4-26B-A4B UD-Q4_K_XL), one after the other on one T4, with
llama.cpp (archive tools/llamacpp/llamacpp_cuda75_4f0f9685.tar.gz), thinking off, temperature 0, and the response_format json_schema
(enum constraints) so every answer parses. Reads only the drawn items (studies/reddit_bakeoff_2026-12-15/inputs/items_240.json); the job
stops unless the items' SHA-256 and a labels SHA-256 are already in the public LOCK file (labels locked before any model run). Labels are
never read here. Per model: units/<model>.json (raw output, parsed answer, verbatim-quote check, seconds per item, 2 decimals); at the end
units/run.json. Prints counts only and one line REDDIT_BAKEOFF_RESULT {...}.
"""
import os, re, glob, json, time, shutil, hashlib, tarfile, subprocess, urllib.request, urllib.error

T0 = time.time()
REPO, RT = "Kemo2026/microcap-research-archive", "dataset"
OUT = "studies/reddit_bakeoff_2026-12-15/"
LLAMA = "tools/llamacpp/llamacpp_cuda75_4f0f9685.tar.gz"
LOCK_URL = "https://raw.githubusercontent.com/Kezmozhi/lab-runner/main/docs/reddit_bakeoff_2026-12-15_LOCK.md"
PORT = 8080
MODELS = [
    {"key": "qwen4-35b-a3b-iq3xxs", "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
     "files": ["Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
     "link": {"ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"},
     "load": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
     "extra": {"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}},
    {"key": "gemma-4-26b-a4b-q4kxl", "repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "files": ["gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"],
     "load": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "extra": {"chat_template_kwargs": {"enable_thinking": False}}},
]
CLAIMS = ["none", "fda_or_trial", "merger_or_buyout", "contract_or_partnership", "press_release_coming", "short_squeeze",
          "offering_or_dilution", "reverse_split", "earnings", "other"]
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["about_company", "stance", "claim", "hype", "coordination", "sarcasm", "rumor", "quote"],
          "properties": {"about_company": {"type": "string", "enum": ["yes", "no"]},
                         "stance": {"type": "string", "enum": ["bullish", "bearish", "neutral", "unclear"]},
                         "claim": {"type": "string", "enum": CLAIMS}, "hype": {"type": "string", "enum": ["yes", "no"]},
                         "coordination": {"type": "string", "enum": ["yes", "no"]}, "sarcasm": {"type": "string", "enum": ["yes", "no"]},
                         "rumor": {"type": "string", "enum": ["yes", "no"]}, "quote": {"type": "string", "maxLength": 300}}}
RF = [{"type": "json_schema", "json_schema": {"name": "reddit_item", "strict": True, "schema": SCHEMA}},      # OpenAI wrapper form
      {"type": "json_schema", "schema": SCHEMA}, {"type": "json_object", "schema": SCHEMA}]                 # llama.cpp's own forms (fallbacks)
RF_USE = [0]

# The exact instruction text (the same text both labellers got; the 4 worked examples are made up), read from this public repo and
# checked against the SHA-256 in the LOCK file.
INSTR_URL = "https://raw.githubusercontent.com/Kezmozhi/lab-runner/main/kaggle/model-reddit/instructions.md"
SYSTEM = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def token():
    for pat in ("/kaggle/input/*/hf_token.txt", "/kaggle/input/*/*/hf_token.txt", "/kaggle/input/*/*/*/hf_token.txt"):
        f = sorted(glob.glob(pat))
        if f:
            return open(f[0]).read().strip()
    raise SystemExit("no token file")


subprocess.run("pip install -q -U huggingface_hub hf_xet", shell=True)
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
TOK = token()
API = HfApi(token=TOK)


def get(path):
    return hf_hub_download(REPO, path, repo_type=RT, token=TOK)


def put(files, msg):
    ops = [CommitOperationAdd(path_in_repo=OUT + k, path_or_fileobj=json.dumps(v, ensure_ascii=False, indent=1).encode()) for k, v in files.items()]
    for k in range(6):
        try:
            API.create_commit(REPO, operations=ops, repo_type=RT, commit_message=msg + " (research only, not trading advice)")
            return
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            log("commit retry", type(e).__name__, code); time.sleep(600 if code == 429 else 60 * (k + 1))
    raise RuntimeError("commit failed")


def norm(s):
    return re.sub(r"\s+", " ", s or "").strip().lower()


def llama_bin():
    with tarfile.open(get(LLAMA)) as t:
        t.extractall("/tmp/llama")
    for x in glob.glob("/tmp/llama/bin/*"):
        os.chmod(x, 0o755)
    return "/tmp/llama/bin/llama-server"


def start_server(binp, path):
    lf = open("/tmp/server.log", "w")
    p = subprocess.Popen([binp, "-m", path, "-ngl", "99", "-c", "8192", "--parallel", "1", "--port", str(PORT), "--jinja", "--no-webui"],
                         stdout=lf, stderr=subprocess.STDOUT,
                         env=dict(os.environ, LD_LIBRARY_PATH="/tmp/llama/bin:" + os.environ.get("LD_LIBRARY_PATH", "")))
    for _ in range(240):
        time.sleep(5)
        if p.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return p
        except Exception:
            pass
    tail = open("/tmp/server.log").read()[-800:]
    p.kill()
    raise RuntimeError("server did not start: " + tail)


def user_msg(it):
    return ("subreddit: %s | kind: %s | ticker: %s | parent_context: %s\ntext: %s"
            % (it["subreddit"], it["kind"], it["ticker"], json.dumps(it["parent_context"] or "", ensure_ascii=False),
               json.dumps(it["text"], ensure_ascii=False)))


def ask(it, extra):
    """one item; the schema form that the server accepts is found once (HTTP 400 moves to the next form) and then kept"""
    while True:
        body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(it)}], "temperature": 0,
                "max_tokens": 400, "response_format": RF[RF_USE[0]], **extra}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                m = json.loads(r.read())["choices"][0]["message"]
            return m.get("content") or "", bool(m.get("reasoning_content"))
        except urllib.error.HTTPError as e:
            if e.code == 400 and RF_USE[0] + 1 < len(RF):
                RF_USE[0] += 1
                log("response_format form", RF_USE[0], "(HTTP 400 on the form before)")
                continue
            raise


def model_dir():
    best = None
    for c in ("/kaggle/tmp", "/tmp", "/kaggle/working"):
        try:
            os.makedirs(c, exist_ok=True); f = shutil.disk_usage(c).free
        except Exception:
            continue
        if best is None or f > best[1]:
            best = (c, f)
    d = os.path.join(best[0], "models_reddit")
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    return d


def run_model(m, items, binp):
    d = model_dir()
    t = time.time()
    for f in m["files"]:
        hf_hub_download(m["repo"], f, local_dir=d, token=TOK)
    for src, dst in (m.get("link") or {}).items():
        os.symlink(os.path.join(d, src), os.path.join(d, dst))
    log(m["key"], "downloaded in", round(time.time() - t), "s")
    srv = start_server(binp, os.path.join(d, m["load"]))
    rows = []
    try:
        for it in items:
            t = time.time()
            try:
                raw, had_r = ask(it, m["extra"]); err = ""
            except Exception as e:
                raw, had_r, err = "", False, type(e).__name__
            sec = round(time.time() - t, 2)
            try:
                ans = json.loads(raw)
                ans = {k: ans.get(k) for k in SCHEMA["required"]}
            except Exception:
                ans = None
            q = (ans or {}).get("quote") or ""
            rows.append({"item_id": it["item_id"], "raw": raw, "ans": ans, "sec": sec, "error": err, "reasoning_seen": had_r,
                         "quote_words": len(q.split()), "quote_verbatim_exact": bool(q) and q in it["text"],
                         "quote_invented": bool(q) and norm(q) not in norm(it["text"])})
            if sum(bool(r["error"]) for r in rows) > 20:
                raise RuntimeError("too many request errors")
    finally:
        srv.kill(); srv.wait()
        shutil.rmtree(d, ignore_errors=True)
    put({"units/%s.json" % m["key"]: {"model": m["key"], "repo": m["repo"], "file": m["load"], "rows": rows}}, "reddit bake-off: " + m["key"])
    log(m["key"], "items", len(rows), "parsed", sum(r["ans"] is not None for r in rows), "invented quotes",
        sum(r["quote_invented"] for r in rows), "sec/item", round(sum(r["sec"] for r in rows) / len(rows), 2))
    return rows


def main():
    lock = urllib.request.urlopen(LOCK_URL, timeout=60).read().decode()
    body = open(get(OUT + "inputs/items_240.json"), "rb").read()
    h = hashlib.sha256(body).hexdigest()
    assert h in lock, "items SHA-256 not in the LOCK file"
    assert re.search(r"labels_claude\.json[^\n]*[0-9a-f]{64}", lock), "Claude labels not locked yet"
    global SYSTEM
    ib = urllib.request.urlopen(INSTR_URL, timeout=60).read()
    assert hashlib.sha256(ib).hexdigest() in lock, "instructions SHA-256 not in the LOCK file"
    SYSTEM = ib.decode()
    items = json.loads(body)
    log("items", len(items), "prompt", hashlib.sha256(SYSTEM.encode()).hexdigest()[:12])
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
    binp = llama_bin()
    have = set(API.list_repo_files(REPO, repo_type=RT))
    runs, status = {}, {}
    for m in MODELS:
        p = OUT + "units/%s.json" % m["key"]
        try:
            runs[m["key"]] = json.load(open(get(p)))["rows"] if p in have else run_model(m, items, binp)
            status[m["key"]] = "done"
        except Exception as e:
            status[m["key"]] = "error " + type(e).__name__ + " " + str(e)[-300:]
            log(m["key"], status[m["key"]])
    if len(runs) == len(MODELS):
        put({"units/run.json": {"models": runs, "prompt_sha12": hashlib.sha256(SYSTEM.encode()).hexdigest()[:12], "items_sha256": h}},
            "reddit bake-off: run")
    summ = {k: {"parsed": sum(r["ans"] is not None for r in v), "invented_quotes": sum(r["quote_invented"] for r in v),
                "sec_per_item": round(sum(r["sec"] for r in v) / len(v), 2)} for k, v in runs.items()}
    print("REDDIT_BAKEOFF_RESULT " + json.dumps({"finished": len(runs) == len(MODELS), "status": status, "summary": summ,
                                                  "response_format_form": RF_USE[0], "minutes": round((time.time() - T0) / 60, 1)}), flush=True)


try:
    main()
except Exception as e:
    print("REDDIT_BAKEOFF_RESULT " + json.dumps({"finished": False, "error": type(e).__name__ + " " + str(e)[-400:]}), flush=True)
