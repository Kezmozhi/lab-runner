"""Bake-off row "large model via free API" (coordinator addition, 14 Dec 2026). Research only, not trading advice.
Runs ONLY when every Kaggle bake-off model is below 85% on catalyst_type (or --force): the same 200 new headlines (public press-release
text), the same system + user prompt, the same allowed values and the same verbatim-quote checker as kaggle/model-bakeoff/bakeoff.py,
once, through one large model on a free tier: Groq openai/gpt-oss-120b (reasoning low), else an OpenRouter ":free" large model. Gemini is
not used here. No paid call. Without keys it writes nothing and prints "waiting for keys". Output (private archive):
studies/model_bakeoff_2026-12-14/results/api-<model>.json and units/api-<model>/new200_000.json. Model output is never printed.
env: HF_TOKEN, GROQ_API_KEY, OPENROUTER_API_KEY (never printed)."""
import os, sys, json, time, hashlib, urllib.request, urllib.error, importlib.util
REPO, RT, OUT = "Kemo2026/microcap-research-archive", "dataset", "studies/model_bakeoff_2026-12-14/"
src = open("kaggle/model-bakeoff/bakeoff.py").read()
ns = {}
exec(src.split('subprocess.run("pip install')[0], ns)                        # constants: TAGS, SYSTEM, PROMPT, PROMPT_HASH, label SHA
exec(src[src.index("def norm("):src.index("def load_sets(")], ns)            # parse_tags, validate
exec(src[src.index("def wilson("):src.index("def model_dir(")], ns)          # wilson, score
from huggingface_hub import HfApi, hf_hub_download
tok = os.environ["HF_TOKEN"]; api = HfApi(token=tok)
files = set(api.list_repo_files(REPO, repo_type=RT))
res = [json.load(open(hf_hub_download(REPO, f, repo_type=RT, token=tok))) for f in files if f.startswith(OUT + "results/") and "/api-" not in f]
force = "--force" in sys.argv
if not force:
    if not res:
        print("no Kaggle bake-off results yet: not run"); sys.exit(0)
    best = max(r["all"]["catalyst_type"]["strict_acc"] for r in res)
    if best >= 0.85:
        print("a Kaggle model reaches %.0f%% on catalyst_type: API row not needed" % (100 * best)); sys.exit(0)
PROV = [("groq", "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "openai/gpt-oss-120b", {"reasoning_effort": "low"}, "2024-06"),
        ("openrouter", "https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", os.environ.get("OR_MODEL", "deepseek/deepseek-chat-v3.1:free"),
         {"provider": {"data_collection": "deny"}}, "unknown")]
prov = next((p for p in PROV if os.environ.get(p[2])), None)
if not prov:
    print("waiting for keys: GROQ_API_KEY / OPENROUTER_API_KEY are not set on Kezmozhi/lab-runner"); sys.exit(0)
name, url, kv, model, extra, cutoff = prov
items = json.load(open(hf_hub_download(REPO, OUT + "inputs/new200_items.json", repo_type=RT, token=tok)))
body = urllib.request.urlopen("https://raw.githubusercontent.com/Kezmozhi/lab-runner/main/bakeoff/new200_labels.json", timeout=60).read()
assert hashlib.sha256(body).hexdigest() == ns["NEW200_LABELS_SHA"], "labels differ from the frozen SHA-256"
lab = json.loads(body)
rows = []
for it in items:
    req = urllib.request.Request(url, data=json.dumps({"model": model, "temperature": 0, "max_tokens": 800, "messages": [
        {"role": "system", "content": ns["SYSTEM"]}, {"role": "user", "content": ns["PROMPT"].format(text=it["text"])}], **extra}).encode(),
        headers={"Authorization": "Bearer " + os.environ[kv], "Content-Type": "application/json", "User-Agent": "lab-bakeoff/1"})
    t = time.time(); raw, err = "", ""
    for k in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = json.loads(r.read())["choices"][0]["message"].get("content") or ""; err = ""; break
        except urllib.error.HTTPError as e:
            err = "HTTP %d" % e.code
            if e.code != 429: break
            time.sleep(min(90, float(e.headers.get("Retry-After") or 20 * (k + 1))))
        except Exception as e:
            err = type(e).__name__; break
    p = ns["parse_tags"](raw); tags, bad = ns["validate"](p, it["text"])
    rows.append({"id": it["id"], "item_date": it["first_seen_utc"][:10], "in_sample": it["first_seen_utc"][:10] <= cutoff if cutoff != "unknown" else None,
                 "label": {k: lab[it["id"]][k]["value"] for k in ns["TAGS"]}, "tags": tags, "bad_quotes": bad, "parsed": p is not None,
                 "sec": round(time.time() - t, 2), "error": err, "raw": raw[:1500]})
    time.sleep(2)
key = "api-" + model.replace("/", "_").replace(":", "_")
sc = ns["score"](rows)
from huggingface_hub import CommitOperationAdd
enc = lambda o: json.dumps(o, indent=1, sort_keys=True).encode()
ops = [CommitOperationAdd(path_in_repo=OUT + f"units/{key}/new200_000.json", path_or_fileobj=enc({"model": key, "provider": name, "prompt_hash": ns["PROMPT_HASH"], "model_cutoff": cutoff, "rows": rows})),
       CommitOperationAdd(path_in_repo=OUT + f"results/{key}.json", path_or_fileobj=enc({"model": key, "provider": name, "row": "large model via free API",
           "prompt_hash": ns["PROMPT_HASH"], "model_cutoff": cutoff, "note": "accuracy = agreement with Claude's labels, not ground truth; new200 only; ci95 = Wilson",
           "new200": sc}))]
api.create_commit(REPO, operations=ops, repo_type=RT, commit_message="bake-off API row (research only, not trading advice)")   # one commit
print("API_ROW_RESULT " + json.dumps({"model": key, "catalyst_acc": sc["catalyst_type"]["strict_acc"], "errors": sum(bool(r["error"]) for r in rows),
                                      "invented_quotes": sc["invented_quotes"]}))
