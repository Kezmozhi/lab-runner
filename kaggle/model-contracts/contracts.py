"""Open models answer stored requests (24 Dec 2026). Research only, not trading advice. No outcome is read and nothing is judged here.
The requests (system text, answer schema, user texts) are files of the private archive, made by the lab's code; this public file holds none of them. Each block of requests becomes one
file of raw replies with a done marker, so a stopped session goes on where it ended. Which work is next is read from the archive:
  1. the bake-off set, for each model of MODELS whose blocks are not all there;
  2. else, when choice.json names a model, the full request list with that model, from the first block on.
llama.cpp and the two models are those of the lab's bake-offs of 14 and 15 Dec 2026 (T4; thinking off, temperature 0). One server over the session's GPUs, SLOTS requests at a time.
Budget: SESSION_HOURS a session and WEEK_HOURS an ISO week (one small file for each commit under budget/), of about 30 Kaggle GPU hours; the tagger has 10 of them.
Prints counts and status words only, and one line CONTRACTS_RESULT {...}; an error is printed as its type name."""
import glob, hashlib, io, json, os, re, shutil, subprocess, tarfile, time, urllib.error, urllib.request

T0 = time.time()
REPO, RT, ROOT = "Kemo2026/microcap-research-archive", "dataset", "contract_clocks/pilot_v1/reader_v1/"
LLAMA = "tools/llamacpp/llamacpp_cuda75_4f0f9685.tar.gz"
SESSION_HOURS, WEEK_HOURS = 9.0, 15.0
PORT, SLOTS, CONTEXT = 8080, 3, 16384                                        # 5,461 tokens a slot
COMMIT_GAP = 600                                                             # the archive refuses more than about 100 commits an hour from all lab jobs together
MODELS = {
    "qwen4-35b-a3b-iq3xxs": {"repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "files": ["Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
        "link": {"ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"}, "load": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "extra": {"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}},
    "gemma-4-26b-a4b-q4kxl": {"repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "files": ["gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"], "load": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        "extra": {"chat_template_kwargs": {"enable_thinking": False}}},
}
sha = lambda b: hashlib.sha256(b).hexdigest()
week = lambda: time.strftime("%G-W%V", time.gmtime())


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def names(folder, model, i):
    b = "%sreplies/%s/block_%04d" % (folder, model, i)
    return b + ".json", b + ".parquet"


def next_work(have, manifests, choice):
    """[(folder, model, [blocks without a marker])] in the order above; the full list only when the bake-off is whole and a model is chosen"""
    work = []
    b = manifests.get(ROOT + "bakeoff/")
    if b:
        for m in MODELS:
            left = [i for i in range(b["blocks"]) if names(ROOT + "bakeoff/", m, i)[0] not in have]
            if left:
                work.append((ROOT + "bakeoff/", m, left))
    f = manifests.get(ROOT + "requests/")
    if not work and f and choice and choice["model"] in MODELS and choice["prompt_sha256"] == f["prompt_sha256"]:
        left = [i for i in range(f["blocks"]) if names(ROOT + "requests/", choice["model"], i)[0] not in have]
        if left:
            work.append((ROOT + "requests/", choice["model"], left))
    return work


class Archive:
    def __init__(self):
        from huggingface_hub import HfApi, hf_hub_download
        for pat in ("/kaggle/input/*/hf_token.txt", "/kaggle/input/*/*/hf_token.txt", "/kaggle/input/*/*/*/hf_token.txt"):
            f = sorted(glob.glob(pat))
            if f:
                self.tok = open(f[0]).read().strip()
                break
        else:
            raise SystemExit("no token file")
        self.api, self.dl = HfApi(token=self.tok), hf_hub_download
        if self.api.repo_info(REPO, repo_type=RT).private is not True:
            raise SystemExit("the archive is not private")
        self.pending, self.last, self.counted = {}, time.time(), time.time()

    def files(self):
        return set(self.api.list_repo_files(REPO, repo_type=RT))

    def get(self, p):
        return self.dl(REPO, p, repo_type=RT, token=self.tok)

    def read(self, p):
        with open(self.get(p), "rb") as f:
            return f.read()

    def used(self, have):
        return sum(json.loads(self.read(p))["hours"] for p in have if p.startswith(ROOT + "budget/" + week() + "/"))

    def flush(self, force=False):
        """finished blocks in one commit, with the hours since the last one; add-only"""
        from huggingface_hub import CommitOperationAdd
        if not force and time.time() - self.last < COMMIT_GAP:
            return
        now = time.time()
        self.pending["%sbudget/%s/%d.json" % (ROOT, week(), int(now * 1000))] = json.dumps({"hours": round((now - self.counted) / 3600, 4)}).encode()
        for k in range(6):
            have = self.files()
            new = {p: b for p, b in self.pending.items() if p not in have}   # a try before may have stored them; nothing is written over
            if any(not p.startswith(ROOT) for p in new):
                raise RuntimeError("write outside the folder")
            if not new:
                break
            try:
                self.api.create_commit(REPO, operations=[CommitOperationAdd(p, b) for p, b in sorted(new.items())], repo_type=RT, commit_message="contract reader: %d files (inputs; research only)" % len(new))
                break
            except Exception as e:
                code = getattr(getattr(e, "response", None), "status_code", None)
                log("commit retry", type(e).__name__, code)
                time.sleep(600 if code == 429 else 60 * (k + 1))
        else:
            raise RuntimeError("commit failed")
        self.pending, self.last, self.counted = {}, time.time(), now


def start(a, m):
    """(process, version, folder): one llama.cpp server over the session's GPUs, as the lab ran both models before (the files are 15.5 and 17 GB: no single T4 holds one)"""
    if not os.path.exists("/tmp/llama/bin/llama-server"):
        with tarfile.open(a.get(LLAMA)) as t:
            t.extractall("/tmp/llama")
        for x in glob.glob("/tmp/llama/bin/*"):
            os.chmod(x, 0o755)
    free = lambda c: shutil.disk_usage(c).free if os.path.isdir(c) or not os.makedirs(c, exist_ok=True) else 0
    d = os.path.join(max(("/kaggle/tmp", "/tmp", "/kaggle/working"), key=free), "models_contracts")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    version = a.api.model_info(m["repo"]).sha
    for f in m["files"]:
        a.dl(m["repo"], f, local_dir=d, token=a.tok, revision=version)
    for s, t in (m.get("link") or {}).items():
        os.symlink(os.path.join(d, s), os.path.join(d, t))
    p = subprocess.Popen(["/tmp/llama/bin/llama-server", "-m", os.path.join(d, m["load"]), "-ngl", "99", "-c", str(CONTEXT), "--parallel", str(SLOTS), "--port", str(PORT), "--jinja", "--no-webui"],
                         stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH="/tmp/llama/bin:" + os.environ.get("LD_LIBRARY_PATH", "")))
    for _ in range(240):
        time.sleep(5)
        if p.poll() is not None:
            break
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=5) as r:
                if r.status == 200:
                    return p, version, d
        except Exception:
            pass
    p.kill()
    shutil.rmtree(d, ignore_errors=True)
    raise RuntimeError("no server started")


FORMS = [lambda s: {"type": "json_schema", "json_schema": {"name": "clauses", "strict": True, "schema": s}}, lambda s: {"type": "json_schema", "schema": s}, lambda s: {"type": "json_object", "schema": s}]
FORM = [0]                                                                   # the form this server takes is found once: HTTP 400 moves on to the next


def ask(man, extra, key, user):
    t, row = time.time(), {"key": key, "reply": "", "finish": "", "error": "", "prompt_tokens": 0, "completion_tokens": 0}
    for _ in range(len(FORMS) + 1):
        form = FORM[0]
        body = dict({"messages": [{"role": "system", "content": man["system"]}, {"role": "user", "content": user}], "temperature": 0, "seed": 7, "max_tokens": man["max_tokens"], "cache_prompt": True, "response_format": FORMS[form](man["schema"])}, **extra)
        try:
            req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                j = json.loads(r.read())
            c, u = j["choices"][0], j.get("usage") or {}
            row.update(reply=c["message"].get("content") or "", finish=str(c.get("finish_reason") or ""), error="", prompt_tokens=int(u.get("prompt_tokens") or 0), completion_tokens=int(u.get("completion_tokens") or 0))
            break
        except urllib.error.HTTPError as e:
            row["error"] = "HTTP %d" % e.code
            if e.code == 400 and form + 1 < len(FORMS) and not DONE[0]:
                FORM[0] = max(FORM[0], form + 1)
                continue
            break
        except Exception as e:
            row["error"] = type(e).__name__
            break
    if not row["error"]:
        DONE[0] += 1
    row["seconds"] = round(time.time() - t, 2)
    return row


DONE = [0]                                                                   # answers so far: once one came, a 400 is that request's own fault


def read_block(man, extra, keys, users):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(SLOTS) as ex:
        return list(ex.map(lambda x: ask(man, extra, *x), zip(keys, users)))


def main():
    subprocess.run("pip install -q -U huggingface_hub hf_xet pandas pyarrow", shell=True)
    import pandas as pd
    a = Archive()
    have = a.files()
    man = {f: json.loads(a.read(f + "manifest.json")) for f in (ROOT + "bakeoff/", ROOT + "requests/") if f + "manifest.json" in have}
    choice = json.loads(a.read(ROOT + "choice.json")) if ROOT + "choice.json" in have else None
    work, stop = next_work(have, man, choice), T0 + 3600 * min(SESSION_HOURS, WEEK_HOURS - a.used(have))
    res = {"finished": not work, "blocks_done": 0, "blocks_left": sum(len(w[2]) for w in work), "requests": 0, "errors": 0}
    a.counted = T0
    for folder, key, left in work:
        if time.time() > stop - 1800:
            break
        m, proc = MODELS[key], None
        FORM[0], DONE[0] = 0, 0
        try:
            proc, version, d = start(a, m)
            for i in left:
                if time.time() > stop:
                    break
                b = a.read("%sblock_%04d.parquet" % (folder, i))
                if sha(b) != man[folder]["block_sha256"][i]:
                    raise RuntimeError("a block differs from its manifest")
                A, t = pd.read_parquet(io.BytesIO(b)), time.time()
                rows = read_block(man[folder], m["extra"], A["key"], A["user"])
                wall, bad = time.time() - t, sum(bool(r["error"]) for r in rows)
                if bad > max(1, len(rows) // 5):
                    raise RuntimeError("too many request errors")
                f = io.BytesIO()
                pd.DataFrame(rows).to_parquet(f, index=False)
                marker, rp = names(folder, key, i)
                a.pending[rp] = f.getvalue()
                a.pending[marker] = json.dumps({"model": key, "model_file": m["repo"] + "/" + m["load"], "model_version": version, "server": LLAMA, "prompt_sha256": man[folder]["prompt_sha256"], "rows": len(rows),
                                                "errors": bad, "replies_sha256": sha(f.getvalue()), "wall_seconds": round(wall, 1)}, sort_keys=True).encode()
                res["blocks_done"] += 1
                res["blocks_left"] -= 1
                res["requests"] += len(rows)
                res["errors"] += bad
                a.flush()
        except Exception as e:                                               # the other model still gets its turn; the type only
            res["stopped_" + ("bakeoff" if "bakeoff" in folder else "requests")] = type(e).__name__
            log("stopped", type(e).__name__)
        finally:
            if proc:
                proc.kill()
                proc.wait()
                shutil.rmtree(d, ignore_errors=True)
    if work:
        a.flush(force=True)
    res.update(finished=res["blocks_left"] == 0, minutes=int((time.time() - T0) / 60))
    print("CONTRACTS_RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("CONTRACTS_RESULT " + json.dumps({"finished": False, "error": type(e).__name__}), flush=True)
