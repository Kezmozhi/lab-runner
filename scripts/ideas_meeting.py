"""Ideas meeting (23 Dec 2026): free external models each answer one prompt once. Research only, not trading advice.
Reads meeting/<meeting>/round<r>_prompt.md of the PRIVATE lab repo at the commit given (LAB_REPO_TOKEN); writes to
studies/ideas_meeting/<meeting>/round<r>/ of the private archive (HF_TOKEN) in ONE commit: <provider>__<model>_<UTC time>.md per answer and
index_<UTC time>.json, so a second run of a round never overwrites the first.
Groq: up to 4 models. No price filter: Groq's model list shows its paid-plan prices, but the lab's key is a free-plan key (rate-limited, not billed) and
calling openai/gpt-oss-120b with it is the lab's standing use (bakeoff_api_row.py, lab_night_watch.yml). Ids that state a size under 20b are skipped.
OpenRouter: 6 ":free" models, both listed prices zero, data_collection=deny. A model that answers HTTP 404 (no free host left under "deny") is replaced
by the next vendor's, until 3 have answered or 10 were tried. One model per vendor per provider, Qwen first on both.
Never the Gemini API: "gemini" ids are refused, Google's vendor is left out on OpenRouter and its provider "google-ai-studio" is ignored there, because
the free Gemma ids are served by that same API.
This log is PUBLIC: it prints model ids, status words and counts only; never the prompt, an answer, a header or an exception message.
env: MEETING, ROUND, COMMIT, LAB_REPO_TOKEN, HF_TOKEN, GROQ_API_KEY, OPENROUTER_API_KEY (never printed); optional MEETING_MODELS = "groq:<id>,openrouter:<id>:free"."""
import json, os, re, sys, time, urllib.error, urllib.request
REPO, RT, ROOT = "Kemo2026/microcap-research-archive", "dataset", "studies/ideas_meeting"
LAB = "https://api.github.com/repos/Kemo-Stock/microcap-signal-lab-data/contents/"
BASE = {"groq": "https://api.groq.com/openai/v1", "openrouter": "https://openrouter.ai/api/v1"}
KEY = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
CAP = {"groq": 4, "openrouter": 6}
MAX_TRIED, ENOUGH, MIN_B, MIN_CHARS = 10, 3, 20, 200             # OpenRouter replacements; Groq size floor (billions); shortest real answer
# preference: patterns on the id, best first; after them any other vendor, largest context first
PREF = {"groq": [r"qwen", r"openai/gpt-oss-120b", r"moonshotai/|kimi", r"meta-llama/|^llama|meta-models/"],
        "openrouter": [r"qwen/", r"x-ai/", r"deepseek/", r"z-ai/|zhipu|thudm/", r"mistralai/", r"meta-llama/|meta-models/", r"nvidia/", r"microsoft/"]}
WANTED = {"qwen": "qwen", "grok": "x-ai"}          # the public lines always say whether these were found
NOT_CHAT = re.compile(r"whisper|tts|guard|orpheus|playai|compound|embed|rerank|moderation|toolcall|content-safety|speech|audio", re.I)
SAFE_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._/:-]{0,119}")      # ids come from outside: nothing else reaches the log or a file name
SYSTEM = "You are one seat in an ideas meeting. The user message is the brief. Answer in the requested shape only."
CUT, TRY_S, GAP_S, RETRIES, BUDGET_S = 12000, 120, 3, 3, 780       # after BUDGET_S no new call starts, so the commit fits in the job's 20 minutes


class Archive:
    def __init__(self, tok):
        from huggingface_hub import HfApi
        self.api = HfApi(token=tok)

    def write(self, files, msg):
        from huggingface_hub import CommitOperationAdd
        self.api.create_commit(REPO, repo_type=RT, commit_message=msg,
                               operations=[CommitOperationAdd(path_in_repo=p, path_or_fileobj=b) for p, b in files.items()])


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):            # urllib would send the Authorization header on to the new host
        return None


OPEN = urllib.request.build_opener(NoRedirect)


def lab_read(path, commit):
    """text of one file of the private lab repo at that commit, or None on HTTP 404 (GitHub says the same for no file, no commit and no access)"""
    req = urllib.request.Request(LAB + path + "?ref=" + commit, headers={
        "Authorization": "Bearer " + os.environ["LAB_REPO_TOKEN"], "Accept": "application/vnd.github.raw+json", "User-Agent": "lab-ideas-meeting/1"})
    try:
        with OPEN.open(req, timeout=60) as r: return r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        e.close()
        if e.code == 404: return None
        raise


def http(provider, path, body, deadline):
    """(json or None, status word). HTTP 429 waits and tries again up to RETRIES times (OpenRouter: once more after 60 s); any other error is a status word."""
    tries = RETRIES + (provider == "openrouter")
    for k in range(tries + 1):
        wait = 20 * (k + 1)
        try:
            req = urllib.request.Request(BASE[provider] + path, data=None if body is None else json.dumps(body).encode(), headers={
                "Authorization": "Bearer " + os.environ[KEY[provider]], "Content-Type": "application/json", "User-Agent": "lab-ideas-meeting/1"})
            end, buf = time.monotonic() + TRY_S, b""
            with OPEN.open(req, timeout=TRY_S) as r:
                while True:                          # a server that keeps the line open with blanks must still stop at TRY_S
                    part = r.read1(65536)
                    if not part: break
                    buf += part
                    if time.monotonic() > end: raise TimeoutError
            j = json.loads(buf)
            err = j.get("error") if isinstance(j, dict) else None
            if not err: return j, "ok"
            code = err.get("code") if isinstance(err, dict) else None      # OpenRouter can answer 200 with only an error in the body
            if code != 429: return None, "HTTP %d" % code if isinstance(code, int) else "error-in-body"
        except urllib.error.HTTPError as e:
            code, after = e.code, e.headers.get("Retry-After") or ""
            e.close()
            if code != 429: return None, "HTTP %d" % code
            if re.fullmatch(r"\d+(\.\d+)?", after): wait = float(after) + 1
        except Exception as e:
            return None, type(e).__name__
        wait = 60 if k == RETRIES else min(60, wait)
        if k == tries or time.monotonic() + wait > deadline: break
        time.sleep(wait)
    return None, "HTTP 429"


def vendor(mid):
    m = mid.lower()
    for pat, v in ((r"gpt-oss", "openai"), (r"^llama|^meta", "meta-llama"), (r"^qwen", "qwen"), (r"^deepseek", "deepseek"), (r"^kimi|^moonshot", "moonshotai"),
                   (r"^z-ai|^zhipu|^thudm|^glm", "z-ai"), (r"^gemma|^google", "google")):
        if re.search(pat, m): return v
    return m.split("/")[0]


def free(provider, m):
    """OpenRouter: the id ends in :free and both listed prices are zero. Groq: always (a free-plan key, see the header)."""
    if provider == "groq": return True
    p = m.get("pricing")
    try: return m["id"].endswith(":free") and all(float(p[k]) == 0 for k in ("prompt", "completion"))
    except (TypeError, ValueError, KeyError): return False


def refused(provider, mid):
    return "gemini" in mid.lower() or (provider == "openrouter" and vendor(mid) in ("google", "openrouter"))    # openrouter/... = a router, not a model


def usable(provider, m):
    out = (m.get("architecture") or {}).get("output_modalities")
    return (bool(SAFE_ID.fullmatch(m["id"])) and not refused(provider, m["id"]) and not NOT_CHAT.search(m["id"]) and m.get("active") is not False
            and (not out or out == ["text"]) and free(provider, m)
            and not (provider == "groq" and ("allam" in m["id"].lower() or 0 < size(m)[1] < MIN_B)))


def size(m):
    ctx = m.get("context_length") or m.get("context_window") or 0
    b = max([float(x) for x in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)b(?![a-z0-9])", m["id"].lower())] or [0])
    return ctx, b


def choose(provider, listed, cap):
    ok, picked = [m for m in listed if usable(provider, m)], {}
    def rank(m):
        c, b = size(m)
        return (-b, -c, m["id"]) if provider == "groq" else (-c, -b, m["id"])
    for pat in PREF[provider] + [r""]:
        for m in sorted((m for m in ok if re.search(pat, m["id"].lower())), key=rank):
            if len(picked) < cap: picked.setdefault(vendor(m["id"]), m)
    return list(picked.values())


def extra(provider, m):
    """free seats have 2200 tokens in all: reasoning models are asked for the least thinking they list, or the answer would come back empty"""
    if provider == "groq": return {"reasoning_effort": "low"} if "gpt-oss" in m["id"] else {}
    e = {"provider": {"data_collection": "deny", "ignore": ["google-ai-studio"]}}
    have = (m.get("reasoning") or {}).get("supported_efforts") or []
    low = next((x for x in ("low", "minimal", "none", "medium") if x in have), None)
    return dict(e, reasoning={"effort": low}) if low else e


def ask(provider, m, prompt, deadline):
    j, st = http(provider, "/chat/completions", {"model": m["id"], "temperature": 0.9, "max_tokens": 2200, "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], **extra(provider, m)}, deadline)
    if j is None: return "", st
    try: txt = j["choices"][0]["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError): return "", "bad-reply"
    if not isinstance(txt, str) or not txt.strip(): return "", "empty"
    return txt, "answered" if len(txt.strip()) >= MIN_CHARS else "too-short"


def plan(deadline):
    """[(provider, model dict or None, id to show, status when it is not called)], and the spare OpenRouter seats"""
    want, seats = [x.strip() for x in os.environ.get("MEETING_MODELS", "").split(",") if x.strip()], []
    spare = []
    for w in want:
        if w.partition(":")[0] not in BASE: seats.append(("?", None, "(bad override)", "refused"))
    for prov in BASE:
        mine = [w.partition(":")[2] for w in want if w.partition(":")[0] == prov]
        if want and not mine: continue
        if not os.environ.get(KEY[prov]):
            print("skipped: %s not set" % KEY[prov]); continue
        j, st = http(prov, "/models", None, deadline)
        data = j.get("data") if isinstance(j, dict) else None
        if not isinstance(data, list):
            seats.append((prov, None, "(model list)", st if j is None else "bad-reply")); continue
        listed = [m for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)]
        if want:
            by = {m["id"]: m for m in listed}
            for mid in dict.fromkeys(mine):
                if not SAFE_ID.fullmatch(mid): seats.append((prov, None, "(bad id)", "refused"))
                elif refused(prov, mid): seats.append((prov, None, mid, "refused"))
                elif mid not in by: seats.append((prov, None, mid, "not-listed"))
                elif not free(prov, by[mid]): seats.append((prov, None, mid, "not-free"))
                else: seats.append((prov, by[mid], mid, None))
            continue
        got = choose(prov, listed, MAX_TRIED if prov == "openrouter" else CAP[prov])
        for name, v in WANTED.items():
            hit = next((m["id"] for m in got if vendor(m["id"]) == v), None)
            print("%s %s: %s" % (prov, name, "found " + hit if hit else ("not available for free" if prov == "openrouter" else "listed but not usable") if any(vendor(m["id"]) == v for m in listed) else "not listed"))
        new = [(prov, m, m["id"], None) for m in got]
        seats += new[:CAP[prov]]; spare += new[CAP[prov]:]
    return seats, spare


def main(archive=Archive):
    meeting, rnd, commit = (os.environ.get(k, "") for k in ("MEETING", "ROUND", "COMMIT"))
    if not re.fullmatch(r"[0-9A-Za-z_-]{1,40}", meeting) or rnd not in ("1", "2") or not re.fullmatch(r"[0-9a-f]{40}", commit):
        print("refused: meeting must match ^[0-9A-Za-z_-]{1,40}$, round must be 1 or 2, commit must be 40 hex"); return 2
    if not re.fullmatch(r"[A-Za-z0-9._/:,-]{0,400}", os.environ.get("MEETING_MODELS", "")):
        print("refused: models must match ^[A-Za-z0-9._/:,-]{0,400}$"); return 2
    for k in ("LAB_REPO_TOKEN", "HF_TOKEN"):
        if not os.environ.get(k):
            print("skipped: %s not set" % k); return 0
    where = "%s/%s/round%s" % (ROOT, meeting, rnd)
    name = "meeting/%s/round%s_prompt.md" % (meeting, rnd)
    try: prompt = lab_read(name, commit)
    except Exception as e:
        print("prompt read failed: " + ("HTTP %d" % e.code if isinstance(e, urllib.error.HTTPError) else type(e).__name__)); return 1
    if not prompt or not prompt.strip():
        print("missing: " + name); return 0
    deadline, files, index, called = time.monotonic() + BUDGET_S, {}, [], False
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    seats, spare = plan(deadline)
    for prov, m, mid, st in seats:                   # OpenRouter's seats are last, so a replacement joins at the end of the list
        txt, sec = "", 0.0
        if st is None:
            if called: time.sleep(GAP_S)
            t = time.monotonic()
            if t > deadline: st = "no-time-left"
            else:
                called = True
                txt, st = ask(prov, m, prompt, deadline)
                txt, sec = txt[:CUT], round(time.monotonic() - t, 1)
        if st == "answered": files["%s/%s__%s_%s.md" % (where, prov, re.sub(r"[/:]", "_", mid), stamp)] = txt.encode("utf-8", "replace")
        index.append({"provider": prov, "model": mid, "status": st, "characters": len(txt), "seconds": sec})
        print("%s %s %s %d" % (prov, mid, st, len(txt)), flush=True)
        if prov == "openrouter" and st == "HTTP 404" and spare and sum(r["provider"] == prov and r["status"] == "answered" for r in index) < ENOUGH:
            seats.append(spare.pop(0))
    n = sum(r["status"] == "answered" for r in index)
    if index:
        files["%s/index_%s.json" % (where, stamp)] = json.dumps(index, indent=1).encode()
        try: archive(os.environ["HF_TOKEN"]).write(files, "ideas meeting %s round %s: %d answers (research only, not trading advice)" % (meeting, rnd, n))
        except Exception as e:
            print("archive write failed: " + type(e).__name__); return 1
    print("IDEAS_MEETING_RESULT " + json.dumps({"meeting": meeting, "round": int(rnd), "answered": n, "failed": len(index) - n}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
