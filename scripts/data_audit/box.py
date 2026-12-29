"""The private archive for the data audit of 29 December 2026. Reads input files only and writes only into its own folder data_audit_v1/. Research only, not trading advice."""
import datetime, json, os, time
REPO, HOME = "Kemo2026/microcap-research-archive", "data_audit_v1/"
SHUT = ("a111_rounds_v1", "a111_rounds_v2/round_3", "spikes3y_a_v1/locked", "spikes3y_a_new_v1", "reddit", "outcomes", "week_score", "restart_list")


def allowed(p):
    return not any(x in p for x in SHUT)


def quiet(now=None):
    """the quiet hours of the archive, UTC 13:25 to 15:32 and 23:25 to 07:32"""
    n = now or datetime.datetime.now(datetime.timezone.utc); m = n.hour * 60 + n.minute
    return 13 * 60 + 25 <= m <= 15 * 60 + 32 or m >= 23 * 60 + 25 or m <= 7 * 60 + 32


class Box:
    def __init__(self):
        from huggingface_hub import HfApi, HfFileSystem
        self.t = os.environ["HF_TOKEN"]; self.api = HfApi(token=self.t); self.fs = HfFileSystem(token=self.t); self.out = {}

    def get(self, p):
        if not allowed(p):
            raise PermissionError("closed")
        from huggingface_hub import hf_hub_download
        return hf_hub_download(REPO, p, repo_type="dataset", token=self.t, local_dir="/tmp/box")

    def open(self, p):
        if not allowed(p):
            raise PermissionError("closed")
        return self.fs.open("datasets/" + REPO + "/" + p, "rb")

    def drop(self, p):
        q = "/tmp/box/" + p
        if os.path.exists(q):
            os.remove(q)

    def keep(self, name, obj):
        self.out[name] = obj

    def store(self, after=None):
        """one commit for the whole step; waits up to 75 minutes for the day window, never stores in the night window; 'after' = UTC hour and minute before which nothing is stored (at most four commits an hour)"""
        from huggingface_hub import CommitOperationAdd
        after = after or os.environ.get("STORE_AFTER", "")
        if after:
            for _ in range(150):
                n = datetime.datetime.now(datetime.timezone.utc)
                if n.strftime("%H:%M") >= after:
                    break
                time.sleep(60)
        for _ in range(75):
            if not quiet():
                break
            time.sleep(60)
        if quiet():
            print("COUNT held back in the quiet hours", 1); return
        ops = []
        for name, obj in self.out.items():
            q = "/tmp/" + name.replace("/", "_")
            json.dump(obj, open(q, "w"), indent=0, default=lambda x: x.item() if hasattr(x, "item") else str(x))
            ops.append(CommitOperationAdd(path_in_repo=HOME + name, path_or_fileobj=q))
        self.api.create_commit(REPO, ops, commit_message="data audit: counts of input files", repo_type="dataset")
        print("STORED files", len(ops))
