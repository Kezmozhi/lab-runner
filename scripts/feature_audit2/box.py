"""Second feature audit: reading the private archive (inputs only, nothing after 30 June 2025) and writing into its own folder. Research only, not trading advice."""
import json, os
REPO, HOME = "Kemo2026/microcap-research-archive", "feature_audit2_v1/"
SHUT = ("a111_rounds_v1", "a111_rounds_v2/round_3", "spikes3y_a_v1/locked", "spikes3y_a_new_v1", "restart_list", "reddit", "feature_audit_v1", "/2025-07", "/2025-08", "/2025-09", "/2025-10", "/2025-11", "/2025-12", "2026-")


class Box:
    def __init__(self):
        from huggingface_hub import HfApi
        self.t = os.environ["HF_TOKEN"]; self.api = HfApi(token=self.t); self.home = "/tmp/box"

    def get(self, p):
        q = p.replace("sandbox_backup_2026-11-10/", "")
        if any(x in q for x in SHUT):
            raise PermissionError("closed")
        from huggingface_hub import hf_hub_download
        return hf_hub_download(REPO, p, repo_type="dataset", token=self.t, local_dir=self.home)

    def put(self, name, obj):
        """one commit; called once at the end of a run, never in the quiet hours of the archive (UTC 13:25 to 15:32 and 23:25 to 07:32): then nothing is stored and the step is run again later"""
        import datetime as dt
        t = dt.datetime.now(dt.timezone.utc); m = t.hour * 60 + t.minute
        if 805 <= m <= 932 or m >= 1405 or m <= 452:
            print("COUNT held back in the quiet hours", 1); return
        self.api.upload_file(path_or_fileobj=json.dumps(obj, default=plain).encode(), path_in_repo=HOME + name, repo_id=REPO, repo_type="dataset", commit_message="feature_audit2 " + name)


def plain(x):
    if hasattr(x, "item"):
        return x.item()
    return str(x)
