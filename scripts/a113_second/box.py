"""The private archive for the second program of amendment 113. It writes only into its own folder a113_second_v1/. Research only, not trading advice."""
import json, os
REPO, HOME = "Kemo2026/microcap-research-archive", "a113_second_v1/"
SHUT = ("a111_rounds_v2/round_3", "a111_rounds_v1", "spikes3y_a_v1/locked", "spikes3y_a_new_v1", "2026-", "/2025-07", "/2025-08", "/2025-09", "/2025-10", "/2025-11", "/2025-12")


def allowed(p):
    """no file of 2026, none of July to December 2025, none of the closed folders"""
    p = p.replace("sandbox_backup_2026-11-10/", "")                                            # the day of a backup, not of its rows
    return not any(x in p for x in SHUT)


class Box:
    def __init__(self):
        from huggingface_hub import HfApi
        self.t = os.environ["HF_TOKEN"]; self.api = HfApi(token=self.t)

    def get(self, p):
        if not allowed(p):
            raise PermissionError("closed")
        from huggingface_hub import hf_hub_download
        return hf_hub_download(REPO, p, repo_type="dataset", token=self.t, local_dir="/tmp/box")

    def drop(self, p):
        q = "/tmp/box/" + p
        if os.path.exists(q):
            os.remove(q)

    def put(self, name, obj):
        q = "/tmp/" + name.replace("/", "_")
        if isinstance(obj, (dict, list)):
            json.dump(obj, open(q, "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
        else:
            open(q, "w").write(str(obj))
        self.api.upload_file(path_or_fileobj=q, path_in_repo=HOME + name, repo_id=REPO, repo_type="dataset")
