"""Builds the Kaggle kernel of amendment 93 erratum 4's A93E4-19 wiring columns check (lab code/lab/a93/wiring_columns_check.py), inputs only.
The lab code (the modules in FILES) is packed from a lab checkout into the kernel script, so the kernel needs no GitHub
token; it reads the archive with the token file of the private dataset kareemelsheikh2026/lab-hf-token and never prints it.
usage: python3 scripts/xt2_wiring_kernel.py build <lab checkout> <out folder>
Research only, not trading advice."""
import base64, glob, hashlib, io, json, os, subprocess, sys, tarfile

SLUG = "kareemelsheikh2026/xt2-wiring-columns-check"
# the modules the check imports (a Kaggle script must stay small; a larger bundle was refused with 400 on 15 Dec 2026)
FILES = ["code/lab/gate_common.py", "code/lab/a72_stage5.py", "code/lab/a72_driver.py"] + ["code/lab/a93/%s.py" % m for m in (
    "archive_inputs", "builder", "block_g", "loader", "gates", "wiring_columns_check")]
BOOT = r'''"""A93E4-19 wiring columns check (amendment 93 erratum 4), inputs only. Lab commit %(sha)s. Research only, not trading advice."""
import base64, hashlib, io, os, subprocess, sys, tarfile
LAB_COMMIT = "%(sha)s"
CODE_SHA256 = "%(code_sha)s"
raw = base64.b64decode(BUNDLE)
assert hashlib.sha256(raw).hexdigest() == CODE_SHA256, "the packed lab code differs from its recorded SHA-256"
root = "/kaggle/tmp/lab"
tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").extractall(root)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "huggingface_hub"], check=False)
sys.path[:0] = [os.path.join(root, "code/lab/a93"), os.path.join(root, "code/lab")]
os.makedirs("/kaggle/tmp/hf", exist_ok=True)
import wiring_columns_check as WC
WC.main(["--out", "/kaggle/working/out", "--lab-commit", LAB_COMMIT, "--code-sha256", CODE_SHA256])
'''


def bundle(lab):
    files = [os.path.join(lab, f) for f in FILES]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as t:
        for f in files:
            ti = t.gettarinfo(f, arcname=os.path.relpath(f, lab))
            ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
            with open(f, "rb") as fh:
                t.addfile(ti, fh)
    return buf.getvalue(), len(files)


def build(lab, out):
    os.makedirs(out, exist_ok=True)
    raw, n = bundle(lab)
    sha = subprocess.run(["git", "-C", lab, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    code = "BUNDLE = %r\n" % base64.b64encode(raw).decode() + BOOT % {"sha": sha, "code_sha": hashlib.sha256(raw).hexdigest()}
    p = os.path.join(out, "xt2-wiring-columns-check.py")
    with open(p, "w") as f:
        f.write(code)
    meta = {"id": SLUG, "title": "xt2-wiring-columns-check", "code_file": "xt2-wiring-columns-check.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": ["kareemelsheikh2026/lab-hf-token"],
            "kernel_sources": [], "competition_sources": [], "model_sources": []}
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("built: %d lab files, lab commit %s, code SHA-256 %s, script SHA-256 %s" % (n, sha, hashlib.sha256(raw).hexdigest(),
                                                                                     hashlib.sha256(open(p, "rb").read()).hexdigest()))
    return p


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        sys.exit(2)
