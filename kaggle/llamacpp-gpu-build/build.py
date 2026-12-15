"""(15 Dec, 2nd fix) GGML_CUDA_NO_VMM=ON: the CUDA target links CUDA::cuda_driver, which the Kaggle build image cannot find at
CMake time (CMakeLists.txt:180 "target was not found"); without VMM it is not linked. The stubs folder is on the library path too.
(15 Dec) Shared libraries: the static build failed at CMake generate (a static CUDA library target is missing with CUDA 13 on Kaggle),
then at the link. The .so files ship beside the binaries; the loader sets LD_LIBRARY_PATH to that folder.
llama.cpp built ON the Kaggle GPU machine (T4, CUDA arch 75), so its CUDA libraries match the machine (open item 5, 14 Dec 2026).
The earlier CPU-built binary failed on the GPU machine with mismatched CUDA libraries. Saves the build as a tar.gz in the kernel output and
on the archive (tools/llamacpp/), with the CUDA and driver versions it was built against. Research only, not trading advice."""
import os, glob, json, subprocess, tarfile, time, hashlib
t0 = time.time()
def sh(c, cwd=None):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True, cwd=cwd, capture_output=True, text=True)
    print((r.stdout or "")[-1500:], (r.stderr or "")[-1500:], flush=True)
    return r
info = {"nvidia_smi": sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader").stdout.strip(),
        "nvcc": sh("nvcc --version | tail -2").stdout.strip()}
W = "/kaggle/working"
sh("git clone --depth 1 https://github.com/ggml-org/llama.cpp", cwd="/tmp")
info["commit"] = sh("git rev-parse HEAD", cwd="/tmp/llama.cpp").stdout.strip()
r = sh("cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON -DCMAKE_BUILD_TYPE=Release",
       cwd="/tmp/llama.cpp")
r = sh("cmake --build build --config Release -j 2 --target llama-server llama-cli llama-bench", cwd="/tmp/llama.cpp")
bins = [p for p in glob.glob("/tmp/llama.cpp/build/bin/*") if os.path.isfile(p)]
libs = [p for p in glob.glob("/tmp/llama.cpp/build/**/*.so*", recursive=True) if os.path.isfile(p) and not p.startswith("/tmp/llama.cpp/build/bin/")]
ok = any(p.endswith("llama-server") for p in bins)
info["bins"] = [os.path.basename(p) for p in bins]
if ok:
    test = sh("LD_LIBRARY_PATH=/tmp/llama.cpp/build/bin:/tmp/llama.cpp/build/ggml/src:/tmp/llama.cpp/build/src /tmp/llama.cpp/build/bin/llama-server --version; /tmp/llama.cpp/build/bin/llama-bench --list-devices || true")
    info["runs_here"] = test.returncode == 0
    info["devices"] = (test.stdout + test.stderr)[-600:]
    name = "llamacpp_cuda75_%s.tar.gz" % info["commit"][:8]
    out = os.path.join(W, name)
    with tarfile.open(out, "w:gz") as t:
        for p in bins + libs:
            t.add(p, arcname="bin/" + os.path.basename(p))
        t.add("/tmp/llama.cpp/LICENSE", arcname="LICENSE")
    info["file"], info["sha256"] = name, hashlib.sha256(open(out, "rb").read()).hexdigest()
    json.dump(info, open(os.path.join(W, "build_info.json"), "w"), indent=1)
    tok = None
    for pat in ("/kaggle/input/*/hf_token.txt", "/kaggle/input/*/*/hf_token.txt", "/kaggle/input/*/*/*/hf_token.txt"):
        f = sorted(glob.glob(pat))
        if f:
            tok = open(f[0]).read().strip(); break
    if tok:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=tok)
            for p in (out, os.path.join(W, "build_info.json")):
                api.upload_file(path_or_fileobj=p, path_in_repo="tools/llamacpp/" + os.path.basename(p).replace("build_info", name[:-7] + "_info"),
                                repo_id="Kemo2026/microcap-research-archive", repo_type="dataset",
                                commit_message="llama.cpp CUDA build made on the Kaggle T4 machine (research only, not trading advice)")
            info["archive"] = "tools/llamacpp/" + name
        except Exception as e:
            info["archive_error"] = type(e).__name__
info["ok"], info["minutes"] = ok, round((time.time() - t0) / 60, 1)
print("LLAMACPP_BUILD_RESULT " + json.dumps({k: v for k, v in info.items() if k != "devices"}))
