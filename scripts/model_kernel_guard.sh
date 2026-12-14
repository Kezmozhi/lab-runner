#!/usr/bin/env bash
# usage: scripts/model_kernel_guard.sh <kernel folder under kaggle/> <push|status>
# Open-model kernels (14 Dec 2026 plan). XT2 / amendment kernels have priority: yield while any is running or queued. At most one open-model
# GPU kernel at a time, so one Kaggle GPU slot always stays free for the lab. Never prints a key. Research only, not trading advice.
K="$1"; ACT="${2:-status}"
case "$K" in model-bakeoff|model-tagger|model-embed|model-chronos) ;; *) echo "unknown kernel $K"; exit 1;; esac
mine="llamacpp-gpu-build model-bakeoff model-tagger model-embed model-chronos"
gpu_mine="llamacpp-gpu-build model-bakeoff model-tagger"
slugs=$(kaggle kernels list --mine --sort-by dateRun --page-size 25 --csv 2>/dev/null | tail -n +2 | cut -d, -f1 | sed 's#.*/##')
busy_mine=""; busy_lab=""
for s in $(echo "$slugs $mine" | tr ' ' '\n' | sort -u); do
  st=$(kaggle kernels status "kareemelsheikh2026/$s" 2>&1 | tail -1 | sed 's/[A-Za-z0-9_-]\{30,\}/[masked]/g')
  case "$st" in
    *RUNNING*|*QUEUED*|*running*|*queued*)
      echo "$s: $st"
      case " $mine " in *" $s "*) busy_mine="$busy_mine $s";; *) busy_lab="$busy_lab $s";; esac;;
  esac
done
echo "running/queued, open-model kernels:${busy_mine:- none}; lab kernels:${busy_lab:- none}"
[ "$ACT" = "push" ] || exit 0
case " $busy_mine " in *" $K "*) echo "$K is already running: not pushed"; exit 0;; esac
if echo " $busy_lab " | grep -Eq ' (a[6-9][0-9][a-z0-9-]*|xt[a-z0-9-]*) '; then echo "an XT2/amendment kernel is running or queued: yielding"; exit 0; fi
gpu=$(python3 -c "import json;print(json.load(open('kaggle/$K/kernel-metadata.json')).get('enable_gpu'))")
if [ "$gpu" = "True" ]; then
  for s in $busy_mine; do case " $gpu_mine " in *" $s "*) echo "open-model GPU kernel $s is running: not pushed"; exit 0;; esac; done
fi
kaggle kernels push -p "kaggle/$K" 2>&1 | sed 's/[A-Za-z0-9_-]\{30,\}/[masked]/g' | tail -3
