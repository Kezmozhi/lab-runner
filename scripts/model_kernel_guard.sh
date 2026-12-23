#!/usr/bin/env bash
# usage: scripts/model_kernel_guard.sh <kernel folder under kaggle/> <push|status>
# Open-model kernels (14 Dec 2026 plan). The lab research kernels (XT2, amendments) are CPU kernels and take no GPU slot. At most one open-model
# GPU kernel at a time, so one Kaggle GPU slot always stays free for the lab. Never prints a key. Research only, not trading advice.
K="$1"; ACT="${2:-status}"
case "$K" in model-bakeoff|model-tagger|model-embed|model-chronos|model-reddit|model-contracts) ;; *) echo "unknown kernel $K"; exit 1;; esac
mine="llamacpp-gpu-build model-bakeoff model-tagger model-embed model-chronos model-reddit model-contracts"
gpu_mine="llamacpp-gpu-build model-bakeoff model-tagger model-reddit model-contracts"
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
# (audit 2, 14 Dec) XT2, amendment and lab-micro-history kernels are CPU kernels (enable_gpu false): they take no GPU slot, so no wait for them.
gpu=$(python3 -c "import json;print(json.load(open('kaggle/$K/kernel-metadata.json')).get('enable_gpu'))")
if [ "$gpu" = "True" ]; then
  for s in $busy_mine; do case " $gpu_mine " in *" $s "*) echo "open-model GPU kernel $s is running: not pushed"; exit 0;; esac; done
fi
kaggle kernels push -p "kaggle/$K" 2>&1 | sed 's/[A-Za-z0-9_-]\{30,\}/[masked]/g' | tail -3
