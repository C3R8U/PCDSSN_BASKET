#!/usr/bin/env bash
# Set BASKET_ROOT, FEATURE_CACHE, RUN_ROOT and the four extractor paths before running.
set -euo pipefail
cd "$(dirname "$0")"
root="${BASKET_ROOT:?}"
cache="${FEATURE_CACHE:?}"
out="${RUN_ROOT:?}"
case "$1" in
  download) python data.py "$root" --fetch videos ;;
  audit) python data.py "$root" ;;
  extract) python extract.py "$root" "$cache" ;;
  main|grid) python train.py "$root" "$cache" "$out" "$1" ;;
  compare|sensitivity) python analysis.py "$root" "$cache" "$out" "$1" ;;
  threshold)
    for t in 0.55 0.60 0.65 0.70 0.75; do
      python extract.py "$root" "$cache/$t" --threshold "$t"
      python audit.py "$root" "$cache/$t" "$out/identity/$t"
    done
    python train.py "$root" "$cache" "$out/threshold" threshold ;;
  length)
    for n in 4 8 12 16 20 24 28 32; do
      python extract.py "$root" "$cache/$n" --clips "$n"
    done
    python train.py "$root" "$cache" "$out/length" length ;;
  *) exit 2 ;;
esac
