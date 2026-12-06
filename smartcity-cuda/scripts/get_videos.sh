#!/usr/bin/env bash
# Downloads the test videos into data/ (needs internet, e.g. a Kaggle notebook
# with Internet = On). Already-downloaded files are skipped.
#
# Source: Tiago Silva, "Dataset for Traffic Evaluation", Zenodo, 2024,
#         DOI 10.5281/zenodo.14041920, CC BY 4.0.
# NOTE: these clips appear to come from a YouTube channel's footage (channel
# logo in the corner). Use them for development only; do NOT publish frames or
# GIFs from them in the public repository.
#
# Usage (from the repository root): bash scripts/get_videos.sh
set -euo pipefail
mkdir -p data
BASE="https://zenodo.org/records/14041920/files"

get() {  # $1 = name on Zenodo (URL-encoded), $2 = local name
  if [ -s "data/$2" ]; then
    echo "data/$2 already present"
  else
    echo "downloading $2 ..."
    wget -q -O "data/$2" "${BASE}/$1?download=1"
  fi
}

get "video4.mp4"         "video4.mp4"          # main demo junction (18 s)
get "video6.mp4"         "video6.mp4"          # same junction, other time (9 s)
get "rlr_occasions.mp4"  "rlr_occasions.mp4"   # screen-recorded compilation (Step 4 lesson)
ls -lh data/
