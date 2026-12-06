#!/usr/bin/env bash
# Pull the latest (or a given) GRAB+ checkpoint from the Modal Volume to the laptop and, with --intel, on to the Intel
# laptop's ~/so101-models, where the sort rig finds it (`--sort-policy grabplus`, or the page's policy switch).
#
#   bash so101-lab/scripts/pull_grabplus.sh                # latest step_* of the run
#   bash so101-lab/scripts/pull_grabplus.sh 26000 --intel  # a given step, and copy it to the Intel laptop
#
# Lands in so101-lab/checkpoints/grabplus/<run>_step_<n>/ (+ a `latest` symlink); on Intel as
# ~/so101-models/grabplus_latest -> <run>_step_<n> (the name the chain's `sort:grabplus` policy loads).
set -euo pipefail
RUN=${RUN:-sk1_grabplus_all_s4init_26k}
VOL=so101-skill-segments
export MODAL_PROFILE=${MODAL_PROFILE:-b-viertel1999}
HERE=$(cd "$(dirname "$0")/.." && pwd)
DEST=$HERE/checkpoints/grabplus
modal_() { uv tool run --from modal modal "$@"; }

STEP=""; INTEL=0
for a in "$@"; do
  case $a in --intel) INTEL=1 ;; *) STEP=$a ;; esac
done
if [[ -z $STEP ]]; then
  STEP=$(modal_ volume ls $VOL runs/$RUN | sed -n 's/.*step_\([0-9]*\)$/\1/p' | sort -n | tail -1)
fi
[[ -n $STEP ]] || { echo "no step_* in runs/$RUN" >&2; exit 1; }
NAME=${RUN}_step_${STEP}
mkdir -p "$DEST"
if [[ ! -f $DEST/$NAME/model.safetensors ]]; then
  rm -rf "$DEST/.tmp_$NAME"; mkdir -p "$DEST/.tmp_$NAME"
  modal_ volume get $VOL runs/$RUN/step_$STEP "$DEST/.tmp_$NAME/"     # lands as .tmp_<name>/step_<n>/
  mv "$DEST/.tmp_$NAME/step_$STEP" "$DEST/$NAME"; rm -rf "$DEST/.tmp_$NAME"
fi
ln -sfn "$NAME" "$DEST/latest"
echo "local: $DEST/$NAME"
if (( INTEL )); then
  rsync -a "$DEST/$NAME" intel@intelhack-robot:so101-models/
  ssh intel@intelhack-robot "ln -sfn $NAME ~/so101-models/grabplus_latest && ls -la ~/so101-models/grabplus_latest"
fi
