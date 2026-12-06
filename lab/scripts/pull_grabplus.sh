#!/usr/bin/env bash
# Pull the latest (or a given) GRAB+ checkpoint from the Modal Volume to the laptop and, with --intel, on to the Intel
# laptop's ~/so101-models, where the sort rig finds it (`--sort-policy grabplus`, or the page's policy switch).
#
#   bash so101-lab/scripts/pull_grabplus.sh                # latest step_* of the run
#   bash so101-lab/scripts/pull_grabplus.sh 26000 --intel  # a given step, and copy it to the Intel laptop
#   bash so101-lab/scripts/pull_grabplus.sh --model s4low --intel   # s4-low (calm teacher) instead of GRAB+
#   bash so101-lab/scripts/pull_grabplus.sh --model xo --intel      # XO (all four pieces, hand + top view)
#
# Lands in so101-lab/checkpoints/<model>/<run>_step_<n>/ (+ a `latest` symlink); on Intel as
# ~/so101-models/<model>_latest -> <run>_step_<n> (the name the chain's `sort:<model>` policy loads).
set -euo pipefail
MODEL=grabplus
for ((i = 1; i <= $#; i++)); do [[ ${!i} == --model ]] && { j=$((i + 1)); MODEL=${!j}; }; done
case $MODEL in
  grabplus) RUN=${RUN:-sk1_grabplus_all_s4init_26k} ;;
  s4low) RUN=${RUN:-s4low_v1_s4init_10k} ;;
  xo) RUN=${RUN:-sk1_xo_realcam_s4init_30k} ;;
  *) echo "unknown --model $MODEL (grabplus | s4low | xo)" >&2; exit 1 ;;
esac
VOL=so101-skill-segments
export MODAL_PROFILE=${MODAL_PROFILE:-b-viertel1999}
HERE=$(cd "$(dirname "$0")/.." && pwd)
DEST=$HERE/checkpoints/$MODEL
modal_() { uv tool run --from modal modal "$@"; }

STEP=""; INTEL=0
skip=0
for a in "$@"; do
  if (( skip )); then skip=0; continue; fi
  case $a in --intel) INTEL=1 ;; --model) skip=1 ;; *) STEP=$a ;; esac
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
  ssh intel@intelhack-robot "ln -sfn $NAME ~/so101-models/${MODEL}_latest && ls -la ~/so101-models/${MODEL}_latest"
fi
