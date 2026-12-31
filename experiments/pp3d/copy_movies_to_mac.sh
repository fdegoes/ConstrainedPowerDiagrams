#!/bin/sh
# Copies the 8 RenderMan movies of the 3D runs (and their speed scales, vmax.txt) from the shared workspace to
# a folder on this Mac, keeping their layout:
#   DEST/{full,full-viscous}/render-prman/{corridor,drop}/{pp,ppa8}.mp4
# Run on the Mac, where /pixar/ws is mounted:
#   sh experiments/pp3d/copy_movies_to_mac.sh [DEST] [SRC]
# DEST defaults to ~/Desktop/pp3d-movies, SRC to the run directory of the Linux machine.
DEST=${1:-$HOME/Desktop/pp3d-movies}
SRC=${2:-/pixar/ws/users/fernando/ConstrainedPowerDiagrams/experiments/pp3d/runs/linux-2026-12-04}
[ -d "$SRC" ] || { echo "no $SRC (is /pixar/ws mounted?)"; exit 1; }
n=0
for f in "$SRC"/full/render-prman/*/*.mp4 "$SRC"/full/render-prman/*/vmax.txt "$SRC"/full-viscous/render-prman/*/*.mp4; do
    [ -f "$f" ] || continue
    rel=${f#"$SRC"/}
    mkdir -p "$DEST/$(dirname "$rel")" || exit 1
    cp -p "$f" "$DEST/$rel" || exit 1
    echo "$rel"
    n=$((n + 1))
done
echo "copied $n files to $DEST"
