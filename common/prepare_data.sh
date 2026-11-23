#!/bin/bash
# Unpack the GDRBench image archive (datasets/gdrbench_images.zip), wire up the expected layout,
# and build the FOV masks FundusAug needs.
#
# Expected final layout (dataset/GDRBench.py reads images/ and splits/):
#   datasets/GDRBench/images/<DOMAIN>/<grade>/*.png
#   datasets/GDRBench/masks/<DOMAIN>/<grade>/*.png
#   datasets/GDRBench/splits/<DOMAIN>_{train,crossval}.txt

set -uo pipefail

PROJ_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_DIR=$PROJ_ROOT/datasets
ZIP=$DATA_DIR/gdrbench_images.zip
ROOT=$DATA_DIR/GDRBench

test -f "$ZIP" || { echo "FATAL: put the GDRBench image archive at $ZIP"; exit 1; }
echo "archive: $(du -h "$ZIP" | cut -f1)"

echo "=== unzipping $(date) ==="
# no unzip binary in this image, so extract with Python's zipfile
python - "$ZIP" "$DATA_DIR" <<'PYEOF' || { echo "FATAL: unzip failed"; exit 1; }
import sys, zipfile
zip_path, dest = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(zip_path) as z:
    members = z.infolist()
    print('  {} entries'.format(len(members)), flush=True)
    for i, m in enumerate(members, 1):
        z.extract(m, dest)
        if i % 5000 == 0:
            print('  {}/{}'.format(i, len(members)), flush=True)
print('  extraction complete', flush=True)
PYEOF

# The archive's top-level folder name is not guaranteed, so locate the directory
# that actually holds the per-domain image folders instead of assuming a name.
echo "=== locating image root ==="
IMG_SRC=""
for cand in $(find "$DATA_DIR" -maxdepth 3 -type d -name FGADR 2>/dev/null); do
    IMG_SRC=$(dirname "$cand")
    break
done
if [ -z "$IMG_SRC" ]; then
    echo "FATAL: could not find a FGADR/ directory under $DATA_DIR"
    find "$DATA_DIR" -maxdepth 2 -type d | head -20
    exit 1
fi
echo "image root: $IMG_SRC"

mkdir -p "$ROOT"
if [ "$IMG_SRC" != "$ROOT/images" ]; then
    rm -rf "$ROOT/images"
    ln -sfn "$IMG_SRC" "$ROOT/images"
fi
# prefer the splits shipped inside the archive (they match these image files);
# fall back to the repo copy if the archive has none
rm -rf "$ROOT/splits"
if [ -d "$IMG_SRC/splits" ]; then
    cp -r "$IMG_SRC/splits" "$ROOT/splits"
    echo "splits: from archive"
else
    cp -r "$PROJ_ROOT/DGDR/GDRBench/splits" "$ROOT/splits"
    echo "splits: from repo"
fi

echo "=== sanity check ==="
for d in APTOS DEEPDR FGADR IDRID MESSIDOR RLDR; do
    n=$(find -L "$ROOT/images/$d" -type f 2>/dev/null | wc -l)
    echo "  $d: $n images"
done

echo "=== building FOV masks $(date) ==="
python "$PROJ_ROOT/common/prep_fov_masks.py" --root "$ROOT" --workers 16 \
    || { echo "FATAL: mask generation failed"; exit 1; }

echo "=== data ready $(date) ==="
