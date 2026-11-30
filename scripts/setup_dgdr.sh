#!/usr/bin/env bash
# Fetch the GDRNet authors' code (github.com/chehx/DGDR) at the commit the paper used and apply the local changes.
# DGDR is not distributed with this repository; every script expects it at ./DGDR.
#
#   bash scripts/setup_dgdr.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
COMMIT=10f3397
if [ -e DGDR ]; then echo "DGDR/ already exists; remove it to set it up again"; exit 1; fi
git clone https://github.com/chehx/DGDR.git DGDR
git -C DGDR checkout -q "$COMMIT"
git -C DGDR apply "$PWD/docs/DGDR_local_changes.patch"
echo "DGDR/ ready (upstream $COMMIT + docs/DGDR_local_changes.patch)"
