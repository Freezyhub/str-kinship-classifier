#!/usr/bin/env bash
# Publish this app to a Hugging Face Space. See deploy_space.ps1 for notes.
#   usage: scripts/deploy_space.sh <username>/<space-name>
set -euo pipefail

SPACE="${1:?usage: deploy_space.sh <username>/<space-name>}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKDIR="$(mktemp -d)"
ITEMS=(app.py requirements.txt pages kinship artifacts data .streamlit)

for item in "${ITEMS[@]}"; do
    [ -e "$REPO/$item" ] || { echo "Missing from the repository: $item" >&2; exit 1; }
done
[ -f "$REPO/huggingface/README.md" ] || { echo "Missing the Space card" >&2; exit 1; }

echo "Cloning https://huggingface.co/spaces/$SPACE"
git clone "https://huggingface.co/spaces/$SPACE" "$WORKDIR"

find "$WORKDIR" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
for item in "${ITEMS[@]}"; do
    cp -r "$REPO/$item" "$WORKDIR/"
    echo "  + $item"
done
cp "$REPO/huggingface/README.md" "$WORKDIR/README.md"
echo "  + README.md (Space card)"
find "$WORKDIR" -name __pycache__ -type d -prune -exec rm -rf {} +

cd "$WORKDIR"
git add -A
if git diff --cached --quiet; then
    echo "The Space already matches this repository. Nothing to push."
    exit 0
fi
git commit -m "Deploy from str-kinship-classifier ($(date '+%Y-%m-%d %H:%M'))"
git push

echo
echo "Deployed. The Space builds in a few minutes:"
echo "  https://huggingface.co/spaces/$SPACE"
