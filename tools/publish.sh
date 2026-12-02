#!/usr/bin/env bash
# Publish the data release and the ground-truth key (organizer, once per challenge).
# Requires the GitHub CLI (gh auth login) and must be run from the repository root.
set -euo pipefail
TAG=$(python -c "import json; print(json.load(open('challenge.json'))['data_release_tag'])")
REPO=$(python -c "import json; print(json.load(open('challenge.json'))['repo'])")

gh secret set GT_KEY --repo "$REPO" < private/GT_KEY.txt
gh label create submission --repo "$REPO" --color 5b3df5 --description "Challenge submission" 2>/dev/null || true
gh release create "$TAG" --repo "$REPO" --title "Challenge data" --notes "Data of the challenge." \
  release/train.npz release/test.npz release/SHA256SUMS.txt
gh api -X POST "repos/$REPO/pages" -f "source[branch]=main" -f "source[path]=/docs" 2>/dev/null \
  || echo "GitHub Pages: already enabled (or enable it by hand: Settings > Pages > main /docs)"
echo "Done. Page: https://${REPO%%/*}.github.io/${REPO##*/}/"
