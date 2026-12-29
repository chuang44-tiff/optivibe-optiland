#!/bin/sh
# Run tests in Docker on a copy of the working tree; no window appears on the screen.
#
#   [SCALE=2] [BEFORE='shell command'] ci/docker/run.sh <pytest arguments>
#
# SCALE is the scale of the screen (2 is Retina). BEFORE runs first, in the
# container's copy only: a mutation there never touches the working tree.
# A deleted file has to be staged as deleted, or the copy stops at it.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
for name in pyproject.toml uv.lock README.md LICENSE; do cp "$root/$name" "$context/"; done
cp "$here/Dockerfile" "$context/"
docker build -q -t optivibe-ci "$context" >/dev/null
# listed here and not in the container: a linked worktree has its .git elsewhere
git -C "$root" ls-files -co --exclude-standard -z >"$context/files"
docker run --rm --init --shm-size=2g -v "$root:/src:ro" -v "$context:/context:ro" \
  -e QT_QPA_PLATFORM=offscreen -e MPLBACKEND=Agg -e QT_SCALE_FACTOR="${SCALE:-1}" \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e COLUMNS=500 -e BEFORE="${BEFORE:-true}" \
  optivibe-ci sh -c '
    set -eu
    tar -C /src --null -T /context/files -cf /tmp/tree.tar
    tar -C /work -xf /tmp/tree.tar
    cd /work
    git init -q
    git add -A
    uv sync -q --frozen --extra gui --group dev
    sh -euc "$BEFORE"
    exec uv run --no-sync python -m pytest -p no:cacheprovider "$@"' sh "$@"
