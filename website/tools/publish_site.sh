#!/bin/sh
# publish_site.sh: makes the branch gh-pages from website/, so that the published site and website/ cannot drift apart.
#
#     sh website/tools/publish_site.sh "<what changed>"          shows what would change on gh-pages; changes nothing
#     sh website/tools/publish_site.sh "<what changed>" --push   commits that on gh-pages and pushes it
#
# Run it from any folder of a clone of the repository, on the commit whose website/ is to be published. It copies website/ into a
# temporary worktree of gh-pages and leaves out the site's own tools (tools/, the generators generate_*.jl and link_tutorials.jl),
# which stay in the package; it adds .nojekyll, so that GitHub Pages serves the files as they are. A file that left website/ leaves
# the site too. GitHub Pages serves the branch gh-pages; it takes a minute or two after a push.
set -eu
[ $# -ge 1 ] || { echo "usage: sh website/tools/publish_site.sh \"<what changed>\" [--push]" >&2; exit 1; }
message=$1
push=${2:-}
top=$(git rev-parse --show-toplevel)
[ -f "$top/website/index.html" ] || { echo "no website/index.html under $top" >&2; exit 1; }
source_commit=$(git -C "$top" rev-parse --short HEAD)
[ -z "$(git -C "$top" status --porcelain -- website)" ] || { echo "website/ has changes that are not committed: commit them first" >&2; exit 1; }

git -C "$top" fetch -q origin gh-pages
work=$(mktemp -d)
trap 'git -C "$top" worktree remove --force "$work" 2>/dev/null || true' EXIT
git -C "$top" worktree add -q --detach "$work" origin/gh-pages

rsync -a --delete --delete-excluded --filter='P /.git' \
    --exclude=/.git --exclude=/tools/ --exclude='/generate_*.jl' --exclude=/link_tutorials.jl --exclude=.DS_Store \
    "$top/website/" "$work/"
touch "$work/.nojekyll"

cd "$work"
git add -A
if git diff --cached --quiet; then
    echo "gh-pages already equals website/ of $source_commit: nothing to publish"
    exit 0
fi
git diff --cached --stat | tail -3
if [ "$push" != "--push" ]; then
    echo "a trial: nothing committed; to publish: sh website/tools/publish_site.sh \"$message\" --push"
    exit 0
fi
git commit -q -m "$message"
git push -q origin HEAD:gh-pages
echo "published on gh-pages: $(git log --oneline -1) (website/ of $source_commit)"
