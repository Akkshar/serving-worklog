#!/usr/bin/env bash
# Commit the write-up to the LOCAL ~/serving-worklog repo, after the commit e-mail rewrite (writeup/rewrite-email.sh)
# and before the first push: local commits only, no push, no tag, no attribution lines. Drafted 2026-12-12; the user
# OKd it ("Yes go ahead with all three"). Stops at the first surprise. Commits:
#   1. docs/commit-ids.md, which rewrite-email.sh wrote (old ID, new ID, tree for each rewritten commit);
#   2. README.md from writeup/README-draft.md and docs/index.md from writeup/post-draft.md, each without its internal
#      HTML comments (draft notes, not for readers); docs/_config.yml (GitHub Pages) from writeup/site/_config.yml;
#      docs/step0-log.md brought up to date; and this script.
# The commits use the repo's own user.name / user.email, which rewrite-email.sh set to the GitHub no-reply address.
# Usage (WSL): bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-writeup.sh
#   DRY_CLONE=1: a dry run on a clone under another HOME (any identity, given by the clone's own config).
set -euo pipefail
export LC_COLLATE=C
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
HEAD0=96ba23a    # HEAD after the rewrite (was 40d9a17)
cd "$R"
case "$(git rev-parse HEAD)" in $HEAD0*) ;; *) echo "HEAD is not $HEAD0; stopping"; exit 4;; esac
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
email=$(git config --local user.email || true)
if [ -z "${DRY_CLONE:-}" ]; then
  [[ $email =~ ^[0-9]+\+Akkshar@users\.noreply\.github\.com$ ]] || { echo "the repo's own user.email isn't the no-reply address; stopping"; exit 2; }
else
  [ -n "$email" ] || { echo "dry run: set the clone's own user.email first"; exit 2; }
fi
[ "$(git log --format=%ae | sort -u)" = "$email" ] || { echo "a commit carries another e-mail; stopping"; exit 2; }
! pgrep -f 'vllm serve|sglang.launch_server|nsys profile' >/dev/null || { echo "a server or nsys is running in WSL; stopping"; exit 5; }
[ "$(git status --porcelain --untracked-files=all)" = "?? docs/commit-ids.md" ] || { echo "expected only docs/commit-ids.md untracked; stopping"; exit 6; }
[ "$(grep -c '^| `' docs/commit-ids.md)" = "$(git rev-list --count HEAD)" ] || { echo "commit-ids.md doesn't list every commit; stopping"; exit 6; }
for f in README.md docs/index.md docs/_config.yml diag/commit-writeup.sh; do
  case "$f" in README.md) git ls-files --error-unmatch "$f" >/dev/null ;; *) [ ! -e "$f" ] || { echo "$f already exists; stopping"; exit 6; } ;; esac
done

# --- 1. the ID table
git add -- docs/commit-ids.md
git commit -q -F - <<'EOF'
Map the commit IDs from before the e-mail rewrite

Before this repo was first published, the e-mail on its first 31 commits was changed to a GitHub no-reply address
(git filter-branch --env-filter, author and committer e-mail only). Every commit kept its tree, dates and message,
and each protocol-v* tag moved to the rewritten commit, but every commit ID changed. docs/commit-ids.md maps the
old IDs, which docs/step0-log.md, PROTOCOL.md, diag/commit-*.sh and data/derived/MANIFEST.json cite, to the new
ones, with each commit's tree.
EOF
echo "== committed $(git rev-parse --short HEAD) (commit-ids.md)"

# --- 2. the write-up
TMP=$(mktemp -d)
python3 - "$W/writeup/README-draft.md" "$TMP/README.md" "$W/writeup/post-draft.md" "$TMP/index.md" <<'PY'
import re, sys
for src, dst in zip(sys.argv[1::2], sys.argv[2::2]):
    t = open(src, encoding="utf-8").read()
    assert "\r" not in t, src
    n = len(re.findall(r"<!--.*?-->", t, flags=re.S))
    t = re.sub(r"\n?<!--.*?-->[ \t]*\n", "\n", t, flags=re.S)   # a comment on its own lines goes with its newline
    t = re.sub(r"\n{3,}", "\n\n", t).lstrip("\n")
    assert "<!--" not in t and "-->" not in t, src
    assert t.startswith("# "), src
    for bad in ("FILL", "TODO", "RERUN", "DRAFT", "/mnt/c/", "OneDrive"):
        assert bad not in t, (src, bad)
    open(dst, "w", encoding="utf-8").write(t)
    print(f"{dst.rsplit('/', 1)[1]}: {n} comment(s) removed, {t.count(chr(10))} lines, title: {t.splitlines()[0]}")
PY
grep -n '{{\|{%' "$TMP/index.md" docs/commit-ids.md && { echo "Liquid markers in a page Jekyll reads; stopping"; exit 7; }
! grep -qiE 'akksharranjan|7619314448|[A-Za-z0-9._%+-]+@gmail\.com' "$TMP/README.md" "$TMP/index.md" \
    "$W/writeup/site/_config.yml" "$W/step0-log.md" docs/commit-ids.md \
  || { echo "a private contact detail or Gmail address is in a file to commit; stopping"; exit 7; }
# every repo-relative link in README.md and every img/ path in index.md exists in the tree
python3 - "$TMP/README.md" "$TMP/index.md" <<'PY'
import os, re, sys
bad = []
for path, base in ((sys.argv[1], "."), (sys.argv[2], "docs")):
    for m in re.finditer(r"\]\(([^)\s]+)\)", open(path, encoding="utf-8").read()):
        u = m.group(1).split("#")[0]
        if not u or re.match(r"[a-z]+:", u):
            continue
        if not os.path.exists(os.path.join(base, u)):
            bad.append(f"{os.path.basename(path)}: {u}")
if bad:
    sys.exit("missing link targets: " + ", ".join(bad))
print("== every relative link resolves in the tree")
PY
cp "$TMP/README.md" README.md
cp "$TMP/index.md" docs/index.md
# the draft's two header comment lines name the workspace; the settings below them are copied as they are
[ "$(head -2 "$W/writeup/site/_config.yml" | cut -c1-14 | tr '\n' '|')" = "# GitHub Pages|# The site is |" ] \
  || { echo "writeup/site/_config.yml's header changed; stopping"; exit 7; }
{ echo "# GitHub Pages, served from this docs/ folder: the blog post (index.md) and its charts (img/)."
  tail -n +3 "$W/writeup/site/_config.yml"; } > docs/_config.yml
! grep -q 'writeup\|decided' docs/_config.yml || { echo "_config.yml header not cleaned; stopping"; exit 7; }
cp -p "$W/step0-log.md" docs/step0-log.md
cp -p "$W/diag/commit-writeup.sh" diag/commit-writeup.sh
git add -- README.md docs/index.md docs/_config.yml docs/step0-log.md diag/commit-writeup.sh
[ "$(git diff --cached --name-only | sort | tr '\n' ' ')" = "README.md diag/commit-writeup.sh docs/_config.yml docs/index.md docs/step0-log.md " ] \
  || { echo "staged files aren't the expected five; stopping"; exit 9; }
git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ] || { echo "unstaged or untracked files; stopping"; exit 9; }
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Write-up for E0 to E7: the README and the blog post

README.md replaces the repo overview with the full write-up: the headline in four numbers, setup, method, one
section per experiment (E1 to E7), INVALID runs and limitations, how to reproduce it, and the repo layout.
docs/index.md is the same study as a blog post, served by GitHub Pages from docs/ (docs/_config.yml; the run log
docs/step0-log.md is kept out of the site). Every number in both comes from data/derived or PROTOCOL.md; nothing
is measured or rebuilt here. docs/step0-log.md is brought up to date, including the e-mail rewrite.
diag/commit-writeup.sh makes this commit and the previous one.
EOF
echo "== committed $(git rev-parse --short HEAD) (write-up)"
echo "== log"; git log --oneline -n 4
echo "== identities"; git log --format='%an <%ae> | %cn <%ce>' | sort | uniq -c | sed -E 's/[^ <]*@gmail\.com/<gmail>/g'
echo "== left"; git status --short || true
