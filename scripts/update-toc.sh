#!/usr/bin/env bash
set -euo pipefail

FILE="${1:-BENCHMARKS.md}"

if [[ ! -f "$FILE" ]]; then
  echo "Error: File '$FILE' not found." >&2
  exit 1
fi

TMP_FILE="${FILE}.tmp"

awk '
NR==FNR {
  if (/^## Table of Contents$/) { skip = 1; next }
  if (skip && /^---$/) { skip = 0; next }
  if (skip) next
  if (/^##+ /) {
    level = length($1) - 2
    title = substr($0, index($0, " ") + 1)
    anchor = tolower(title)
    gsub(/[^a-z0-9 -]/, "", anchor)
    gsub(/ /, "-", anchor)
    toc = toc sprintf("%*s- [%s](#%s)\n", level * 2, "", title, anchor)
  }
  next
}
/^## Table of Contents$/ { skip = 1; next }
skip && /^---$/ { skip = 0; next }
skip { next }
{ print }
!inserted && /^# / {
  printf "\n## Table of Contents\n\n%s\n---\n", toc
  inserted = 1
}
' "$FILE" "$FILE" > "$TMP_FILE" && mv "$TMP_FILE" "$FILE"
