#!/bin/sh
# The documentation site of this repository: every module but tests and
# examples (and what is checked out in _*, as the workflow does milang-bits),
# through milang doc --json, then milang-bits' docsite.
#   docsite/site.sh OUT [SOURCE]      (run from the repository's root)
# MILANG: the milang to run (default: milang on the PATH); MILANG_BITS: a
# checkout of milang-bits, whose docsite builds the site (default:
# ../milang-bits).
set -e
out=${1:-_site}
milang=${MILANG:-milang}
bits=${MILANG_BITS:-../milang-bits}
find . -name '*.mi' \
  -not -path '*/tests/*' -not -path '*/examples/*' -not -path './.git/*' -not -path './_*' \
  -not -name 'deps.mi' \
  | sort > "$out.files"
"$milang" doc --json $(cat "$out.files") -o "$out.json"
"$milang" run "$bits/docsite/build.mi" "$out.json" "$out" "milang-bits-web" "${2:-}"
rm -f "$out.files" "$out.json"
