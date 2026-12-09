#!/usr/bin/env bash
# Build the slide decks: each docs/slides/NAME.md (pandoc markdown, a
# level-2 heading a slide) into pages/slides/NAME/index.html, reveal.js
# from its CDN, with the demo screenshots it names copied beside it;
# just pages builds them too, so they go live with the site. With
# --files, also work/slides/NAME.pptx, NAME.odp and NAME.pdf (pandoc
# makes the .pptx, LibreOffice's soffice the other two); those are
# for handing out and never committed.
#   scripts/build-slides.sh [--files]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
files=0; [ "${1:-}" = "--files" ] && files=1
command -v pandoc >/dev/null || { echo "build-slides: pandoc is needed (brew install pandoc)" >&2; exit 1; }
reveal="https://unpkg.com/reveal.js@5.1.0"
for md in "$root"/docs/slides/*.md; do
  [ "$(basename "$md")" = README.md ] && continue
  name="$(basename "$md" .md)"
  out="$root/pages/slides/$name"
  mkdir -p "$out"
  # The screenshots a deck names, screenshot-SLUG.png, from demos/SLUG/.
  for img in $(grep -o 'screenshot-[a-z0-9-]*\.png' "$md" | sort -u); do
    slug="${img#screenshot-}"; slug="${slug%.png}"
    cp "$root/demos/$slug/screenshot.png" "$out/$img"
  done
  cp "$root/docs/slides/slides.css" "$out/"
  pandoc "$md" -s -t revealjs --slide-level=2 -V revealjs-url="$reveal" --css slides.css \
    -V theme=white -V transition=fade -V slideNumber=true -V hash=true -V width=1280 -V height=800 \
    -o "$out/index.html"
  echo "slides: pages/slides/$name/"
  if [ $files -eq 1 ]; then
    w="$root/work/slides"; mkdir -p "$w"
    (cd "$out" && pandoc "$md" --slide-level=2 --resource-path="$out" -o "$w/$name.pptx")
    for fmt in odp pdf; do soffice --headless --convert-to $fmt --outdir "$w" "$w/$name.pptx" >/dev/null 2>&1; done
    echo "slides: work/slides/$name.pptx .odp .pdf"
  fi
done
