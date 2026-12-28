#!/usr/bin/env bash
# Re-render the PNG sizes. 48 px and up come from jarvis-mark.svg; 16, 24 and 32 px from jarvis-mark-small.svg
# (the same mark with a thicker ring, so it still reads at 16 px).
# Needs ONE of: rsvg-convert, inkscape, ImageMagick (magick/convert), python3 with cairosvg, or python3 with
# PyGObject + librsvg (GdkPixbuf; what a stock Ubuntu desktop has). Usage: render-icons.sh [SIZE ...] (run from anywhere)
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
[ "$#" -gt 0 ] || set -- 16 24 32 48 64 128 256 512
for s in "$@"; do
  if [ "$s" -le 32 ]; then svg="$here/jarvis-mark-small.svg"; else svg="$here/jarvis-mark.svg"; fi
  out="$here/jarvis-mark-$s.png"
  if command -v rsvg-convert >/dev/null; then rsvg-convert -w "$s" -h "$s" "$svg" -o "$out"
  elif command -v inkscape >/dev/null; then inkscape "$svg" -w "$s" -h "$s" -o "$out"
  elif command -v magick >/dev/null; then magick -background none -density 384 "$svg" -resize "${s}x${s}" "$out"
  elif command -v convert >/dev/null; then convert -background none -density 384 "$svg" -resize "${s}x${s}" "$out"
  elif python3 -c 'import cairosvg' 2>/dev/null; then
    python3 -c 'import sys,cairosvg; cairosvg.svg2png(url=sys.argv[1], write_to=sys.argv[2], output_width=int(sys.argv[3]), output_height=int(sys.argv[3]))' "$svg" "$out" "$s"
  elif python3 -c 'import gi; gi.require_version("GdkPixbuf", "2.0")' 2>/dev/null; then
    python3 -c 'import sys, gi
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf
n = int(sys.argv[3])
GdkPixbuf.Pixbuf.new_from_file_at_size(sys.argv[1], n, n).savev(sys.argv[2], "png", [], [])' "$svg" "$out" "$s"
  else echo "no SVG renderer found (rsvg-convert, inkscape, ImageMagick, python cairosvg or python gi)" >&2; exit 1; fi
  echo "wrote $out"
done
