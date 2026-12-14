#!/usr/bin/env bash
# Cut the slides' animations (animate package) from the game-renderer videos in docs/media: JPEG frames at 10 fps.
#   bash docs/slides/clips.sh   # then latexmk -pdf main.tex in docs/slides
set -euo pipefail
cd "$(dirname "$0")"
MEDIA=../media
clip() {  # name video start seconds width
  rm -rf "anim/$1" && mkdir -p "anim/$1"
  ffmpeg -v error -y -ss "$3" -t "$4" -i "$MEDIA/$2.mp4" -vf "fps=10,scale=$5:-2" -q:v 4 -start_number 0 "anim/$1/f-%d.jpg"
  echo "$1: $(ls "anim/$1" | wc -l) frames"
}
clip possession_vs_press scripted/possession_vs_press 20 10 560
clip saves game/saves 0 10 420
clip tackles game/tackles 0 10 420
clip set_pieces game/set_pieces 0 10 420
clip progression progression/motor_10m_250m_500m 0 12 300
clip motor_vs_macro league/motor_500m_vs_macro_500m_goals 0 9.5 520
clip motor_vs_possession league/motor_500m_vs_possession_goals 9.5 8.5 520
clip full_vs_no_mirror ablations/full_vs_no_mirror_goals 0 9.5 520
clip goals_only ablations/goals_only_vs_possession 30 10 520
