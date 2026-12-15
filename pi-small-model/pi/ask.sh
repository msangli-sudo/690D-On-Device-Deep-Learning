#!/bin/bash
# Ask the glasses server a question (it takes a fresh webcam photo each time).
#   ./ask.sh what is this            one question (no quotes needed)
#   ./ask.sh                         keep asking: type questions, blank line quits
#   ./ask.sh --all                   run every question in questions.txt
#   PI=http://10.0.0.95:8000 ./ask.sh ...   to use it from another computer
PI=${PI:-http://localhost:8000}
DIR="$(cd "$(dirname "$0")" && pwd)"

ask() {
  curl -s -m 20 -X POST "$PI/small_model" -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"text": sys.argv[1]}))' "$1")" |
  python3 "$DIR/show_reply.py"
}

if [ "$1" = "--all" ]; then
  grep -v '^\s*\(#\|$\)' "$DIR/questions.txt" | while IFS= read -r q; do echo "Q: $q"; ask "$q"; echo; done
elif [ $# -gt 0 ]; then
  ask "$*"
else
  echo "type a question (blank line quits)"
  while IFS= read -r -p "question> " q && [ -n "$q" ]; do ask "$q"; done
fi
