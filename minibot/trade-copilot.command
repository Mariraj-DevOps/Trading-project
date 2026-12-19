#!/bin/sh
# Mac/Linux: open the Trade Copilot in its own window.
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && . .venv/bin/activate
[ -f copilot.json ] || cp copilot.example.json copilot.json
exec python3 -m mini_bot.copilot_app --config copilot.json --app
