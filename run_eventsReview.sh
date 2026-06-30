#!/usr/bin/env bash
# Launcher for eventsReview.py — keeps the terminal open after exit so any
# startup error/traceback stays visible. Invoked by the desktop shortcut.
cd /home/pp/PycharmProjects/ET || exit 1
/home/pp/PycharmProjects/ET/venv/bin/python /home/pp/PycharmProjects/ET/eventsReview.py
code=$?
echo
echo "[eventsReview.py exited with code $code] — press Enter to close"
read -r
