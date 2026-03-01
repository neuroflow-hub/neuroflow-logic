#!/bin/bash
# cleanup_backend.sh
# Kills any process running on port 5000 (likely zombie python backend)

PORT=5000
PID=$(lsof -t -i:$PORT)

if [ -z "$PID" ]; then
  echo "No process running on port $PORT"
else
  echo "Killing process on port $PORT (PID: $PID)"
  kill -9 $PID
fi
