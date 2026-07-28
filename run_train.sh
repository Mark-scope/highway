#!/bin/bash
# Run YOLOv8 training in the background
# Usage: bash run_train.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="$SCRIPT_DIR/train.log"
PID_FILE="$SCRIPT_DIR/train.pid"

if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "Training already running with PID $(cat "$PID_FILE")"
    echo "Monitor: tail -f $LOG_FILE"
    exit 1
fi

cd /workspace

echo "Starting YOLOv8 training in background..."
nohup python3 "$SCRIPT_DIR/train_yolov8.py" > "$LOG_FILE" 2>&1 &
PID=$!
echo $PID > "$PID_FILE"

echo "Training started. PID: $PID"
echo "Log file: $LOG_FILE"
echo ""
echo "Commands:"
echo "  tail -f $LOG_FILE      # Monitor progress"
echo "  grep 'Epoch' $LOG_FILE  # Show epoch progress only"
echo "  kill $PID               # Stop training"
