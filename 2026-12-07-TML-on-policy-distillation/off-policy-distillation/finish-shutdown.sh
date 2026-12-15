#!/usr/bin/env bash

# Usage: sudo ./monitor_shutdown.sh <PID> [检查间隔秒数]
# nohup用法如下
# nohup bash finish-shutdown.sh PID &

PID="${1:?请指定目标进程 PID}"
INTERVAL="${2:-10}"

if ! [[ "$PID" =~ ^[0-9]+$ ]]; then
    echo "Invalid PID"
    exit 1
fi

if ! ps -p "$PID" > /dev/null 2>&1; then
    echo "Process $PID does not exist!"
    exit 1
fi

echo "Monitoring PID: $PID"
echo "Check interval: ${INTERVAL}s"

while true; do
    STATE=$(ps -o stat= -p "$PID" 2>/dev/null | xargs)

    # 进程不存在，或者已经成为僵尸进程
    if [[ -z "$STATE" || "$STATE" == Z* ]]; then
        break
    fi

    sleep "$INTERVAL"
done

echo "Process $PID has exited!"
echo "Shutdown scheduled in 1 minute..."

shutdown -h +1
