#!/bin/bash
# (Re)start the glasses server in the background. Extra args go to server.py, e.g. --camera opencv
cd "$(dirname "$0")"
pkill -f "glance/bin/python server.py" && sleep 1
nohup ~/glance/bin/python server.py "$@" > server.out 2>&1 &
echo "started pid $!; log: ~/pi/server.out; stop: pkill -f 'glance/bin/python server.py'"
