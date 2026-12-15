#!/bin/bash
# Stop the glasses server.
pkill -f "glance/bin/python server.py" && echo stopped || echo "not running"
