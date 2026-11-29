"""JSON-lines policy bridge example. Zero controls are a plumbing baseline only.

Run this script in a separate Python environment through --policy-command.
A learned model can replace the action calculation while retaining the protocol.
Diagnostic logs belong on stderr; stdout contains only protocol responses.
"""

import json
import sys


def main():
    for line in sys.stdin:
        request = json.loads(line)
        if request["type"] == "reset":
            spec = request["environment"]
            action = [
                max(low, min(0.0, high))
                for low, high in zip(spec["action_low"], spec["action_high"])
            ]
            response = dict(id=request["id"], ready=True)
        elif request["type"] == "observation":
            response = dict(id=request["id"], action=action)
        else:
            response = dict(id=request["id"], error="Unknown request type")
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
