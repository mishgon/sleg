"""Show the remaining experiment budget, including shared subscription limits."""

import json

from _local import request

if __name__ == "__main__":
    print(json.dumps(request("budget"), indent=2))
