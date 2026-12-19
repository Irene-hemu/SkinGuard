"""Separate immutable reference, 9B replication and optional 4B supplement."""
import os

TRACK = {"reference": "v6_p0", "9b": "v6_p0_9b", "4b": "v6_p0_4b"}[
    os.getenv("P0_MODEL", "reference")
]
if __name__ == "__main__":
    print(TRACK)
