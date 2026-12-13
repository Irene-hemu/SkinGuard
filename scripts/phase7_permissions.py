"""Second independent check on raw generated queries before any replay."""
import re
from phase7_agent import validate


def check_receipt(obj, spec):
    row = validate(obj, spec)
    for query in row.get("queries", []):
        pattern = spec["properties"]["queries"]["items"]["pattern"]
        if not re.fullmatch(pattern, query) or re.search(
                r"(?:^|\s)/|[/]{2}|\.\./|[/](home|mnt|root|data)/|fitzpatrick|skin tone|patient id|identifier|diagnosis code",
                query, re.I):
            raise ValueError("forbidden query field")
    return row
