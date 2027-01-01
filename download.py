"""Fetch the public Banking77 CSV files, normalizing newlines only."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

base = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
dest = Path(__file__).resolve().parent / "data"
dest.mkdir(exist_ok=True)
for filename, digest in {'test.csv': 'a4e1868445ccbf790c101158d84348f6729b2dd42110f900bc33034b2ec167fa', 'train.csv': '224b7e9fa514334fef7cce4d46cb766932484217a1635620f5fc0e8d146787cb'}.items():
    with urlopen(base + filename, timeout=30) as response:
        content = response.read().replace(b"\r", b"").rstrip()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("Upstream file changed: " + filename)
    (dest / filename).write_bytes(content + b"\n")
