"""Print one persona's CV and its jobs (full ads) for a human or model judge: python eval/show_pool.py <key>"""

import json
import sys
from pathlib import Path

pool = json.loads((Path(__file__).parent / "data" / "pools" / f"{sys.argv[1]}.json").read_text())
print(f"CANDIDATE CV\n{pool['cv_text']}\n")
print(
    f"SEARCH: {', '.join(pool['terms'])} in {pool['where'][0]}{' (' + pool['where'][2] + ')' if pool['where'][2] else ''}\n"
)
for j in pool["jobs"]:
    print(f"=== JOB {j['id']} | {j['title']} | {j['company']} | {j['location']}\n{j['full_description'][:3500]}\n")
