"""Extract ple-bench.com leaderboard grids (dev/test/all x overall/domain) from saved HTML into CSV."""

import csv
import hashlib
import re

from bs4 import BeautifulSoup

files = [
    ("ple-bench_dev_raw.html", "https://ple-bench.com/leaderboard?set=dev"),
    ("ple-bench_test_raw.html", "https://ple-bench.com/leaderboard"),
    ("ple-bench_all_raw.html", "https://ple-bench.com/leaderboard?set=all"),
]
rows = []
for f, url in files:
    s = BeautifulSoup(open(f, errors="ignore").read(), "html.parser")
    sha = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
    for tb in s.find("table").find_all("tbody"):
        for tr in tb.find_all("tr"):
            if not tr.get("data-model"):
                continue
            for td in tr.find_all("td", class_="num"):
                if not td.get("data-harness"):
                    continue
                sc = td.find("span", class_="v-score")
                pm = re.search(r"± ([\d.]+)", sc.get("title", ""))
                rows.append(
                    dict(
                        set=tb["data-set"],
                        domain=tb["data-domain"] or "overall",
                        n_tasks=tb["data-tasks"],
                        model=tr["data-model"],
                        harness=td["data-harness"],
                        score=float(td["data-score"]),
                        pm_across_runs=float(pm.group(1)) if pm else "",
                        native=int(td.find("i", class_="native") is not None),
                        additional_col=int(
                            "own" in (td.parent.find_all("td")[-1].get("class") or []) and td is tr.find_all("td")[-1]
                        ),
                        source_url=url,
                        html_sha256_16=sha,
                    )
                )
cols = list(rows[0])
w = csv.DictWriter(open("extracted/ple_bench_grids.csv", "w", newline=""), cols)
w.writeheader()
w.writerows(rows)
print(len(rows))
import collections

print(collections.Counter((r["set"], r["domain"]) for r in rows))
