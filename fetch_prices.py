"""Save a copy of the BLS Consumer Price Index series used on AgricPredict's Live prices page.

Run weekly by GitHub Actions (.github/workflows/update-prices.yml). Writes prices.json, which the
website uses only when the live BLS request is refused (for example, when a shared network has used
up BLS's daily request allowance).
"""
import json, os, sys, time, urllib.request
from datetime import datetime, timezone

SERIES = ["CUUR0000SAF11", "CUUR0000SEFV", "CUUR0000SA0"]  # food at home, food away from home, all items
out = {"updated": datetime.now(timezone.utc).strftime("%B %d, %Y"), "source": "U.S. Bureau of Labor Statistics, CPI-U", "series": {}}
def keep(series):
    return [{k: x[k] for k in ("year", "period", "periodName", "value")} for x in series["data"]]

key = os.environ.get("BLS_KEY", "").strip()  # optional free BLS registration key, stored as a GitHub secret
if key:
    yr = datetime.now(timezone.utc).year
    body = json.dumps({"seriesid": SERIES, "startyear": str(yr - 2), "endyear": str(yr), "registrationkey": key}).encode()
    req = urllib.request.Request("https://api.bls.gov/publicAPI/v2/timeseries/data/", data=body,
                                 headers={"Content-Type": "application/json", "User-Agent": "AgricPredict price updater"})
    with urllib.request.urlopen(req, timeout=60) as r:
        j = json.load(r)
    if j.get("status") != "REQUEST_SUCCEEDED":
        sys.exit("BLS refused the request: " + str(j.get("message")))
    for s in j["Results"]["series"]:
        out["series"][s["seriesID"]] = keep(s)
else:
    for sid in SERIES:
        req = urllib.request.Request("https://api.bls.gov/publicAPI/v1/timeseries/data/" + sid, headers={"User-Agent": "AgricPredict price updater"})
        with urllib.request.urlopen(req, timeout=60) as r:
            j = json.load(r)
        if j.get("status") != "REQUEST_SUCCEEDED":
            sys.exit("BLS refused " + sid + ": " + str(j.get("message")))
        out["series"][sid] = keep(j["Results"]["series"][0])
        time.sleep(2)
missing = [s for s in SERIES if not out["series"].get(s)]
if missing:
    sys.exit("BLS returned no data for " + ", ".join(missing))
with open("prices.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))
print("saved", {k: len(v) for k, v in out["series"].items()}, out["updated"])
