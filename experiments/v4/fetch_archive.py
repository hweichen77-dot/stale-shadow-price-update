import argparse
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKEN_URL = "https://ercotb2c.b2clogin.com/ercotb2c.onmicrosoft.com/B2C_1_PUBAPI-ROPC-FLOW/oauth2/v2.0/token"
CLIENT_ID = "fec253ea-0d06-4272-a5e6-b478baeecd70"
BASE = "https://api.ercot.com/api/public-reports/archive"
PRODUCTS = {"lmp": "np6-788-cd", "shadow": "np6-86-cd"}
MIN_GAP_SECONDS = 2.2


def credentials():
    values = dict(os.environ)
    path = Path.home() / ".ercot_env"
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                values[key.replace("export ", "").strip()] = value.strip().strip("'\"")
    names = ("ERCOT_API_USERNAME", "ERCOT_API_PASSWORD", "ERCOT_PUBLIC_API_SUBSCRIPTION_KEY")
    missing = [n for n in names if not values.get(n)]
    if missing:
        raise SystemExit(f"missing in ~/.ercot_env: {missing}")
    return [values[n] for n in names]


class Client:
    def __init__(self):
        self.username, self.password, self.key = credentials()
        self.token, self.token_time, self.last_call = None, 0.0, 0.0

    def refresh(self):
        form = {"grant_type": "password", "username": self.username, "password": self.password, "response_type": "id_token",
                "scope": f"openid {CLIENT_ID} offline_access", "client_id": CLIENT_ID}
        body = urllib.parse.urlencode(form).encode()
        payload = json.loads(urllib.request.urlopen(urllib.request.Request(TOKEN_URL, data=body), timeout=60).read())
        self.token, self.token_time = payload["id_token"], time.time()

    def call(self, url, payload=None):
        for attempt in range(8):
            if self.token is None or time.time() - self.token_time > 3000:
                self.refresh()
            wait = MIN_GAP_SECONDS - (time.time() - self.last_call)
            if wait > 0:
                time.sleep(wait)
            self.last_call = time.time()
            headers = {"Authorization": f"Bearer {self.token}", "Ocp-Apim-Subscription-Key": self.key}
            data = None
            if payload is not None:
                data = json.dumps(payload).encode()
                headers["Content-Type"] = "application/json"
            try:
                return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=600).read()
            except urllib.error.HTTPError as error:
                if error.code == 401:
                    self.token = None
                elif error.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(url)


def listing(client, product, start, end):
    docs, page = [], 1
    while True:
        query = urllib.parse.urlencode({"postDatetimeFrom": f"{start}T00:00:00", "postDatetimeTo": f"{end}T00:00:00", "size": 1000, "page": page})
        reply = json.loads(client.call(f"{BASE}/{product}?{query}"))
        docs += reply.get("archives", [])
        if page >= reply["_meta"]["totalPages"]:
            return docs
        page += 1


def unpack(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as outer:
        for name in outer.namelist():
            content = outer.read(name)
            if name.lower().endswith(".zip"):
                yield from unpack(content)
            elif name.lower().endswith(".csv"):
                yield name, content


def download(client, kind, ids, failed):
    try:
        blob = client.call(f"{BASE}/{PRODUCTS[kind]}/download", {"docIds": ids})
    except urllib.error.HTTPError as error:
        if error.code != 400:
            raise
        if len(ids) == 1:
            failed.append(ids[0])
            return
        half = len(ids) // 2
        yield from download(client, kind, ids[:half], failed)
        yield from download(client, kind, ids[half:], failed)
        return
    yield from unpack(blob)


def fetch_month(client, kind, start, end, out):
    target = out / f"{kind}_{start}_{end}.zip"
    manifest = out / f"{kind}_{start}_{end}.json"
    if target.exists() and manifest.exists():
        return
    docs = [d for d in listing(client, PRODUCTS[kind], start, end) if "csv" in d["friendlyName"].lower()]
    unique = {d["docId"]: d for d in docs}
    ids = sorted(unique)
    partial = target.with_suffix(".partial")
    count, failed = 0, []
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as bundle:
        for i in range(0, len(ids), 1000):
            chunk = ids[i:i + 1000]
            for name, content in download(client, kind, chunk, failed):
                bundle.writestr(name, content)
                count += 1
    if failed:
        (out / f"failed_{kind}_{start}_{end}.json").write_text(json.dumps([{k: unique[i][k] for k in ("docId", "friendlyName", "postDatetime")} for i in failed]))
    manifest.write_text(json.dumps([{k: unique[i][k] for k in ("docId", "friendlyName", "postDatetime")} for i in ids]))
    partial.rename(target)
    print(kind, start, "documents", len(ids), "files", count, flush=True)


def months(start, end):
    import datetime
    first, last = datetime.date.fromisoformat(start), datetime.date.fromisoformat(end)
    while first < last:
        following = min((first.replace(day=1) + datetime.timedelta(days=32)).replace(day=1), last)
        yield first.isoformat(), following.isoformat()
        first = following


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", type=Path, default=HERE / "archive_raw")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    client = Client()
    for start, end in months(args.start, args.end):
        for kind in PRODUCTS:
            fetch_month(client, kind, start, end, args.out)


if __name__ == "__main__":
    main()
