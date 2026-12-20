import hashlib, json, sys, urllib.request
from datetime import datetime, timezone
from opentimestamps.core.serialize import StreamDeserializationContext
from opentimestamps.core.timestamp import DetachedTimestampFile
from opentimestamps.core.notary import BitcoinBlockHeaderAttestation

SOURCES = ("https://mempool.space/api", "https://blockstream.info/api")
LOCKS = ("experiments/v5/superseded_lock/LOCK2.json", "experiments/v5/superseded_lock/LOCK2_b.json", "experiments/v5/LOCK2.json")


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ots-check"}), timeout=30) as r:
        return r.read().decode().strip()


def header(height):
    seen = set()
    for base in SOURCES:
        block_hash = fetch(f"{base}/block-height/{height}")
        seen.add((block_hash, fetch(f"{base}/block/{block_hash}/header")))
    assert len(seen) == 1, f"explorers disagree at height {height}"
    block_hash, raw_hex = seen.pop()
    raw = bytes.fromhex(raw_hex)
    assert len(raw) == 80
    assert hashlib.sha256(hashlib.sha256(raw).digest()).digest()[::-1].hex() == block_hash
    bits = int.from_bytes(raw[72:76], "little")
    assert int(block_hash, 16) <= (bits & 0xFFFFFF) << (8 * ((bits >> 24) - 3))
    return block_hash, raw[36:68], int.from_bytes(raw[68:72], "little")


def check(lock):
    with open(lock + ".ots", "rb") as f:
        proof = DetachedTimestampFile.deserialize(StreamDeserializationContext(f))
    digest = hashlib.sha256(open(lock, "rb").read()).digest()
    out = {"lock": lock, "locked_at_utc": json.load(open(lock))["locked_at_utc"], "sha256": digest.hex(),
           "digest_matches_proof": proof.file_digest == digest, "blocks": []}
    for msg, att in sorted(proof.timestamp.all_attestations(), key=lambda x: getattr(x[1], "height", 0)):
        if isinstance(att, BitcoinBlockHeaderAttestation):
            block_hash, merkle_root, stamp = header(att.height)
            out["blocks"].append({"height": att.height, "block_hash": block_hash, "merkle_root_matches": msg == merkle_root,
                                  "block_time_utc": datetime.fromtimestamp(stamp, timezone.utc).isoformat()})
    out["verified"] = out["digest_matches_proof"] and bool(out["blocks"]) and all(b["merkle_root_matches"] for b in out["blocks"])
    return out


if __name__ == "__main__":
    results = [check(lock) for lock in (sys.argv[1:] or LOCKS)]
    print(json.dumps(results, indent=1))
    assert all(r["verified"] for r in results)
    if not sys.argv[1:]:
        json.dump(results, open("experiments/v5/ots_verification.json", "w"), indent=1)
