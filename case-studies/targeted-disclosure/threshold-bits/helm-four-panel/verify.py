"""Offline receiver acceptance test; reference values are not fed to the receiver."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

from receiver import intervals
from selector import signs

HERE = Path(__file__).resolve().parent

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()

def invoke(frame):
    return subprocess.run([sys.executable, "-B", str(HERE / "receiver.py")],
                          input=json.dumps(frame), capture_output=True, text=True, timeout=10)

def pack(bits):
    return bytes(int(bits[i:i+8].ljust(8, "0"), 2)
                 for i in range(0, len(bits), 8)).hex()

def verify_chemistry_turn(frame, bits, received):
    """Check the final answer's effect from the public transcript, not the oracle."""
    lo, hi, cuts = intervals(frame["item_count"], frame["ordered_totals"])
    addresses = received["addresses"]
    for (pair, cutoff), answer in zip(addresses[:-1], bits[:-1]):
        if answer == "1":
            hi[pair] = cutoff
        else:
            lo[pair] = cutoff + 1
    certain = signs(hi)
    opened = signs(lo) - certain
    pair, cutoff = addresses[-1]
    require((len(certain), len(opened), cutoff, bits[-1]) == (4, 20, 5, "0"),
            "chemistry final-turn state differs")
    contenders = {j for j in opened if lo[j] <= cutoff}
    require(contenders == {pair}, "chemistry final question was not unique at its cutoff")
    pairs = list(combinations(range(len(frame["ordered_totals"])), 2))
    a, b = [frame["ordered_totals"][j] for j in pairs[pair]]
    require(sorted((a, b)) == [42, 56], "chemistry final pair differs")
    lo[pair] = cutoff + 1
    require(signs(lo) == certain == set(received["rejected_pairs"]), "chemistry decision was not settled")
    print(f"Chemistry final answer: p <= {cuts[cutoff-1]}? No ({min(a, b)}/{frame['item_count']} vs "
          f"{max(a, b)}/{frame['item_count']}); unresolved comparisons: {len(opened)} -> 0.")


def main():
    ref = json.loads((HERE / "reference.json").read_text())
    frames = json.loads((HERE / "frames.json").read_text())
    require(set(frames) == set(ref) and len(ref) == 4, "panel roster mismatch")
    totals = [0] * 4
    for name, frame in frames.items():
        result = invoke(frame)
        require(result.returncode == 0, result.stderr)
        out = json.loads(result.stdout)
        gold = ref[name]
        require(out["rejected_pairs"] == gold["rejected_pairs"], name + ": decision mismatch")
        require(digest(out["addresses"]) == gold["address_digest"], name + ": address mismatch")
        require(out["answers"] == gold["adaptive"], name + ": stop mismatch")
        m = len(frame["ordered_totals"])
        for i, value in enumerate([m*(m-1)//2, out["answers"], gold["wider_upper"], gold["fixed"]]):
            totals[i] += value
        bits = "".join(f"{x:08b}" for x in bytes.fromhex(frame["packed_hex"]))[:frame["bit_count"]]
        if name == "college_chemistry":
            verify_chemistry_turn(frame, bits, out)
        for seq, message in ((bits[:-1], "truncated"), (bits + "0", "trailing")):
            bad = invoke(dict(frame, packed_hex=pack(seq), bit_count=len(seq)))
            require(bad.returncode != 0 and message in bad.stderr, name + ": negative control " + message)
        print(f"{name}: {out['answers']} answers; decision mask and address digest match")
    require(totals == [264, 124, 160, 698], "reference totals mismatch")
    print("264 decisions; 124 answer bits; 8 malformed streams rejected.")
    print("Comparator counts in this offline check are saved results. archive.py recomputes them.")

if __name__ == "__main__":
    main()
