"""Addendum 5 selection rule: the 20 MGSM problems with the fewest correct cells over 3 Llama models x 11 languages
(ties: lower index in the public English file). Writes indices and counts only."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mgsm_real as mr  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "neon_pilot_problems.json"


def main():
    mats, langs, _ = mr.build_matrices(mr.read_frames())
    tot = sum(m.sum(1) for m in mats.values())          # (250,) correct cells out of 33
    order = sorted(range(len(tot)), key=lambda i: (tot[i], i))[:20]
    OUT.write_text(json.dumps({"rule": "addendum 5", "problem_index_in_public_english_file": order,
                               "llama_correct_of_33": [int(tot[i]) for i in order],
                               "matrix_note": "indices are 0-based rows of the public MGSM English TSV"}, indent=1))
    print(order, [int(tot[i]) for i in order])


if __name__ == "__main__":
    main()
