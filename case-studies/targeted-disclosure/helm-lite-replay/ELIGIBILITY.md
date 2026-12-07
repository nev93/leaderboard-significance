# Re-run the check that stopped the first HELM comparison

The first roster was frozen from the public release index. The matching gate rejected it before the paired analysis: **one advertised run used different instructions and a different scoring implementation**. Downloading rows, aligning item IDs and recomputing the statistics would not repair that difference. A separate, metadata-matched roster passed the gate and was used for the published replay. This is a statement about this audit's inclusion rule, not an accusation of an error by HELM.

```sh
python eligibility_audit.py
```

No packages or credentials required. The script reads only nine small run specifications from [Stanford CRFM's public storage](https://crfm-helm.readthedocs.io/en/latest/downloading_raw_results/), pinning the exact object versions and checking content hashes. It should name the excluded run and the three fields that differed, then report a pass for the second roster. It cannot certify prompt/answer consistency by itself: that is checked separately before scoring in the [full replay](README.md).

A methodological influence is Luo, Kasirzadeh & Shah's work on [auditing the scientific workflow rather than only the final paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13663820/). This is an independent portfolio example, not a replication of their study or an affiliated project.

For a separate observed example of why configuration matters, see the [PLE harness-mix audit](../../ple/HARNESS-MIX.md). It does not estimate an effect of the excluded HELM run.
