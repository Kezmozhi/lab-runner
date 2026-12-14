"""Agreement per tag between two independent Claude label passes of the 200 new bake-off items (audit 14 Dec, item 7).
usage: python3 bakeoff/label_agreement.py bakeoff/new200_labels.json bakeoff/new200_labels_pass2.json
Pass 1 (new200_labels.json, SHA-256 58844794...) is the frozen reference the bake-off scores against. Pass 2 must be written in a fresh
session that has not seen pass 1 (the session that wrote pass 1 cannot give an independent second pass). If the two passes agree under
about 90% on catalyst_type, 85% model agreement is near the ceiling of the label definitions: tighten the definitions, do not blame model size.
Pass-1 items the labeller marked as borderline on catalyst_type (written with pass 1, 14 Dec): 10a4a699 (raise, no security named),
bd3e9178 (private seed round), 5c8a631e (water board approval of a project), 823cb8ab (EU strategic project designation), d8255ac5
(spin-off as merger), a3d8b1fa (law-firm "fair deals" alert as merger), d84d0b2b (diagnosis research as clinical), 276b523e and 7b84556
(product tie-ups left as none), 2d48a370 (multi-company deals roundup left as none), 1fc93fa8/a9efc8c6 (debt tender left as none),
6abe6f70 (credit facility left as none). Research only, not trading advice."""
import sys, json
a, b = (json.load(open(p)) for p in sys.argv[1:3])
ids = sorted(set(a) & set(b))
for k in ("catalyst_type", "dilution_words", "going_concern_words", "reverse_split_words"):
    agree = sum(a[i][k]["value"] == b[i][k]["value"] for i in ids)
    print(f"{k}: {agree}/{len(ids)} = {agree / max(1, len(ids)):.1%}")
    if k == "catalyst_type":
        print("  disagreements:", [(i[:8], a[i][k]["value"], b[i][k]["value"]) for i in ids if a[i][k]["value"] != b[i][k]["value"]])
