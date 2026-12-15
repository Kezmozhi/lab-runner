# Reddit reading bake-off, 15 Dec 2026: lock (research only, not trading advice)

Fixed BEFORE any model run. Item text, labels and model output stay in the private archive (studies/reddit_bakeoff_2026-12-15/);
only SHA-256 values are here. Inference only: no model is trained on Reddit text.

| file | SHA-256 |
|---|---|
| inputs/items_240.json (seed 20261215; 200 main + 40 ambiguous-ticker stratum) | 32c31cf6546d6f6dfe6949f94040be11cfbc6cce4ff18b7c9c0c00b93aacfa74 |
| inputs/labels_claude.json (Claude, labelled without any model output) | a8fbc55354147faa862438645eeee2458a071f096211995579995612d9f3ef6a |
| kaggle/model-reddit/instructions.md (the exact task text, 5 made-up worked examples) | 7292d2372cb1f35fee9af5fc4abf32555edc4ce98ff4f0493497fd2d0a5fed49 |
| inputs/labels_second.json (second, independent labeller; Claude did not read it) | 6bf99433b47ee7c235207e23e902cb9d4ab6da678322c32b8f57d97c96f39bc0 |

Pass bar (fixed now), read on the 200 main items' consensus items (both labellers agree on the field): about_company, hype and
coordination each at least 85%, stance at least 75%. A model inside the better model's 95% interval on the average of those four
ties; the tie goes to the faster. Claim type, sarcasm and rumor (85% reported) decide nothing this round. If the second labels are
absent, the bar is read against Claude's labels alone and the summary says so.
