# Portable behavior development metric replay

Requires Python 3.11+ and its standard library only. From any working directory:

```text
python replay_behavior_qualification.py --bundle . --output ../new-replay-receipt.json
```

Saved-row/score metric replay using exact frozen policy and independently authored native core-audit helper snapshots; not a new independent audit, native journal verification, tokenizer replay, hidden-feature reconstruction or model inference. Exposed old A/B development only.

Both exact raw-row exports contain all 1,024 retained generations, stored token IDs, finish reasons, elapsed costs and four-arm factor scores. Their complete metrics and selection are reconstructed before expected summary numbers are parsed. The native audit required original complete journals and fitted instruments; this bundle retains its receipt and does not repeat that native feature-map audit. Native absolute paths are provenance strings, never replay inputs. No model weights, hidden features or fitted coefficients are included. A development failure stays a failure; even success does not authorize a fresh main study.
