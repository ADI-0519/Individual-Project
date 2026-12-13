# Saved-score metric replay

Requires Python 3.11+ and NumPy only. From any location run:

```text
python replay_transport.py --bundle . --output ../new-replay-receipt.json
```

Saved-score metric replay using exact previously audited helper snapshots; no model calls, fits, tokenizer, hidden vectors, frozen-map reconstruction or new independent audit.

The retained auditor snapshots were authored independently for the native audits; this replay reuses them and is not another independent audit. All latent/prose/qualification metrics and 10,000-draw paired context intervals are reconstructed before saved result numbers are parsed. Integrity verification hashes compressed result bytes first. Raw prose text, recorded finish reason and generated-token counts are replayed; tokenizer/forced-prefix alignment remains native evidence. Neither activations nor coefficients/model weights are included. Native absolute paths in evidence are metadata strings, never input paths for replay. An unqualified comparator remains unqualified.
