# Local curated corpus (`local_corpus.jsonl`)

One JSON object per line, written by a human reviewer:

```json
{"title": "...", "url": "https://www.understood.org/...", "summary": "your own short summary",
 "year": "2024", "doi": null, "pmid": null, "source": "understood", "curated": true}
```

* Only add URLs you have actually opened and checked. Never generate entries with an LLM.
* Do NOT paste copyrighted text (DSM-5-TR, ICD-11, paywalled articles) unless you hold the licence; store your own summary + metadata.
* Items with a DOI/PMID are verified live; items without identifiers are used only when `"curated": true` and the domain is allow-listed.
