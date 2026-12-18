# CODEV Rules Engine

Model-free forward-chaining rules engine with incremental fact updates,
provenance traces, persona rule packs, and complete retraction.

## What is included

The standalone `rules_engine/` package contains:

- a small rule language based on typed facts, conditions, bindings, and conclusions;
- deterministic forward chaining with fact-kind indexing;
- traces from every derived question to its rule and parent facts;
- persona rule packs;
- the exact ten-question Excel-export fixture;
- retraction whose result is checked against a fresh recomputation.

The engine uses only the Python standard library. It has no model, prompt,
provider, API key, or external inference dependency.

## Verification

```powershell
python -m unittest tests.test_rules_engine -v
```

The test suite checks the exact question set from
`demo/use_case_export_contrats_rouges.txt`, trace provenance, and randomized
sequences of fact additions and retractions.

## Licence

This repository is distributed under the MIT licence. See [LICENSE](LICENSE).
