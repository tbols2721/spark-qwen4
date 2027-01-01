# Research repository guidance

- This is an offline CPU reference and planning foundation, not a working model
  engine. Label hypothetical memory and numerical examples; do not present
  estimates as measured GPU behavior or upstream-equivalence evidence.
- Do not download or execute model-supplied code, weights, containers, GPU
  workloads, or contact model APIs in routine checks. Use synthetic fixtures.
- Record model revision, config provenance, licenses and numerical assumptions.
  Do not post real prompts, private configs, API keys, hardware logs or weights.
- Run `python3 -m unittest discover -s tests -v`, the README CLI examples and
  `git diff --check`. Keep CI read-only, scanner redaction and exact action pins.
- Run any future comparison on isolated, authorized hardware with fixed token IDs,
  identical revision/precision, context lengths and documented runtime settings.
  Do not modify user installations or publish results without evidence.
