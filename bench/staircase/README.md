# Staircase

A long-conversation memory benchmark: one business conversation (file uploads, edits, revisions) that grows step by step
to a model's maximum context, with tasks at every step asked to the model alone and through terrabeam's session ledger on
the same cached history. Data, card and results: https://huggingface.co/datasets/tablinum/staircase

```bash
python3 staircase_gen.py --out staircase.jsonl --tokenizer tokenizer.json --seeds 1 --max 1M
terrabeam run tablinum/Moon-Beam-2-8B-A1B-GGUF --port 8080 &
python3 staircase_client.py --server http://127.0.0.1:8080 --data staircase.jsonl --out run.jsonl --label mb2 --arms off,on
python3 staircase_client.py --summarize run.jsonl
```

The ledger's retrieval can be checked without a model:
`TB_AUX=~/.cache/terrabeam/aux TB_STAIR_ALL=staircase.jsonl:512k cargo test --release -p terrabeam eval_staircase_retrieval -- --ignored --nocapture`

## Also here

- `staircase_msp_gen.py`: **Staircase-MSP**, the same machinery at a managed cloud provider (agreements, VM inventories and
  resizes, firewall rules, change-board decisions, incident tickets with logs). Same output format and scorer.
- `staircase_client.py --arms off,on,oracle`: the **oracle** arm hands the model each task's gold evidence in the ledger's
  layout (ledger off), separating what retrieval misses from what the model fails to use. `--window 64K` sets the ledger's
  sliding window per request.
- `rescore.py RESULTS DATA`: re-grades saved answers with the current scorer.
- The departmental Workbench lives in [../workbench](../workbench).
