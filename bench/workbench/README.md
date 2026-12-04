# Workbench: departmental Staircases

`workbench_gen.py` grows one working conversation per department (Sales, Marketing, Finance, HR, Legal, Customer Success)
to a model's maximum context, with real `.xlsx`, `.docx` and `.pptx` files and Mermaid diagrams (org charts, process flows)
that are uploaded, revised and corrected along the way. Every step asks four kinds of task, each with its verbatim evidence:

| Format | What it asks |
|---|---|
| `short` | a fact, a table cell, a value that changed, a decision, a sum |
| `mc` | multiple choice A-D; the distractors include the superseded value and other records' values |
| `diagram` | who reports to whom after a reorg; which step follows another after a process change |
| `deliverable` | cowork edits: the current rows as CSV, a slide or summary with the current figures |

```sh
python3 workbench_gen.py --vertical all --out wb.jsonl --files-dir files/ --tokenizer tokenizer.json --max 256k
# or size it with the served model's own tokenizer: --tokenize-url http://127.0.0.1:8080
python3 ../staircase/staircase_client.py --server http://127.0.0.1:8080 --data wb.jsonl --out run.jsonl --label mymodel \
  --arms off,on,oracle --max-step 256k
python3 ../staircase/staircase_client.py --summarize run.jsonl      # per step, per type, per format
```

`--files-dir` writes the office files themselves (needs `openpyxl`, `python-docx`, `python-pptx`); without it only the
conversation is generated. Names, companies and numbers are fictional; `--company` sets the employer's name.
