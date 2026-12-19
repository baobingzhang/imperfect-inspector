# Imperfect Inspector: validator retention audits for LLM pipelines

Code and data for the paper **"Is an Imperfect Inspector Still Worth Keeping? Reliability
Analysis and Certified Audits of Output Validators in LLM Pipelines"**
(Baobing Zhang and Yongjun Zheng, University of Hertfordshire).

LLM pipelines often put a validator in front of the generator and judge it by how many
bad outputs it removes. That count is not what keeping the validator buys. The quantity
that matters is the **retention benefit** `b`: how much the validator lowers the defect
rate of what is delivered. The paper shows that:

- `b` has the sign of Youden's index `J = 1 - β - φ`. The reject rate and the removal
  count are upper bounds on it, and `b` can be near zero while both stay high.
- `b` cannot be identified from the validator's own verdicts. A small sample of
  oracle labels, stratified on the verdict, settles the keep-or-retire decision.
- In five pipelines (scene specifications, Spider, BIRD, BFCL tool calls, HumanEval+
  code) with open-weight generators of 0.5B to 14B parameters, the validator's blind spot
  `β` rises as the generator improves.

This repository reproduces the paper's analyses and figures from the released verdict
and oracle records. It does not regenerate the records: that step needs local LLMs and
the benchmark datasets.

## Quick start

```bash
pip install -r requirements.txt
./run.sh            # quick mode, a few minutes on a laptop CPU
FULL=1 ./run.sh     # the paper's replicate counts; several hours
```

`run.sh` unpacks the data, runs the six steps below, writes JSON to `results/` and PDF/PNG
figures to `figures/`, and ends with `scripts/check_numbers.py`. That script asserts that
the recomputed point estimates match the paper. Simulation outputs vary with the replicate
count, so for those it only checks the qualitative claims and prints the values for
comparison.

| Step | Script | Paper |
|---|---|---|
| Per-cell `q, β, φ, p_V`, removal count, `b`, cluster-bootstrap CIs | `fig_data.py` | Figs. 2, 3, 5, 6; Table IV |
| Within-family slopes of the blind spot | `family_slopes.py` | Sec. VI-B, Table V |
| Benefit in a regenerate loop (SQL, BIRD) | `regen_benefit.py` | Fig. 4 |
| What `n` oracle labels certify, fixed budgets | `cert_compare.py` | Fig. 7, Sec. VI-D |
| Sequential keep-or-retire audit, Algorithm 1 | `sequential_audit.py`, `sequential_audit_onesided.py` | Fig. 8, Sec. VI-D |
| Figures | `make_figs.py` | Figs. 2–8 |

Tail of a quick run (3 min on one CPU core):

```
cell                 p_V    removal  benefit b
scene  qwen2.5:7b    0.853  0.538    0.035
sql    qwen2.5:7b    0.183  0.141    0.099
bird   qwen2.5:7b    0.453  0.396    0.189

certificate (p_V known) / Clopper-Pearson excess, n>=100: min 2.43, median 4.00, max 16.09   (paper, 2000 reps: 2.4 / 4.0 / 16)
seq_audit.json             stratified fewer labels on 23 of 44 pairs (paper: 28 of 44)
seq_audit_onesided.json    stratified fewer labels on 32 of 44 pairs (paper: 42 of 44)

all checks passed
```

The point estimates match the paper exactly. The sequential-audit counts use 20 runs per
pair in quick mode, against 200 in the paper, so close pairs can flip; use `FULL=1` to
reproduce them.

## Data

`data/*.jsonl.gz`: one JSON record per generated output. The records hold verdicts,
oracle labels and task ids only, with no benchmark text and no generated text.

| File | Records | Content |
|---|---|---|
| `instances_v2.jsonl.gz` | 34,718 | 9 registered generators (Qwen2.5, Llama 3.x, Gemma 2) × scene, Spider, BIRD, BFCL |
| `instances_v4_ext.jsonl.gz` | 73,291 | the 9 above plus 10 extension checkpoints (Qwen2.5-Coder, Falcon3, Granite-3.1, EXAONE-3.5) |
| `instances_gen14_sqlbird.jsonl.gz` | 53,580 | Spider and BIRD including Qwen2.5-14B |
| `instances_code.jsonl.gz` | 9,348 | HumanEval+ (post hoc) |

| Field | Meaning |
|---|---|
| `domain` | `scene`, `sql` (Spider), `bird`, `tool` (BFCL), `code` |
| `model`, `family`, `size_b` | generator checkpoint (ollama tag), model family, parameters in billions |
| `cluster` | input/task id; the bootstrap resamples whole clusters |
| `v_struct`, `v_judge` | reject verdicts of the structural checks and of the LLM judge (`qwen2.5:7b`) |
| `o_invalid` | oracle label: the output fails when executed (`O = 0`) |
| `layer` | defect layer from the oracle: `format`, `content` or `valid` |
| `difficulty` | BIRD difficulty level, where available |
| `n_out`, `o_why` | output length in characters; failure reason of the code oracle |

The validator is the rule family on scene specifications and "structural OR judge"
elsewhere. On code it is the unit tests shipped with HumanEval.

## Notation

| Symbol | Meaning |
|---|---|
| `q` | defect rate, `P(O = 0)` |
| `β` | blind spot (miss rate), `P(V accepts \| O = 0)` |
| `φ` | over-rejection, `P(V rejects \| O = 1)` |
| `p_V` | reject rate |
| `q(1 - β)` | removal count |
| `r_1` | delivered defect rate if the validator is kept, `P(O = 0 \| V accepts)` |
| `b` | retention benefit, `b = q - r_1` |
| `τ` | cost threshold, `τ = (c_V + p_V) / ((1 - p_V) c_d)`; keep the validator iff `b > τ` |

## Not included

- Generating the outputs, which needs ollama 0.15.6 with the listed checkpoints.
- The oracles, which need the Spider, BIRD, BFCL v3 and HumanEval+ datasets under their
  own licences.
- Robustness reruns with other judges, which the paper's supplement reports.

These parts depend on local models and external datasets, and are available from the
authors on request.

## Citation

```bibtex
@unpublished{zhang2026inspector,
  title  = {Is an Imperfect Inspector Still Worth Keeping? Reliability Analysis and
            Certified Audits of Output Validators in {LLM} Pipelines},
  author = {Zhang, Baobing and Zheng, Yongjun},
  note   = {Manuscript},
  year   = {2026}
}
```

## License

MIT for the code (see `LICENSE`). The records in `data/` are derived from outputs on
Spider, BIRD, BFCL and HumanEval+ and contain task ids only; cite those benchmarks if you
use them.
