# CS224V starter kit: teaching small models domain semantics

Small open models already read historical documents as well as Claude when they are taught on Claude's labels.
What they cannot yet do is the part that needs domain knowledge. This kit gives you the working pipeline, frozen
data, Claude's teaching labels, and baselines you can reproduce. Your job is to close one of the gaps below.

| Track | Task | Baseline (open) | Target (Claude) | Ceiling |
|---|---|---|---|---|
| A | Group newspaper lines into articles, in reading order (block order, higher is better) | 0.538 untaught, 0.548 best taught | 0.712 | 0.808 |
| B | Read a glossed Latin legal manuscript, abbreviations included (skeleton CER vs Claude, lower is better) | 0.257 | 0 by definition; Claude vs itself 0.16 | - |
| C | Make the evaluation trustworthy: human checks, bigger test sets, label curves | - | - | - |

The handout (background, ideas per track, milestones) is the course doc; this README is how to run things.

## 1. Check your setup (laptop, no GPU, 5 minutes)

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install pillow numpy
python eval/score_latin.py data/latin/baseline_e2e_test.jsonl
python eval/score_newspaper.py data/newspaper/baselines/claude_groups_test.jsonl data/newspaper/baselines/best_open_test.jsonl
```

Expected output (the newspaper scorer takes ~3 minutes per file):

```
baseline_e2e_test.jsonl  bands 69/69  skel CER 0.257  ...
claude_groups_test.jsonl F1 0.878 {'coverage': 0.927, 'order_in_read': 0.712, 'whole_in_read': 0.547, 'contiguity2': 0.658}
best_open_test.jsonl     F1 0.878 {'coverage': 0.925, 'order_in_read': 0.548, 'whole_in_read': 0.338, 'contiguity2': 0.505}
```

If you see these numbers, your scorer matches ours.

## 2. Data

All splits are frozen. **Never train or tune on a test file.**

### Newspapers: `data/newspaper/` (ECPO *Jingbao*, 1920s-30s, traditional Chinese, vertical columns)

| File | What it is |
|---|---|
| `open_lines_{dev,test}.jsonl` | **Your input.** The open pipeline's reading of 22 dev / 23 test page spreads, as zones (`box`, `text`), one printed line per text line. Characters are good (F1 0.878); the order is box order, not article order. |
| `claude_groups_dev.jsonl` | **Teacher labels.** Claude grouping those same dev lines into articles: `pages[<page id>].order` is the line order, `.lines` / `.boxes` the input lines, `.raw` Claude's answer. |
| `teach_page_pairs.jsonl` | 318 ready-made (prompt, answer) pairs for whole-page grouping (dev only, box-shuffle augmentation). |
| `teach_run_pairs.jsonl` | 6,974 balanced (two adjacent runs, continue/break) decisions derived from Claude's groupings. |
| `baselines/*.jsonl` | Claude's test grouping (the target) and the best open student. |
| `visual_gt/` | Human layout rectangles (article / additional / advertisement / image) for 82 folds, ECPO JB-visualGT, CC-BY. |
| `../ecpo_cir/` | Human transcriptions with article blocks: the ground truth the scorer reads. |

A prediction for scoring is one `{"fold", "text"}` line per page, with the text in your reading order.

### Latin: `data/latin/` (Munich, BSB, Clm 3501, a glossed legal codex)

| File | What it is |
|---|---|
| `train.jsonl` / `test.jsonl` | 226 / 69 bands (leaves 58-65 / 66-68): `image`, `role` (text-column, gloss, marginal, display), `target` = Claude's adjudicated final reading. |
| `bands/` | The band images. |
| `teacher_traces/` | Claude's full agent episodes per band: blind read, constrained read, adjudication decisions, zooms, abbreviation-bank lookups. Use these to teach procedure (Track B ideas). |
| `baseline_e2e_test.jsonl` | The CHURRO-3B end-to-end student's predictions (0.257). |

There is **no human ground truth** for Clm 3501: scores are against Claude. Building some is Track C.

The abbreviation banks (Cappelli), the allegatio (legal citation) parser and the Gold Manual procedure live in the
OVAL repo: `git clone git@github.com:stanford-oval/ancient-text-ocr.git` and `export JIT_REPO=<that checkout>`
before running `dsl/latin_enrich.py` or the agent code.

### CATMuS Medieval: `data/catmus/` (human ground truth, CC-BY 4.0)

181 test bands from 22 unseen hands (9th-16th c.), 173 train bands from 16 hands, with human (`pairs_gt.jsonl`)
and Claude (`pairs_opus.jsonl`) labels. Use it to check that a Latin method helps on human-verified data:
`python catmus/score.py data/catmus/test.jsonl <preds.jsonl>` (preds: `{id, pred}`; Claude 0.076 letter error,
CHURRO-3B taught on human labels 0.079, untaught 0.146).

## 3. Reproduce a baseline on the GPU cluster

Edit `env.sh` (two paths), make the venv with `pip install -r requirements.txt`, then:

```bash
sbatch slurm/track_a_teach_stitcher.sh Qwen/Qwen2.5-7B-Instruct q7    # Track A, ~0.55 block order, H200 (141G)
sbatch slurm/track_b_e2e_student.sh e2e_v1                             # Track B, ~0.26 CER, one 80G GPU, ~30 min
```

Models: `Qwen/Qwen2.5-{7,14,32}B-Instruct` (text), `stanford-oval/churro-3B`, `Qwen/Qwen3-VL-{2,4,8,32}B-Instruct` (vision).
A 7B LoRA fits on one 80 GB GPU; 32B needs a 141 GB H200 (`--constraint=141G`).

## 4. Code map

| Path | What it does |
|---|---|
| `eval/` | The scorers you are graded on, and Latin inference. |
| `ecpo/stitch.py` | Hand-written page stitcher (prompt + `parse_groups`): the Track A starting point. |
| `ecpo/runs_stitch.py`, `ecpo/successor.py` | Run-level stitcher: continue/break and successor decisions, cautious mode. |
| `ecpo/contiguity2.py`, `ecpo/eval_ecpo.py` | Reading-order metric and character F1. `ecpo/metric_sanity.py` checks the metric. |
| `ecpo/oracle_lines.py` | The 0.808 ceiling: each line assigned to its human article. |
| `ecpo/stitch_claude.py`, `ecpo/teach_step.py` | Claude executing a step, to make new teacher labels (costs API money). |
| `agent/` | The Latin reading agent (`protocol.py`, `teacher.py`), its students (`sft.py`, `student_run.py`) and the end-to-end student (`e2e.py`). |
| `dsl/` | ChurroIR, the document representation (`SPEC.md`); `latin_enrich.py` extracts typed abbreviations and citations. |
| `train_lora.py`, `apps/text_sft.py` | LoRA training for vision and text models. |
| `framework/` | The AI engineer (`engineer2.py`) and the article-assembly task (`task_assemble.py`): stretch goal. |
| `planner/` | Learn-then-test certification (`ltt.py`) and the cost/quality planner. |

## 5. Rules

- **API money.** Everything in sections 1-3 runs with no API calls. Scripts that call Claude read `LITELLM_KEY`
  from the environment; never commit a key, and log what you spend.
- **Splits.** Dev for development, test once per milestone report.
- **Report** block order (Track A) or skeleton CER by role (Track B) on the full test set, with the baseline row next to yours.
