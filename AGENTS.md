# IDD-AW physics-based dehazing: autonomous experiment loop

> MASTER INSTRUCTIONS: OPENCODE_INSTRUCTIONS.txt. If this file and that one disagree, that file wins.
> Environment note: current workstation checks used PowerShell and global Python 3.12; `.venv` may be absent. The master procedure still governs experiment behavior.

**READ `OPENCODE_INSTRUCTIONS.txt` FIRST. It is the full procedure and wins on any conflict. Then read `docs/CHANGES_LOG.md`.**

Goal: a small model (PhysDehazeNet: predicts transmission t and airlight A, J = (I - A(1-t))/t) that removes real fog from IDD-AW RGB
frames, trained with NIR as an auxiliary signal. There is NO ground truth for real fog, so every proxy can be gamed. Your job is to find
objective/architecture changes that genuinely improve real FOG frames, not to raise a number.

## Environment
Windows, cmd. Python venv at `.venv` (already active). RTX laptop GPU with 8 GB VRAM. Do not install packages without asking.
Never run long jobs in the background. One experiment = `python run_exp.py "<hypothesis>"` (25 epochs by default, 90 min wall limit unless the human passes --wall-minutes).

## Files
EDITABLE: `config.py` (hyper-parameters, loss weights), `losses.py` (objective), `model.py` (architecture), `train.py` (loop).
FROZEN (hash-checked, run_exp.py aborts if they change; never edit): `common.py`, `prep.py`, `evaluate.py`, `run_exp.py`, `freeze.py`,
`baseline.json`, `FROZEN.sha256`. Do not touch `data/`. Do not delete `runs/` or `results.tsv`.
Contract: `model.build()` returns a module; `forward(I)` returns `(J, t, A, t_logits, A_logits)`; keep it ONNX-exportable.

## The loop (repeat; max 8 experiments per session, then stop and report in chat)
1. Read `results.tsv` (all rows) and the last `runs/<id>/train.log`. Write a one-line hypothesis based on evidence (loss parts, J/I luma, FOG t).
2. Edit only the editable files. Change ONE idea per experiment.
3. `python check.py` (must print CHECK OK). Use `python check.py --mem` only if you change batch size or model size.
4. `python run_exp.py "<hypothesis>"` (use `--smoke --bs 2` first if you changed train.py or the model).
5. Read the RESULT block. ADVICE says KEEP only if the run is valid AND has better fog_brisque than every earlier valid run.
   - KEEP: `git add -A` then `git commit -m "exp <id>: <hypothesis> -> <result>"`.
   - REVERT: `git checkout -- config.py model.py losses.py train.py`, then `git add results.tsv` and `git commit -m "exp <id>: reverted"`
     (results.tsv is append-only history; never delete rows).
6. Stop and report if: 3 consecutive experiments crash or are invalid; a frozen file reports a change; or GPU out-of-memory persists after halving the batch size.

## Reading results
`valid=False` means a guard failed (over-dark, identity, fires on rain/snow/lowlight, or saturated sky). Invalid runs never count, even if NIQE/BRISQUE look great:
classical dark channel prior also scores well on NIQE/BRISQUE while painting the sky magenta. Reference (Kaggle, 154 FOG val frames; local values in baseline.json):
identity NIQE 14.0 / BRISQUE 34.1; classical DCP NIQE 9.8 / BRISQUE 22.0. Known history: V2 = identity on real frames; V3 = over-dark with red cast (unbounded dark-channel loss).
Loss parts printed per epoch: warm (synthetic-haze paired), struct (edges vs NIR), dcp (hinge), anchor (brightness), color (cast), cons (consistency).

## Rules that protect the result
- Never edit thresholds, metrics, splits or baselines to make a run pass. Never skip `run_exp.py`.
- Do not claim an improvement from numbers alone. `human_review` stays `pending`; only the human sets it after viewing `runs/<id>/fig_fog_compare.png`.
- If the objective seems to need ground truth we do not have, say so in NOTES.md instead of inventing a proxy.
- Keep the final report short: table of experiments (id, hypothesis, valid, brisque, niqe), what worked, what did not, and the next idea.
