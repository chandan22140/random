# NSE ICT simulation

For the new 21-case parallel research campaign, follow the [second PC agent instructions](experiments/GRID_HANDOFF.md). It uses the separate `nse-grid-inputs-v1.zip` package. The older caption handoff below lacks the recovered hourly bars.

The NSE research uses local historical candles. The caption revision covers 51 executable setups with 42 rule revisions and includes a pooled structural-target versus 2R comparison. The first replay used four yearly folds, 40 stock cohort definitions, and a separate minute-data basket. The [four-fold results](experiments/nse_caption_positive_all_folds.csv) and [caption rule evidence](experiments/ict_caption_index.csv) are included here.

## Set up the second PC

Use 64-bit Python 3.12. Run the commands from the repository root in PowerShell.

```powershell
git clone https://github.com/chandan22140/random.git
cd random
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-nse.txt
```

Copy the separately transferred `nse-ict-handoff.zip` to the second PC and extract it in the repository root. It supplies the prepared daily and hourly cache, cap and industry metadata, minute bars for the study basket, and caption and baseline checkpoints. The prepared cache works in the new clone without the original downloads. If you have the original `indian_data/` files and need to rebuild the cache, run `indian_ict_wide_prepare.py` from the root. The source PDFs are optional for a simulation replay.

```powershell
Expand-Archive -LiteralPath 'D:\transfer\nse-ict-handoff.zip' -DestinationPath .
$python = '.\.venv\Scripts\python.exe'
& $python -m unittest experiments.test_indian_joint_engine
& $python indian_ict_wide_run.py --out output/indian_ict_overnight/caption_revision/hourly --status
```

The handoff uses the original 2023–2026 market sample. Prices, results databases, locally supplied PDFs, caption text, and Upstox credentials stay outside Git.

## Resume or rerun the caption study

The pipeline skips stages already marked complete in `output/indian_ict_overnight/caption_revision/pipeline.json`. Give it a fresh UTC deadline when continuing a checkpointed run. Use a new `--out` path for a fresh run.

```powershell
$deadline = (Get-Date).ToUniversalTime().AddDays(7).ToString('yyyy-MM-ddTHH:mm:ssZ')
& $python indian_ict_wide_caption_pipeline.py --deadline $deadline
```

The caption replay in the handoff is already complete. Its review files live in `output/indian_ict_overnight/caption_revision/`.

## Run the wider caption parameter search

Use a separate output directory for the wider profile and portfolio sensitivity search. Its result IDs live in `results.sqlite`. Rerun the same command with a later deadline to continue a checkpointed search. The structural-target policy applies when a setup supplies an absolute target. In that arm, fixed-R take-profit fields have no effect on the target. `--deeper-rounds 0` runs through selection and frozen replay before stopping.

```powershell
& $python indian_ict_wide_run.py `
  --signals-module indian_ict_wide_caption_signals `
  --out output/indian_ict_overnight/caption_parameter_search `
  --cache-dir output/indian_ict_overnight/cache `
  --cap-csv output/indian_ict_overnight/metadata/cap.csv `
  --industry-csv output/indian_ict_overnight/metadata/industry.csv `
  --skip-prepare --profile-limit 3 --workers 2 --max-mem-gb 2.6 `
  --min-cohort-stocks 1 --deeper-rounds 32 --deadline $deadline
```

Use the same `--out` path with `--status` for live progress. The study fits on an 8 GB machine with the two-worker settings shown above.
