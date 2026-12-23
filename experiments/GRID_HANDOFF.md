# Agent instructions for the second PC

Run the NSE historical cash-equity research campaign to completion. Use local simulation only. Do not send orders, request credentials, change the live paper study, upload market data or commit results. Keep the same commit, inputs and study name throughout. There is no time cutoff.

## 1. Prepare a clean Windows checkout

Use 64-bit Python 3.12 and PowerShell. Place the separately supplied nse-grid-inputs-v1.zip in D:\transfer or adjust the path. The archive contains the prepared shards, cap and industry metadata and observed incomplete-session bars. The older caption ZIP alone lacks the recovered bars. No brokerage connection, original vendor files, research PDFs or old databases are needed. Use local SSD space for SQLite and reports, preferably 15 GB or more free. Avoid network and synced folders.

```powershell
git clone https://github.com/chandan22140/random.git nse-grid
Set-Location nse-grid
git rev-parse HEAD
$zip = 'D:\transfer\nse-grid-inputs-v1.zip'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne '0a3b576262b6ac011f373b77d45e1eb0794c92de9bdc45839bd97fad7c38fcb8') { throw 'Wrong input archive' }
py -3.12 -m zipfile -e $zip .
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-nse.txt
```

Stop on any failing command, diagnose and correct the environment before continuing. Record the commit and input checksum with results. For a resumed study, use the existing directory and skip extraction and installation.

## 2. Verify the environment and planned search

Run from the checkout root. Set these environment variables in each new shell to avoid nested CPU pools. Start with two worker threads. Every thread holds its own market panel. Measure peak RAM while running the large hourly cases before increasing workers. Use one if memory is tight.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
& $py -m unittest experiments.test_research_grid
& $py -m experiments.grid_coverage
& $py -m experiments.research_grid plan --design campaign
& $py -u -m experiments.research_grid run --name smoke_v1 --design base --years 2024 --workers 2
& $py -u -m experiments.research_grid run --name smoke_v1 --design base --years 2024 --workers 2
```

Expect 42 total smoke rows covering 21 cases, with zero additions on repeat. Check output/strategy_grid/plan.csv, space.json and products.json. Expect 572,632 annual trials in the campaign. The three coverage CSVs describe the source evidence and controls.

## 3. Run the complete campaign

```powershell
& $py -u -m experiments.research_grid run --design campaign --name nse_campaign_v1 --workers 2
```

Keep this process running in a persistent terminal or a supervised local job. Prevent sleep during the run. Do not add a deadline, --limit, --axes, --cases or --years. Do not launch simultaneous commands writing the same study. Worker threads divide case/year tasks. They do not change which settings are tested. The campaign includes all 21 original cohort/timeframe rows and separate 2023, 2024, 2025 and 2026 replays. Each annual simulation starts at INR 1,000,000. Use the data as supplied, including the partial final year.

One campaign command includes both reference arms, all single changes, research-guided interactions, every pair of declared axes at all value combinations, and the following exact higher-order products. Shared settings are deduplicated. Each product varies all its listed axes together around the reference. Conditional rules can disable a setting, for example expiry on next-open orders. A breakeven threshold or volume filter is activated where needed for dependent pair tests. This is a specified finite search. An unrestricted --design full is impractical and is outside this campaign.

| Cases | Strategy | Strategy-specific joint grid |
|---|---|---|
| 1, 2, 3 | Vacuum block | gap × depth × stop × target × expiry |
| 4 | Raw order block | age × body × anchor × stop × target |
| 5 | NIFTY relative strength | look × skip × rank × lead × ratio_exit |
| 6, 9 | FVG retest | width × body × depth × stop × target |
| 7, 8, 10 | Breakout pullback | range_n × clearance × depth × stop × target |
| 11, 12, 15 | MSS | engage × gate × confirm × volume × body |
| 13 | AMD swing | box × box_width × sweep × delay × target |
| 14, 16 | Liquidity void | run × move × overlap × depth × target |
| 17 | New week opening gap | clock × calendar × gap × hold × stop × target |
| 18 | IRL to ERL | swing × age × discount × gap_age × target |
| 19, 20 | MMXM | box × expansion × shift × reversal × gap_age |
| 21 | ERL to IRL | sweep × delay × fresh × target_age × target |

Every strategy also gets these five joint grids.

- entry × stop_pad × target × timeout
- risk × slots × weight × participation
- breakeven × be_volume × partial × trail
- volume × volume_window × turnover × breadth
- fill × cost × participation × expiry

## 4. Monitor, resume and validate

From a second terminal in the checkout use the following command.

```powershell
.\.venv\Scripts\python.exe -m experiments.research_grid status --name nse_campaign_v1
```

SQLite commits one completed annual trial at a time. An interrupted trial may rerun. After a stop, repeat step 3 with the same name and revision. Worker count can change. If the revision guard fails, restore the original checkout and inputs. Never delete the database or bypass the guard. For backups stop the runner and preserve the entire study directory including any SQLite sidecar files.

The run writes reports at the end. Allow extra time for reporting even after counts reach the target. If reporting was interrupted, use the report command after the worker process exits.

```powershell
.\.venv\Scripts\python.exe -m experiments.research_grid report --name nse_campaign_v1
```

Run the following verification after reporting. It checks SQLite integrity, the revision, every case/year configuration ID and all 143,158 complete summary rows.

```powershell
.\.venv\Scripts\python.exe -m experiments.verify_grid --name nse_campaign_v1
```

Preserve expected.json, the database, case annual CSVs, summary.csv, bootstrap.csv, plan.csv, products.json and space.json.

## 5. Return a research report

Compare caption and research references, the best single settings and the joint settings within each cohort and cost. Select candidates on 2023–24 only. Show 2025–26 separately as previously examined data. Report annual net returns, median Sharpe, worst drawdown, tail losses, minimum yearly trade count, performance excluding the top three symbols and blocked fills. Flag sparse strategies, nearby parameter instability, large cost sensitivity, stale marks and missing data. Never rank zero-trade runs as profitable. Report which settings changed jointly, with both single controls where available. Flag candidates lacking matching cost or single controls. Do not claim a global optimum or independent out-of-sample validation. See [method limits](RESEARCH_GRID.md).
