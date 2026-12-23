# NSE strategy research grid

For the full planned campaign, start with [the second PC instructions](GRID_HANDOFF.md). Use the project root in PowerShell. The prepared cache, industry and cap metadata and recovered bars in nse-grid-inputs-v1.zip suffice. The original vendor downloads are only needed for rebuilding the inputs. This simulator has no broker connection.

```powershell
python -m experiments.grid_coverage
python -m experiments.research_grid plan
python -u -m experiments.research_grid run --name guided_v1 --design guided
python -m experiments.research_grid report --name guided_v1
```

The first two commands refresh the coverage CSVs, space.json and plan.csv under output/strategy_grid. A filtered plan replaces those last two files. Run the unfiltered plan to restore them. A run saves each completed case, year and setting in NAME/study.sqlite. Repeat the identical run command after interruption. Use a new name for independent studies. Reports combine all records under a name. The revision guard checks selected source files and cache metadata. Start fresh if raw inputs change. Use one writer per name.

## Search choices

* base compares profile 0 caption signals and the new research reference using the same revised simulator. Historical portfolio results can differ.
* single explores each listed value. Some controls activate a prerequisite. Volume window needs a volume filter, breakeven volume needs a breakeven trigger and weekday gaps need daily or hourly decisions.
* guided adds the applicable interactions in research_space.PAIRS. The default keeps the 21 original category and timeframe combinations. NWOG additionally tests first-hour and first-day decisions.
* pairs enumerates changes on every pair of axes around the reference. Breakeven volume and volume windows activate their parent filters as in single. Other conditional settings can be inactive or equivalent.
* campaign deduplicates guided, pairs and six higher-order products per strategy. See products.json after planning. Each product is crossed separately. Threads run independent case/year combinations. Use --workers 2 or adjust for RAM. One case and one year together have only one unit of parallel work.
* --axes overrides design with an exact product for the named axes. Include prerequisite axes explicitly. Use --limit for a deterministic prefix beyond both reference rows. Equivalent settings can collapse in storage.
* full enumerates the entire declared product lazily. Even case 1 exceeds 10^21 tuples. Avoid unrestricted full runs. Reporting loads a case into memory. Split large studies by case or axis group.

```powershell
python -m experiments.research_grid plan --design pairs
python -u -m experiments.research_grid run --name vacuum_entries --cases 1 2 3 --axes depth stop stop_pad target expiry
python -u -m experiments.research_grid run --name range_01 --cases 7 --axes range_n clearance expiry timeout target
python -u -m experiments.research_grid run --name pairs_07 --cases 7 --design pairs
```

## Interpretation

paper_coverage.csv maps 27 research records to hypotheses and applicable controls. vacuum_coverage.csv covers 11 entries in the separate gap bibliography with some overlap. strategy_coverage.csv separates proposed experiments in the reading notes from available axes and guided pairs. The papers motivate tests. They do not establish that the proposed ICT rules work.

Each annual replay starts at INR 1 million, long only, with open positions marked at year end. Limits require penetration by default. Flat bars cannot fill. Stops precede targets when both are possible. Participation uses historical and realized volume as an execution stress assumption. Cost is one-way slippage in basis points in addition to the existing fee function. Minimum room includes modeled slippage but excludes statutory charges. Fixed R targets use planned risk. Actual opening gaps can change realized R. The opening gap contribution measures held shares from prior mark to next session open. Weekly data only capture the interweek gap. Residual includes costs. Sector data are a static snapshot.

summary.csv lists settings relative to the research reference, annual returns in percent, drawdown magnitude, Sharpe, trade counts and sensitivity to removing the top three symbol contributions. case_NN_annual.csv contains full inputs and annual diagnostics. bootstrap.csv tests the maximum mean excess return over NIFTYBEES within a case and cost using 500 stationary bootstrap draws on aligned complete folds. Mixed intraday NWOG clocks are excluded from the weekly bootstrap. There is no correction across separate campaigns. Both 2023–24 and 2025–26 were previously inspected. Reserve genuinely new data for confirmation.

## Remaining evidence gaps

Weekly and hourly candles cannot identify signed flow, queue priority, spread, auction executions or historical circuit bands. Tick and fill settings are stress tests. No authoritative corporate-action or point-in-time classification reconstruction is included. Check stale marks, survivorship and missing sessions before interpreting results. Matched event studies, shuffled dates, per-phase survivor ledgers, individual missed-winner attribution and a complete partial-gap inventory remain separate research tasks. Component ablations and aggregate diagnostics only approximate those questions. Inspect sparse and zero-trade rows before ranking.
