# Research map for the hourly NSE vacuum block

I found studies of overnight price discovery, price bands, liquidity and risk sizing. None of the studies I could verify tested the exact ICT rule in this repository. The most useful distinction is between a stock continuing to rise and an investor being able to buy it at the recorded price. The parameter values in this study are experimental choices.

## First reads for this strategy

| Research and market | Evidence | Experiment or implication |
|---|---|---|
| [Chari and Inamdar, Impact of Price Limit on Stock Performance, p. 128](https://icmai.in/upload/Institute/Research_Bulletin/Vol_43_I.pdf#page=128) · NSE | Cumulative abnormal returns rose after upper-band events in the historical sample. The event study measures subsequent prices. It does not establish entry availability. | Split P&L by one-price entry bars, reject those fills as a stress test, try next-open entries and signals with an observed range. Obtain daily historical bands before labeling any trade a circuit hit. |
| [The Effectiveness of Price Bands on Emerging Markets](https://ideas.repec.org/a/jfr/afr111/v7y2018i4p195.html) · India | The authors find little support for volatility spillover or delayed price discovery under their methodology. | Treat delayed continuation as a hypothesis. Distinguish the first hour from later bars and vary the order lifetime. |
| [Krishnan and Mishra, Intraday Liquidity Patterns in Indian Stock Market](https://research.monash.edu/en/publications/intraday-liquidity-patterns-in-indian-stock-market/) · NSE | The intraday pattern in trading activity and transaction costs means high volume alone can be a poor measure of cheap execution. Their sample covers liquid stocks. | Compare lagged turnover, size limits, 10/15/20 bps per side, and a stricter realized-volume bound. Small-cap spreads need separate measurement. |
| [Understanding the Microstructure of Indian Markets](https://nsearchives.nseindia.com/content/research/comppaper128.pdf) · India | Trading activity, capitalization and volatility help explain variation in spreads. | Screen on prior turnover and test its interaction with breadth and order expiry. Require spread and depth data before estimating live capacity. |
| [Impact of the Introduction of Call Auction on Price Discovery](https://www.iima.ac.in/sites/default/files/rnpfiles/1017244242012-10-03.pdf) · NSE | The study examines the opening auction and persistence of intraday trading patterns. | Compare signals formed in the 09:15 bar and all later bars. Decisions based on the first bar become available only after it closes. |
| [Intraday Variability and Trading Volume](https://journals.sagepub.com/doi/10.1177/0972652720930586) · NSE | Volatility and trading activity concentrate near session boundaries. | Assess whether gap signals depend on the short 15:15 bar. A daily-high breakout is a stronger requirement. |
| [Do daily price extremes influence short-term investment decisions?](https://pure.jgu.edu.in/id/eprint/4805/1/%E2%80%9CDo%20daily%20price%20extremes%20influence%20short-term%20investment%20decisions.pdf) · India | The authors did not find previous extremes predictive of opening returns in their sample. | Treat a break above the prior day's high as a control. This is a different endpoint from a later pullback. |

## Useful comparisons beyond NSE hourly trading

| Research | Application and limitation |
|---|---|
| [Momentum, reversals and liquidity](https://www.sciencedirect.com/science/article/pii/S0927538X23002640) · BSE | Liquidity matters for momentum in this study. Test stronger closes and a liquidity filter. Its horizon and liquidity definitions differ from these hourly signals. |
| [Plastun et al., Price gap anomaly in the US stock market](https://ideas.repec.org/a/eee/ecofin/v52y2020ics1062940820300747.html) · US | Gap-day continuation motivates next-open, shallow and deeper retracement entries. An open-to-close gap differs from a gap between adjacent bar ranges. |
| [Moreira and Muir, Volatility-Managed Portfolios](https://www.nber.org/papers/w22208) · portfolio risk | Test lower exposure and a lagged low-volatility filter separately. These are simplified checks, not replications of inverse-variance sizing. |
| [Cederburg et al., On the performance of volatility-managed portfolios](https://ideas.repec.org/a/eee/jfinec/v138y2020i1p95-117.html) · portfolio risk | Out-of-sample performance of volatility management can disappoint. Require cost sensitivity, sufficient trades and fresh forward observations before adopting a filter. |

## Primary verification sources

The [NSE cash market trading rules](https://betanseapi.nseindia.com/static/products-services/equity-market-trading-system) describe time priority among equal-priced orders. A traded price and total volume cannot identify queue position. The [NSE reports archive](https://www.nseindia.com/all-reports) provides daily OHLC checks. The [company filing on the 1-for-4 bonus](https://nsearchives.nseindia.com/corporate/MINDTECK_07102024210249_39BSELetterIntimationofBonusIssueTradingapprovalfromtheStockExchanges.pdf) helps interpret pre-event adjustment factors. See [the five exact exchange downloads and comparisons](mindteck_check.csv) for the separate tenfold discrepancy.
