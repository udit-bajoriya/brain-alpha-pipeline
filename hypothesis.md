# Alpha Hypotheses & Ideas

Add your own alpha ideas or FastExpr templates below using `- [ ] ...` bullets.
The live worker checks this file automatically, converts pending `[ ]` ideas into validated Stage 1 blueprints & simulations, marks them `[x]`, and updates the pipeline summary below without overwriting your notes.

Format examples:
- `[POWER_POOL | ASI] group_rank(ts_ir({f1}, 20), country) :: Country-neutral news sentiment momentum`
- `[REGULAR | USA] Test whether 20-day news surprise divided by 60-day volatility predicts short-term reversal`

## User Ideas & Hypotheses
- [x] [POWER_POOL | ASI] group_rank(ts_decay_linear(aggregate_sentiment_total, 10), country) :: Gradual news sentiment diffusion across Asian equity markets (Hong & Stein / LLM sentiment diffusion, ASI news85 smoothed by country) *(seeded: `user_gradual_news_sentiment_diffusion_acr`, 3 sims)*
- [x] [POWER_POOL | ASI] group_neutralize(ts_ir(normalized_trend_indicator_0, 60), country) :: Cross-country gradual trend consistency captures institutional momentum spillover in ASI price_signal_dl *(seeded: `user_cross_country_gradual_trend_consiste`, 3 sims)*
- [x] [POWER_POOL | ASI] group_rank(vec_avg(consecutive_return_streak_length), subindustry) :: Behavioral return streak length captures retail overreaction and short-horizon mean reversion in Asian equities *(seeded: `user_behavioral_return_streak_length_capt`, 3 sims)*
- [x] [POWER_POOL | ASI] group_neutralize(ts_rank(actual_earnings_surprise_pct_lasty_medium, 60), sector) :: Multi-horizon post-earnings announcement drift under gradual analyst revision adjustment *(seeded: `user_multi_horizon_post_earnings_announce`, 3 sims)*
- [x] [REGULAR | USA] group_rank(ts_zscore(actual_month_short_volume, 60), subindustry) :: Relative short-volume spikes within subindustry reflect informed supply-side pessimism *(seeded: `user_relative_short_volume_spikes_within`, 2 sims)*
- [x] [REGULAR | USA] group_neutralize(rank(ts_delta(accounts_cash_and_equivalents, 60)) - rank(ts_delta(close, 60)), sector) :: Sloan (1996) cash-flow accumulation outpacing trailing equity return signals persistent fundamental quality *(seeded: `user_sloan_1996_cash_flow_accumulation_ou`, 2 sims)*
- [x] [REGULAR | USA] group_rank(ts_ir(actual_last_year_ebitda_2, 120), industry) :: Low-turnover EBITDA consistency (Starmine) captures quality premium while keeping turnover controlled *(seeded: `user_low_turnover_ebitda_consistency_star`, 2 sims)*
- [x] [REGULAR | USA] rank(group_neutralize(ts_corr(accumulation_distribution_50d, volume, 60), subindustry)) :: Volume-confirmed accumulation-distribution co-movement normalized cross-sectionally against concentrated weight *(seeded: `user_volume_confirmed_accumulation_distri`, 2 sims)*
- [x] [POWER_POOL | ASI] rank(avg_buy_topic_score) * rank(normalized_volume_indicator_6) :: [Paper: Forecasting Index Rebalancing with Private Inventories] Models the private inventory and expected returns by identifying high-conviction buying signals in high-volume contexts. *(seeded: `user_paper_forecasting_index_rebalancing`, 3 sims)*
- [x] [POWER_POOL | ASI] rank(average_overweight_mention_score) - rank(average_lower_price_target_mention) :: [Paper: Cost-aware inventory control in RFQ markets] The self-financing framework for inventory control relates to the expected value of future quoting opportunities, which can be proxied by analyst weightings and price targets. *(seeded: `user_paper_cost_aware_inventory_control_i`, 3 sims)*
- [x] [POWER_POOL | ASI] rank(vec_avg(raw_volume_indicator_0)) :: [Paper: Bounds on Trading Exposure in Event Contracts: Position Li...] High volume in binary event contracts suggests significant market influence and position limits being tested by participants. *(seeded: `user_paper_bounds_on_trading_exposure_in`, 3 sims)*
- [x] [POWER_POOL | ASI] rank(vec_avg(raw_trend_indicator_4)) :: [Paper: Bounds on Trading Exposure in Event Contracts: Position Li...] Trend indicators in event-based markets reflect the momentum of participants attempting to influence outcomes. *(seeded: `user_paper_bounds_on_trading_exposure_in`, 3 sims)*

<!-- PIPELINE:AUTO_GENERATED_START -->
## Pipeline Hypotheses, Findings & Learnings *(Auto-Updated)*
- **Queue Snapshot:** Stage 1 `QUEUED=74` | Stage 2 `QUEUED=108` | Stage 3 `QUEUED=0` | Staging Vault=`0` | Theme-Hold=`3` *(refreshed: 2026-12-08 12:09 UTC)*

### Active Blueprints & Hypotheses (Top / Recent)
| Track | Region | Family | Hypothesis | Template Expr | Completed | Best Sharpe |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `POWER_POOL` | `ASI` | `pp_ts_corr_momentum` | Rolling co-movement between fundamental/market fields ranks intra-industry decoupling. | `group_rank(ts_corr({f1}, {f2}, {d1}), {grp})` | 16/45 | 3.86 |
| `REGULAR` | `USA` | `reg_ts_regression_residual` | Orthogonal residual of signal against market/price factor isolates pure idiosyncratic alpha. | `rank(ts_regression({f1}, {f2}, {d1}, rettype=0))` | 272/321 | 3.15 |
| `POWER_POOL` | `ASI` | `pp_asi_nlp_price_divergence` | Spread between sustained ASI NLP/DL signal and trailing price change captures delayed information diffusion wi | `rank(ts_mean({f1}, {d1})) - rank(ts_delta(close, {d1}))` | 19/61 | 2.74 |
| `POWER_POOL` | `ASI` | `pp_asi_corr_volume_coupling` | Rolling co-movement between ASI sentiment/DL signals and volume detects informed institutional accumulation. | `group_neutralize(ts_corr({f1}, volume, {d1}), {grp})` | 17/33 | 2.38 |
| `REGULAR` | `USA` | `reg_regime_gated_reversion` | Regime-conditioned z-score reversion trades only during smoothed liquidity/activity expansion without stale lo | `if_else(ts_mean({f2}, 40) > ts_mean({f2}, 120), rank(ts_zscore({f1}, {` | 90/115 | 2.03 |
| `POWER_POOL` | `ASI` | `pp_asi_ai_news_surprise` | ASI Dec26 AI news & NLP sentiment z-score captures under-reacted regional earnings/news catalysts within 2 ope | `group_neutralize(ts_zscore({f1}, {d1}), {grp})` | 41/107 | 1.51 |
| `REGULAR` | `USA` | `reg_analyst_fundamental_spread` | Divergence between fundamental/analyst updates and trailing price returns captures delayed expectation reprici | `group_neutralize(rank(ts_delta({f1}, {d1})) - rank(ts_delta(close, {d1` | 1/6 | 1.41 |
| `POWER_POOL` | `ASI` | `pp_asi_ai_news_surprise` | ASI Dec26 AI news & NLP sentiment z-score captures under-reacted regional earnings/news catalysts within 2 ope | `group_neutralize(ts_zscore({f1}, {d1}), {grp})` | 79/110 | 1.20 |
| `POWER_POOL` | `ASI` | `pp_ts_rank_group_norm` | Cross-sectional group-neutralized time-series rank captures persistent asset anomalies within 2 operators. | `group_neutralize(ts_rank({f1}, {d1}), {grp})` | 11/18 | 1.09 |
| `POWER_POOL` | `ASI` | `pp_asi_quantile_tails` | Gaussian-mapped time-series quantile stabilizes skewed ASI NLP/model distributions without outlier distortion. | `group_neutralize(ts_quantile({f1}, {d1}, driver=gaussian), {grp})` | 4/5 | 1.02 |
| `POWER_POOL` | `ASI` | `pp_asi_nlp_price_divergence` | Spread between sustained ASI NLP/DL signal and trailing price change captures delayed information diffusion wi | `rank(ts_mean({f1}, {d1})) - rank(ts_delta(close, {d1}))` | 1/9 | 0.95 |
| `REGULAR` | `USA` | `reg_usa_liquidity_regime_regression` | Combines top-performing USA regression residual with smoothed liquidity expansion gating to raise 2Y stability | `if_else(ts_mean(adv20, 40) > ts_mean(adv20, 120), rank(ts_regression({` | 2/22 | 0.95 |
| `POWER_POOL` | `ASI` | `user_paper_cost_aware_inventory_control_i` | [Paper: Cost-aware inventory control in RFQ markets] The self-financing framework for inventory control relate | `rank(average_overweight_mention_score) - rank(average_lower_price_targ` | 1/3 | 0.90 |
| `POWER_POOL` | `ASI` | `pp_asi_country_relative_rank` | Country-vs-industry relative rank spread separates local macro crowding from pure Asian stock selection. | `group_rank({f1}, country) - group_rank({f1}, industry)` | 1/9 | 0.87 |
| `REGULAR` | `USA` | `reg_ts_regression_residual` | Orthogonal residual of signal against market/price factor isolates pure idiosyncratic alpha. | `rank(ts_regression({f1}, {f2}, {d1}, rettype=0))` | 10/10 | 0.75 |
| `REGULAR` | `USA` | `reg_usa_short_long_ema_crossover` | Slow-minus-fast moving average spread on analyst/sentiment/fundamental updates captures persistent drift. | `group_rank(ts_mean({f1}, {d1}) - ts_mean({f1}, {d2}), {grp})` | 4/16 | 0.71 |
| `REGULAR` | `USA` | `reg_usa_liquidity_regime_regression` | Combines top-performing USA regression residual with smoothed liquidity expansion gating to raise 2Y stability | `if_else(ts_mean(adv20, 40) > ts_mean(adv20, 120), rank(ts_regression({` | 1/6 | 0.69 |
| `POWER_POOL` | `ASI` | `user_multi_horizon_post_earnings_announce` | Multi-horizon post-earnings announcement drift under gradual analyst revision adjustment | `group_neutralize(ts_rank(actual_earnings_surprise_pct_lasty_medium, 60` | 1/3 | 0.55 |
| `POWER_POOL` | `ASI` | `pp_ts_corr_momentum` | Rolling co-movement between fundamental/market fields ranks intra-industry decoupling. | `group_rank(ts_corr({f1}, {f2}, {d1}), {grp})` | 30/30 | 0.54 |
| `REGULAR` | `USA` | `reg_group_zscore_momentum_decay` | Linearly decayed cross-sectional z-score normalized by sector/industry reduces turnover while preserving persi | `group_neutralize(ts_decay_linear(zscore({f1}), {d1}), {grp})` | 40/42 | 0.53 |
| `POWER_POOL` | `ASI` | `pp_asi_nlp_price_divergence` | Spread between sustained ASI NLP/DL signal and trailing price change captures delayed information diffusion wi | `rank(ts_mean({f1}, {d1})) - rank(ts_delta(close, {d1}))` | 9/15 | 0.47 |
| `POWER_POOL` | `ASI` | `pp_two_field_spread` | Cross-field rank spread captures relative valuation or sentiment divergence with sign-absorption invariance. | `rank({f1}) - rank({f2})` | 6/6 | 0.44 |
| `POWER_POOL` | `ASI` | `user_paper_forecasting_index_rebalancing` | [Paper: Forecasting Index Rebalancing with Private Inventories] Models the private inventory and expected retu | `rank(avg_buy_topic_score) * rank(normalized_volume_indicator_6)` | 1/3 | 0.43 |
| `POWER_POOL` | `ASI` | `pp_asi_country_relative_rank` | Country-vs-industry relative rank spread separates local macro crowding from pure Asian stock selection. | `group_rank({f1}, country) - group_rank({f1}, industry)` | 1/3 | 0.40 |
| `POWER_POOL` | `ASI` | `pp_two_field_spread` | Cross-field rank spread captures relative valuation or sentiment divergence with sign-absorption invariance. | `rank({f1}) - rank({f2})` | 2/6 | 0.36 |
| `POWER_POOL` | `ASI` | `pp_asi_ai_news_surprise` | ASI Dec26 AI news & NLP sentiment z-score captures under-reacted regional earnings/news catalysts within 2 ope | `group_neutralize(ts_zscore({f1}, {d1}), {grp})` | 1/9 | 0.22 |
| `REGULAR` | `USA` | `reg_usa_beta_neutral_return_ratio` | Rolling slope of stock returns against fundamental/analyst/sentiment factor isolates sensitivity to thematic r | `rank(ts_regression(returns, {f1}, {d1}, rettype=2))` | 1/2 | 0.17 |
| `POWER_POOL` | `ASI` | `pp_ts_rank_group_norm` | Cross-sectional group-neutralized time-series rank captures persistent asset anomalies within 2 operators. | `group_neutralize(ts_rank({f1}, {d1}), {grp})` | 20/26 | 0.15 |
| `REGULAR` | `USA` | `reg_ts_regression_residual` | Orthogonal residual of signal against market/price factor isolates pure idiosyncratic alpha. | `rank(ts_regression({f1}, {f2}, {d1}, rettype=0))` | 1/2 | 0.12 |
| `POWER_POOL` | `ASI` | `pp_asi_signal_to_noise_ir` | Rolling signal-to-noise ratio of ASI behavioral/insider/DL factors ranks high-conviction cross-sectional anoma | `group_rank(ts_ir({f1}, {d1}), {grp})` | 1/4 | 0.11 |

### Ollama Stage 3 Critic Learnings
| Track | Failures | Strategy | Child Repair | Parent -> Child (Sharpe / TO) | Reward |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `REGULAR` | `HIGH_TURNOVER+LOW_FITNESS` | `decay_or_neut_tune` | `ts_decay_linear(-ts_zscore(returns, 75), 10)` | 1.66->pending / 1.45->— | pending |
| `REGULAR` | `HIGH_TURNOVER+LOW_FITNESS` | `window_extend` | `-ts_zscore(returns, 120)` | 1.66->pending / 1.45->— | pending |
| `REGULAR` | `HIGH_TURNOVER+LOW_FITNESS+LOW_SHARPE` | `rank_winsorize` | `rank(-ts_zscore(returns, 60))` | 1.48->pending / 1.45->— | pending |
| `REGULAR` | `HIGH_TURNOVER+LOW_FITNESS+LOW_SHARPE` | `ts_decay_wrap` | `ts_decay_linear(-ts_zscore(returns, 60), 10)` | 1.48->pending / 1.45->— | pending |
| `REGULAR` | `HIGH_TURNOVER+LOW_2Y_SHARPE+LOW_FITNESS` | `ts_decay_wrap` | `ts_decay_linear(rank(ts_regression(close, vwap, 120, rettype=0)),` | 1.88->pending / 0.82->— | pending |
| `REGULAR` | `HIGH_TURNOVER+LOW_2Y_SHARPE+LOW_FITNESS` | `ts_decay_wrap` | `ts_decay_linear(-rank(ts_regression(close, vwap, 126, rettype=0))` | 1.88->pending / 1.31->— | pending |
| `REGULAR` | `HIGH_TURNOVER+LOW_2Y_SHARPE+LOW_FITNESS` | `window_extend` | `-rank(ts_regression(close, vwap, 126, rettype=0))` | 1.88->pending / 1.31->— | pending |
| `REGULAR` | `HIGH_TURNOVER+LOW_FITNESS` | `ts_decay_wrap` | `ts_decay_linear(-ts_zscore(returns, 20), 10)` | 1.80->pending / 0.85->— | pending |
| `REGULAR` | `HIGH_TURNOVER+LOW_FITNESS` | `window_extend` | `-ts_zscore(returns, 20)` | 1.80->pending / 0.85->— | pending |
| `REGULAR` | `HIGH_TURNOVER+LOW_FITNESS` | `ts_decay_wrap` | `ts_decay_linear(-ts_zscore(returns, 45), 15)` | 1.84->pending / 0.82->— | pending |

### Recently Mined Research Papers
| Source | Date | Title | Seeds |
| :--- | :--- | :--- | :---: |
| `arxiv` | 2026-12-05 | [Context Trading in the G20 Context](http://arxiv.org/abs/2612.08823v1) | 0 |
| `arxiv` | 2026-12-06 | [One Order, One Vote: How GRPO's Reward Normalization Reweights an Execution Desk, Measured](http://arxiv.org/abs/2612.09851v1) | 0 |
| `arxiv` | 2026-12-07 | [Bounds on Trading Exposure in Event Contracts: Position Limits, Accountability Levels, and](http://arxiv.org/abs/2612.10349v1) | 2 |
| `arxiv` | 2026-12-07 | [Cost-aware inventory control in RFQ markets](http://arxiv.org/abs/2612.10372v1) | 1 |
| `arxiv` | 2026-12-07 | [Forecasting Index Rebalancing with Private Inventories](http://arxiv.org/abs/2612.11507v1) | 1 |
| `arxiv` | 2026-12-07 | [Common shock multivariate Hawkes processes and multiscale statistical calibration](http://arxiv.org/abs/2612.11615v1) | 0 |

### Staging Vault Candidates
_No alphas promoted to Staging Vault yet._

### Theme-Hold Alphas (Ready for Future Themes)
| Alpha ID | Region | Track | Sharpe | Fitness | Turnover | Expression |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **N1L5nW8X** | `USA` | `REGULAR` | 1.91 | 0.81 | 0.70 | `-if_else(ts_zscore(returns, 8), rank(ts_zscore(returns, 45)), 0)` |
| **KPvwxr3x** | `USA` | `REGULAR` | 2.65 | 1.03 | 0.49 | `-rank(ts_regression(close, vwap, 120, rettype=0))` |
| **wp3JXxP6** | `USA` | `REGULAR` | 2.76 | 0.99 | 0.59 | `-rank(ts_regression(close, vwap, 120, rettype=0))` |
<!-- PIPELINE:AUTO_GENERATED_END -->
