# Project Research Constraints

- The user is a retail investor who primarily invests through Alipay.
- Research only products accessible to ordinary retail investors without margin, securities lending,
  options, futures, qualified-investor status, leverage, or inverse exposure.
- Exchange-traded ETFs may be used as historical index proxies, but an executable recommendation must
  map to an ordinary index fund or ETF feeder fund available through a platform such as Alipay.
- Model unknown NAV confirmation, redemption settlement delays, holding-period redemption charges,
  subscription charges, and share-class service fees before calling a strategy executable.
- Prefer monthly or lower-frequency actions. Do not assume intraday orders, automatic execution, or
  access to an exchange brokerage account.
- Backtest optimization is allowed only inside predeclared training and validation ranges. Preserve
  walk-forward and locked out-of-sample periods, and stop for user review after two optimization rounds
  without a material, stable improvement under the active research specification.
- Do not store account identifiers, balances, holdings, screenshots, or other private financial data in
  this file.
