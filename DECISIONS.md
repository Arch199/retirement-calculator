# User Decisions Log

> **Rule:** This file contains **only** explicit decisions made by the user. Do not record unprompted agent assumptions, guesses, or internal implementation details here.

## 2026-12-13

### Workflow & Code Quality
- Do rewrite work on a new branch rather than directly on `main`.
- Maintain `DECISIONS.md` containing only explicit user decisions, and document this requirement in `AGENTS.md`.
- Perform a full rewrite with clean, readable, strongly typed Python models instead of untyped dictionaries and stringly typed state.

### Timeline & Phases
- Keep a single global retirement year shared by everyone in the plan.
- Simulate `start_year` as the first active year (not a skipped/free year) through `end_year` inclusive.

### Cash-Flow Timing & Withdrawals
- Pre-retirement contributions arrive at the end of each year and begin earning returns in the following year.
- Post-retirement withdrawals occur monthly.
- Withdrawals are balanced (pro-rata) across accounts.

### Accounts & Capital Gains Tax
- Model all accounts as taxable brokerage accounts with tracked cost basis (no separate tax-deferred or tax-free account wrappers).
- Model capital gains tax separately from ordinary income tax on withdrawals, taxing only the realized gain portion (not principal).
- Gross up withdrawals for capital gains tax so net cash received matches after-tax spending needs.

### Tax Regimes & Inflation
- Use one global inflation rate across the plan and assume all tax brackets, allowances, and deductions are inflation-indexed.
- **US Federal 2026 preset:** Single filer only (skip Married Filing Jointly), including the 2026 standard deduction ($16,100), ordinary income tax brackets, and long-term capital gains brackets (0% / 15% / 20%).
- **Hong Kong Salaries Tax 2025/26 preset:** Include the HKD 132,000 basic allowance, progressive brackets (2%–17%) capped by the two-tiered standard rate (15% up to HKD 5,000,000; 16% above), and 0% capital gains tax on withdrawals.

### Multi-Person & Household Modeling
- Specify spending expenses per person (separate pre-retirement and post-retirement amounts).
- Use pooled household cash flow with per-person account tax ownership:
  - Pre-retirement household deficits draw from the portfolio.
  - In retirement, each person covers their own post-retirement expenses from their own accounts (using their own tax regime), spilling over to other people's accounts only if their own accounts run out.

### Rates, Display Units & Metrics
- All rate inputs in the UI (inflation, income growth, investment returns) are consistently nominal rates.
- Projected outputs default to today's (real, inflation-adjusted) dollars, with a toggle to view nominal (future) dollars.
- Define "Minimum required" as the minimum portfolio needed at retirement (in today's dollars by default, or nominal dollars when toggled) to survive through `end_year`.
- Flag depletion ("runs out") only when the portfolio cannot fully cover a required withdrawal or deficit (not merely for starting at zero or ending at exact zero).

### Sequence-of-Returns Risk (Monte Carlo)
- Support toggleable Monte Carlo simulation while keeping the deterministic calculation mode available (no separate "crash at retirement" stress test).
- In Monte Carlo mode, provide a slider for the target minimum probability of success (`x%`), and use that threshold when calculating the minimum required portfolio at retirement and the earliest safe retirement year.

### Plan Persistence
- Use a clean typed v2 JSON schema with a one-way migration loader so older v1 JSON plan files remain loadable.

## 2026-12-14

### Dividends
- Keep expected return as a single total-return rate (including reinvested dividends, net of any dividend tax/withholding drag) rather than adding a separate dividend yield field.

### Post-Retirement Withdrawal Strategy
- Add a toggle/selector for post-retirement withdrawal allocation across people (`Per-person` vs. `Tax-optimal`), making it explicit in the UI that this setting applies **only** to post-retirement withdrawals (not pre-retirement accumulation).

### Return Rate Mean Convention
- Treat expected return inputs as the **geometric mean (CAGR)** rather than the arithmetic mean, so deterministic compounding and Monte Carlo median growth use the same convention.

### UI Clarity
- Add a tooltip explaining the `Cost basis` field on accounts.

### Saved Plan Configuration
- Store all assumptions, toggles, and figures that affect calculation results in the saved JSON plan configuration.

### Maximum Sustainable Post-Retirement Expenses Graph
- Plot the maximum sustainable annual combined household post-retirement spending (sum across all people per year) on the Y-axis versus retirement year on the X-axis, displayed in start-year (real) dollars by default and retirement-year nominal dollars when toggled to Nominal.
- Under the `Per-person` withdrawal strategy with multiple people, allocate candidate total post-retirement spending proportionally to each person's configured post-retirement expense, falling back to an equal split across people if all configured post-retirement expenses are zero.
- In Monte Carlo mode, solve for the maximum annual post-retirement spending meeting the target success rate slider, with the deterministic curve overlaid as a dashed baseline.
- Compute across `start_year` through `end_year` inclusive and provide a retirement-year range slider above the chart so users can zoom into any window.
