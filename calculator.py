from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import models
import taxes


_EPS = 1e-9
_DUST_EPS = 1e-12


@dataclass
class _AccountState:
    id: str
    label: str
    balance_usd: float
    cost_basis_usd: float
    return_rate_pre_retirement: float
    return_rate_post_retirement: float
    contribution_percent: float


@dataclass
class _PersonState:
    person: models.Person
    label: str
    accounts: list[_AccountState]
    ytd_realized_gains_usd: float = 0.0

    @property
    def total_balance_usd(self) -> float:
        return sum(account.balance_usd for account in self.accounts)


def _unique_person_labels(people: tuple[models.Person, ...]) -> list[str]:
    used: set[str] = set()
    labels: list[str] = []
    for index, person in enumerate(people):
        base = person.name.strip() or f"Person {index + 1}"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base} ({suffix})"
            suffix += 1
        used.add(candidate)
        labels.append(candidate)
    return labels


def _unique_account_labels(people: tuple[models.Person, ...], person_labels: list[str]) -> dict[str, str]:
    name_counts: dict[str, int] = {}
    for person in people:
        for account in person.accounts:
            base = account.name.strip() or "Account"
            name_counts[base] = name_counts.get(base, 0) + 1

    used: set[str] = set()
    labels_by_id: dict[str, str] = {}
    for person_label, person in zip(person_labels, people):
        for account in person.accounts:
            base = account.name.strip() or "Account"
            candidate = base if name_counts.get(base, 0) <= 1 else f"{base} ({person_label})"
            if candidate in used:
                suffix = 2
                while f"{candidate} #{suffix}" in used:
                    suffix += 1
                candidate = f"{candidate} #{suffix}"
            used.add(candidate)
            labels_by_id[account.id] = candidate
    return labels_by_id


def _initialize_person_states(plan: models.RetirementPlan) -> list[_PersonState]:
    person_labels = _unique_person_labels(plan.people)
    account_labels = _unique_account_labels(plan.people, person_labels)
    states: list[_PersonState] = []
    for person_label, person in zip(person_labels, plan.people):
        accounts = [
            _AccountState(
                id=account.id,
                label=account_labels[account.id],
                balance_usd=models.currency_to_usd(account.balance, account.currency, plan.currencies),
                cost_basis_usd=models.currency_to_usd(account.cost_basis, account.currency, plan.currencies),
                return_rate_pre_retirement=account.return_rate_pre_retirement,
                return_rate_post_retirement=account.return_rate_post_retirement,
                contribution_percent=account.contribution_percent,
            )
            for account in person.accounts
        ]
        states.append(_PersonState(person=person, label=person_label, accounts=accounts))
    return states


def _withdraw_from_person(
    person_state: _PersonState,
    target_net_usd: float,
    schedule: tuple[tuple[float | None, float], ...],
) -> tuple[float, float, float]:
    """
    Withdraw pro-rata across a person's accounts to fund `target_net_usd` after
    capital gains tax. Returns (gross_withdrawal_usd, cg_tax_usd, unmet_net_usd).
    """
    if target_net_usd <= _DUST_EPS:
        return 0.0, 0.0, 0.0

    total_bal = person_state.total_balance_usd
    if total_bal <= _DUST_EPS:
        return 0.0, 0.0, target_net_usd

    total_basis = sum(acc.cost_basis_usd for acc in person_state.accounts)
    gain_ratio = max(0.0, total_bal - total_basis) / total_bal

    req_gross, req_tax = taxes.solve_gross_withdrawal_for_net_need(
        net_need_usd=target_net_usd,
        gain_ratio=gain_ratio,
        ytd_realized_gains_usd=person_state.ytd_realized_gains_usd,
        schedule=schedule,
    )

    if req_gross <= total_bal:
        fraction = req_gross / total_bal
        actual_gross = req_gross
        actual_tax = req_tax
        unmet_net = 0.0
        person_state.ytd_realized_gains_usd += req_gross * gain_ratio
    else:
        fraction = 1.0
        actual_gross = total_bal
        realized_gain = actual_gross * gain_ratio
        actual_tax = taxes.incremental_capital_gains_tax(
            realized_gain_usd=realized_gain,
            ytd_realized_gains_usd=person_state.ytd_realized_gains_usd,
            schedule=schedule,
        )
        actual_net = actual_gross - actual_tax
        unmet_net = max(0.0, target_net_usd - actual_net)
        person_state.ytd_realized_gains_usd += realized_gain

    if fraction >= 1.0 - _DUST_EPS:
        for acc in person_state.accounts:
            acc.balance_usd = 0.0
            acc.cost_basis_usd = 0.0
    else:
        remaining_fraction = 1.0 - fraction
        for acc in person_state.accounts:
            acc.balance_usd *= remaining_fraction
            acc.cost_basis_usd *= remaining_fraction
            if acc.balance_usd < _DUST_EPS:
                acc.balance_usd = 0.0
                acc.cost_basis_usd = 0.0

    return actual_gross, actual_tax, unmet_net


def _withdraw_with_spillover(
    person_states: list[_PersonState],
    needs_by_person_id: Mapping[str, float],
    ordinary_income_by_person_id: Mapping[str, float],
    rates: Mapping[str, float],
    inflation_factor: float,
) -> tuple[float, float, float]:
    """
    Pass 1: Each person draws from their own accounts under their own tax rules.
    Pass 2: Any unmet net need spills over pro-rata to other people with remaining balances.
    """
    schedules = {
        p_state.person.id: taxes.effective_capital_gains_schedule_usd(
            ordinary_income_usd=ordinary_income_by_person_id.get(p_state.person.id, 0.0),
            regime_id=p_state.person.tax_regime,
            rates=rates,
            inflation_factor=inflation_factor,
        )
        for p_state in person_states
    }

    total_gross = 0.0
    total_cg_tax = 0.0
    total_unmet = 0.0

    for p_state in person_states:
        need = needs_by_person_id.get(p_state.person.id, 0.0)
        if need <= _DUST_EPS:
            continue
        gross, cg_tax, unmet = _withdraw_from_person(p_state, need, schedules[p_state.person.id])
        total_gross += gross
        total_cg_tax += cg_tax
        total_unmet += unmet

    while total_unmet > _DUST_EPS:
        remaining_balances = [(p_state, p_state.total_balance_usd) for p_state in person_states]
        total_remaining = sum(bal for _, bal in remaining_balances)
        if total_remaining <= _DUST_EPS:
            break
        need_to_cover = total_unmet
        total_unmet = 0.0
        for p_state, bal in remaining_balances:
            if bal <= _DUST_EPS:
                continue
            share = bal / total_remaining
            gross, cg_tax, unmet = _withdraw_from_person(
                p_state,
                need_to_cover * share,
                schedules[p_state.person.id],
            )
            total_gross += gross
            total_cg_tax += cg_tax
            total_unmet += unmet

    return total_gross, total_cg_tax, total_unmet


def _active_bracket_info(
    balance_usd: float,
    basis_usd: float,
    ytd_gains_usd: float,
    schedule: tuple[tuple[float | None, float], ...],
) -> tuple[float, float]:
    """Return (effective_tax_rate_on_gross, max_net_in_current_bracket) for a positive balance."""
    gain_ratio = max(0.0, balance_usd - basis_usd) / balance_usd
    if gain_ratio <= _DUST_EPS:
        return 0.0, balance_usd

    for upper_g, rate in schedule:
        if upper_g is None or ytd_gains_usd < float(upper_g) - _DUST_EPS:
            eff_rate = gain_ratio * float(rate)
            if upper_g is None:
                return eff_rate, float("inf")
            avail_gain = max(0.0, float(upper_g) - ytd_gains_usd)
            max_gross = avail_gain / gain_ratio
            max_net = max_gross * (1.0 - eff_rate)
            return eff_rate, max_net

    last_rate = float(schedule[-1][1])
    return gain_ratio * last_rate, float("inf")


def _withdraw_tax_optimal(
    person_states: list[_PersonState],
    total_need_usd: float,
    rates: Mapping[str, float],
    inflation_factor: float,
) -> tuple[float, float, float]:
    """
    Post-retirement tax-optimal shared household withdrawal order:
      Tier 1: Fill expiring 0% capital-gains brackets (e.g., US standard deduction + 0% LTCG room).
      Tier 2: Draw from permanent 0%-CGT accounts (e.g., Hong Kong) or zero-gain accounts.
      Tier 3: Draw from remaining accounts in ascending order of effective marginal CGT rate.
    """
    if total_need_usd <= _DUST_EPS:
        return 0.0, 0.0, 0.0

    schedules = {
        p_state.person.id: taxes.effective_capital_gains_schedule_usd(
            ordinary_income_usd=0.0,
            regime_id=p_state.person.tax_regime,
            rates=rates,
            inflation_factor=inflation_factor,
        )
        for p_state in person_states
    }

    if len(person_states) == 1:
        p_state = person_states[0]
        return _withdraw_from_person(p_state, total_need_usd, schedules[p_state.person.id])

    unmet = total_need_usd
    total_gross = 0.0
    total_cg_tax = 0.0

    # Tier 1: Harvest expiring 0% capital-gains brackets first.
    tier1_caps: list[tuple[_PersonState, float]] = []
    for p_state in person_states:
        bal = p_state.total_balance_usd
        if bal <= _DUST_EPS:
            continue
        sched = schedules[p_state.person.id]
        if sched[0][1] != 0.0 or sched[0][0] is None:
            continue
        basis = sum(acc.cost_basis_usd for acc in p_state.accounts)
        gain_ratio = max(0.0, bal - basis) / bal
        if gain_ratio <= _DUST_EPS:
            continue
        avail_gain = float(sched[0][0]) - p_state.ytd_realized_gains_usd
        if avail_gain <= _DUST_EPS:
            continue
        cap = min(bal, avail_gain / gain_ratio)
        if cap > _DUST_EPS:
            tier1_caps.append((p_state, cap))

    if tier1_caps and unmet > _DUST_EPS:
        sum_cap = sum(cap for _, cap in tier1_caps)
        need_for_t1 = unmet
        covered_t1 = 0.0
        for p_state, cap in tier1_caps:
            alloc = cap if sum_cap <= need_for_t1 + _DUST_EPS else need_for_t1 * (cap / sum_cap)
            gross, cg_tax, left = _withdraw_from_person(p_state, alloc, schedules[p_state.person.id])
            total_gross += gross
            total_cg_tax += cg_tax
            covered_t1 += max(0.0, alloc - left)
        unmet = max(0.0, unmet - covered_t1)

    # Tier 2: Draw from permanent 0% CGT regimes or zero-gain accounts.
    if unmet > _DUST_EPS:
        tier2_bals: list[tuple[_PersonState, float]] = []
        for p_state in person_states:
            bal = p_state.total_balance_usd
            if bal <= _DUST_EPS:
                continue
            sched = schedules[p_state.person.id]
            basis = sum(acc.cost_basis_usd for acc in p_state.accounts)
            gain_ratio = max(0.0, bal - basis) / bal
            if sched == ((None, 0.0),) or gain_ratio <= _DUST_EPS:
                tier2_bals.append((p_state, bal))

        if tier2_bals:
            sum_bal = sum(bal for _, bal in tier2_bals)
            need_for_t2 = unmet
            covered_t2 = 0.0
            for p_state, bal in tier2_bals:
                alloc = bal if sum_bal <= need_for_t2 + _DUST_EPS else need_for_t2 * (bal / sum_bal)
                gross, cg_tax, left = _withdraw_from_person(p_state, alloc, schedules[p_state.person.id])
                total_gross += gross
                total_cg_tax += cg_tax
                covered_t2 += max(0.0, alloc - left)
            unmet = max(0.0, unmet - covered_t2)

    # Tier 3: Draw from remaining accounts in ascending order of effective marginal CGT rate.
    while unmet > _DUST_EPS:
        candidates: list[tuple[_PersonState, float, float, float]] = []
        for p_state in person_states:
            bal = p_state.total_balance_usd
            if bal <= _DUST_EPS:
                continue
            basis = sum(acc.cost_basis_usd for acc in p_state.accounts)
            eff_rate, max_net = _active_bracket_info(
                bal, basis, p_state.ytd_realized_gains_usd, schedules[p_state.person.id]
            )
            candidates.append((p_state, bal, eff_rate, max_net))

        if not candidates:
            break

        min_eff = min(c[2] for c in candidates)
        chosen = [c for c in candidates if c[2] <= min_eff + 1e-9]
        chosen_bal_sum = sum(c[1] for c in chosen)
        need_now = unmet
        covered_now = 0.0

        for p_state, bal, _eff_rate, max_net in chosen:
            alloc = min(need_now * (bal / chosen_bal_sum), max_net)
            if alloc <= _DUST_EPS:
                continue
            gross, cg_tax, left = _withdraw_from_person(p_state, alloc, schedules[p_state.person.id])
            total_gross += gross
            total_cg_tax += cg_tax
            covered_now += max(0.0, alloc - left)

        if covered_now <= _DUST_EPS:
            break
        unmet = max(0.0, unmet - covered_now)

    return total_gross, total_cg_tax, unmet


def _step_accumulation_year(
    person_states: list[_PersonState],
    rates: Mapping[str, float],
    year_index: int,
    inflation_rate: float,
) -> tuple[float, float, float, float, float, float, float]:
    """
    Simulate one accumulation year:
      1. Existing balances earn full-year pre-retirement return.
      2. Salaries, ordinary income taxes, and pre-retirement expenses settle at year-end.
      3. Household surpluses and deficits pool; net surplus is contributed, net deficit is withdrawn.
    Returns USD totals: (gross_income, expenses, contributions, gross_withdrawal, income_tax, cg_tax, shortfall).
    """
    inflation_factor = (1.0 + inflation_rate) ** year_index

    for p_state in person_states:
        p_state.ytd_realized_gains_usd = 0.0
        for acc in p_state.accounts:
            acc.balance_usd *= 1.0 + acc.return_rate_pre_retirement

    total_income = 0.0
    total_expense = 0.0
    total_income_tax = 0.0
    ordinary_income_by_id: dict[str, float] = {}
    net_cash_by_id: dict[str, float] = {}

    for p_state in person_states:
        person = p_state.person
        income_usd = models.currency_to_usd(person.base_income, person.base_income_currency, rates) * (
            (1.0 + person.income_growth) ** year_index
        )
        expense_usd = (
            models.currency_to_usd(person.annual_expense_pre_retirement, person.annual_expense_currency, rates)
            * inflation_factor
        )
        inc_tax_usd = taxes.calculate_ordinary_income_tax(
            gross_ordinary_usd=income_usd,
            regime_id=person.tax_regime,
            rates=rates,
            inflation_factor=inflation_factor,
        )
        ordinary_income_by_id[person.id] = income_usd
        net_cash_by_id[person.id] = income_usd - inc_tax_usd - expense_usd
        total_income += income_usd
        total_expense += expense_usd
        total_income_tax += inc_tax_usd

    total_surplus = sum(max(0.0, cash) for cash in net_cash_by_id.values())
    total_deficit = sum(max(0.0, -cash) for cash in net_cash_by_id.values())

    contributions = 0.0
    gross_withdrawal = 0.0
    cg_tax = 0.0
    shortfall = 0.0

    if total_surplus >= total_deficit:
        if total_surplus > _DUST_EPS:
            scale = (total_surplus - total_deficit) / total_surplus
            for p_state in person_states:
                cash = net_cash_by_id[p_state.person.id]
                if cash <= _DUST_EPS or not p_state.accounts:
                    continue
                deposit = cash * scale
                for acc in p_state.accounts:
                    alloc = deposit * acc.contribution_percent
                    acc.balance_usd += alloc
                    acc.cost_basis_usd += alloc
                contributions += deposit
    else:
        remaining_deficit = total_deficit - total_surplus
        deficit_scale = remaining_deficit / total_deficit if total_deficit > _DUST_EPS else 0.0
        needs_by_id = {
            pid: (-cash) * deficit_scale
            for pid, cash in net_cash_by_id.items()
            if cash < -_DUST_EPS
        }
        gross_withdrawal, cg_tax, shortfall = _withdraw_with_spillover(
            person_states=person_states,
            needs_by_person_id=needs_by_id,
            ordinary_income_by_person_id=ordinary_income_by_id,
            rates=rates,
            inflation_factor=inflation_factor,
        )

    return total_income, total_expense, contributions, gross_withdrawal, total_income_tax, cg_tax, shortfall


def _step_retirement_year(
    person_states: list[_PersonState],
    rates: Mapping[str, float],
    year_index: int,
    inflation_rate: float,
    strategy: models.RetirementWithdrawalStrategy = models.RetirementWithdrawalStrategy.PER_PERSON,
    annual_expenses_real_usd: Sequence[float] | None = None,
    monthly_growth_override: Sequence[Sequence[Sequence[float]]] | None = None,
) -> tuple[float, float, float, float, float, float, float]:
    """
    Simulate one retirement year over 12 monthly steps:
      - At the start of each month, withdraw 1/12 of annual spending need using the configured
        post-retirement withdrawal strategy (`PER_PERSON` or `TAX_OPTIMAL`).
      - Remaining balances compound at monthly nominal post-retirement rates.
    Returns USD totals: (0.0, expenses, 0.0, gross_withdrawal, 0.0, cg_tax, shortfall).
    """
    inflation_factor = (1.0 + inflation_rate) ** year_index

    monthly_need_by_id: dict[str, float] = {}
    ordinary_zero_by_id: dict[str, float] = {}
    total_expense = 0.0

    for p_idx, p_state in enumerate(person_states):
        p_state.ytd_realized_gains_usd = 0.0
        person = p_state.person
        base_exp_usd = (
            float(annual_expenses_real_usd[p_idx])
            if annual_expenses_real_usd is not None
            else models.currency_to_usd(person.annual_expense_post_retirement, person.annual_expense_currency, rates)
        )
        exp_usd = base_exp_usd * inflation_factor
        monthly_need_by_id[person.id] = exp_usd / 12.0
        ordinary_zero_by_id[person.id] = 0.0
        total_expense += exp_usd

    total_monthly_need = total_expense / 12.0

    if monthly_growth_override is None:
        monthly_factors = {
            acc.id: (1.0 + acc.return_rate_post_retirement) ** (1.0 / 12.0)
            for p_state in person_states
            for acc in p_state.accounts
        }
    else:
        monthly_factors = {}

    total_gross_withdrawal = 0.0
    total_cg_tax = 0.0
    total_shortfall = 0.0

    for month in range(12):
        if strategy is models.RetirementWithdrawalStrategy.TAX_OPTIMAL:
            gross, cg_tax, unmet = _withdraw_tax_optimal(
                person_states=person_states,
                total_need_usd=total_monthly_need,
                rates=rates,
                inflation_factor=inflation_factor,
            )
        else:
            gross, cg_tax, unmet = _withdraw_with_spillover(
                person_states=person_states,
                needs_by_person_id=monthly_need_by_id,
                ordinary_income_by_person_id=ordinary_zero_by_id,
                rates=rates,
                inflation_factor=inflation_factor,
            )
        total_gross_withdrawal += gross
        total_cg_tax += cg_tax
        total_shortfall += unmet

        for p_idx, p_state in enumerate(person_states):
            for a_idx, acc in enumerate(p_state.accounts):
                if acc.balance_usd > 0.0:
                    factor = (
                        float(monthly_growth_override[p_idx][a_idx][month])
                        if monthly_growth_override is not None
                        else monthly_factors[acc.id]
                    )
                    acc.balance_usd *= factor

    return 0.0, total_expense, 0.0, total_gross_withdrawal, 0.0, total_cg_tax, total_shortfall


def project_retirement(plan: models.RetirementPlan) -> models.ProjectionResult:
    errors = models.validate_plan(plan)
    if errors:
        raise ValueError(" ".join(errors))

    assumptions = plan.assumptions
    rates = plan.currencies
    display_currency = plan.display_currency
    person_states = _initialize_person_states(plan)

    yearly_results: list[models.YearlyResult] = []
    year_runs_out: int | None = None

    num_years = assumptions.end_year - assumptions.start_year + 1
    for year_index in range(num_years):
        year = assumptions.start_year + year_index
        is_retired = year >= assumptions.retirement_year
        phase = models.Phase.RETIREMENT if is_retired else models.Phase.ACCUMULATION

        if is_retired:
            gross_inc, exp, contrib, gross_wd, inc_tax, cg_tax, shortfall = _step_retirement_year(
                person_states=person_states,
                rates=rates,
                year_index=year_index,
                inflation_rate=assumptions.inflation_rate,
                strategy=plan.retirement_withdrawal_strategy,
            )
        else:
            gross_inc, exp, contrib, gross_wd, inc_tax, cg_tax, shortfall = _step_accumulation_year(
                person_states=person_states,
                rates=rates,
                year_index=year_index,
                inflation_rate=assumptions.inflation_rate,
            )

        if year_runs_out is None and shortfall > _EPS:
            year_runs_out = year

        total_portfolio_usd = sum(p_state.total_balance_usd for p_state in person_states)
        balances_by_person = {
            p_state.label: models.usd_to_currency(p_state.total_balance_usd, display_currency, rates)
            for p_state in person_states
        }
        balances_by_account = {
            acc.label: models.usd_to_currency(acc.balance_usd, display_currency, rates)
            for p_state in person_states
            for acc in p_state.accounts
        }

        yearly_results.append(
            models.YearlyResult(
                year=year,
                phase=phase,
                portfolio=models.usd_to_currency(total_portfolio_usd, display_currency, rates),
                gross_income=models.usd_to_currency(gross_inc, display_currency, rates),
                expenses=models.usd_to_currency(exp, display_currency, rates),
                contributions=models.usd_to_currency(contrib, display_currency, rates),
                gross_withdrawal=models.usd_to_currency(gross_wd, display_currency, rates),
                income_tax=models.usd_to_currency(inc_tax, display_currency, rates),
                capital_gains_tax=models.usd_to_currency(cg_tax, display_currency, rates),
                total_tax=models.usd_to_currency(inc_tax + cg_tax, display_currency, rates),
                shortfall=models.usd_to_currency(shortfall, display_currency, rates),
                balances_by_person=balances_by_person,
                balances_by_account=balances_by_account,
            )
        )

    return models.ProjectionResult(
        display_currency=display_currency,
        start_year=assumptions.start_year,
        inflation_rate=assumptions.inflation_rate,
        yearly_results=tuple(yearly_results),
        year_money_runs_out=year_runs_out,
    )


def account_summary(plan: models.RetirementPlan) -> list[models.AccountSummaryRow]:
    errors = models.validate_plan(plan)
    if errors:
        raise ValueError(" ".join(errors))

    rates = plan.currencies
    display_currency = plan.display_currency
    rows: list[models.AccountSummaryRow] = []

    for person in plan.people:
        for account in person.accounts:
            bal_usd = models.currency_to_usd(account.balance, account.currency, rates)
            basis_usd = models.currency_to_usd(account.cost_basis, account.currency, rates)
            bal_display = models.usd_to_currency(bal_usd, display_currency, rates)
            gain_display = models.usd_to_currency(bal_usd - basis_usd, display_currency, rates)
            rows.append(
                models.AccountSummaryRow(
                    person_id=person.id,
                    account_id=account.id,
                    person_name=person.name,
                    account_name=account.name,
                    native_balance=account.balance,
                    native_cost_basis=account.cost_basis,
                    currency=account.currency,
                    balance_display=bal_display,
                    unrealized_gain_display=gain_display,
                    return_rate_pre_retirement=account.return_rate_pre_retirement,
                    return_rate_post_retirement=account.return_rate_post_retirement,
                    volatility_pre_retirement=account.volatility_pre_retirement,
                    volatility_post_retirement=account.volatility_post_retirement,
                    contribution_percent=account.contribution_percent,
                )
            )
    return rows


def retirement_entry_template(
    plan: models.RetirementPlan,
) -> list[tuple[int, int, float, float]]:
    """
    Simulate accumulation years up to retirement_year and return per-account
    (person_index, account_index, portfolio_weight, basis_to_balance_ratio)
    entering retirement. Used by both deterministic and Monte Carlo solvers.
    """
    assumptions = plan.assumptions
    rates = plan.currencies
    states = _initialize_person_states(plan)

    pre_ret_years = assumptions.retirement_year - assumptions.start_year
    for year_index in range(pre_ret_years):
        _step_accumulation_year(
            person_states=states,
            rates=rates,
            year_index=year_index,
            inflation_rate=assumptions.inflation_rate,
        )

    total_bal = sum(p_state.total_balance_usd for p_state in states)
    entries: list[tuple[int, int, float, float]] = []

    if total_bal > _DUST_EPS:
        for p_idx, p_state in enumerate(states):
            for a_idx, acc in enumerate(p_state.accounts):
                weight = acc.balance_usd / total_bal
                basis_ratio = (acc.cost_basis_usd / acc.balance_usd) if acc.balance_usd > _DUST_EPS else 1.0
                entries.append((p_idx, a_idx, weight, basis_ratio))
        return entries

    # Fallback if portfolio entering retirement is 0: distribute across existing accounts.
    all_accounts = [
        (p_idx, a_idx, acc.contribution_percent)
        for p_idx, p_state in enumerate(states)
        for a_idx, acc in enumerate(p_state.accounts)
    ]
    if not all_accounts:
        return []
    total_contrib_weight = sum(w for _, _, w in all_accounts)
    if total_contrib_weight > _DUST_EPS:
        return [(p_idx, a_idx, w / total_contrib_weight, 1.0) for p_idx, a_idx, w in all_accounts]
    equal_weight = 1.0 / len(all_accounts)
    return [(p_idx, a_idx, equal_weight, 1.0) for p_idx, a_idx, _ in all_accounts]


def _total_nominal_retirement_expenses_usd(plan: models.RetirementPlan) -> float:
    assumptions = plan.assumptions
    rates = plan.currencies
    ret_start_idx = assumptions.retirement_year - assumptions.start_year
    end_idx = assumptions.end_year - assumptions.start_year
    total = 0.0
    for year_index in range(ret_start_idx, end_idx + 1):
        inflation_factor = (1.0 + assumptions.inflation_rate) ** year_index
        for person in plan.people:
            total += (
                models.currency_to_usd(person.annual_expense_post_retirement, person.annual_expense_currency, rates)
                * inflation_factor
            )
    return total


def minimum_required_portfolio_at_retirement(
    plan: models.RetirementPlan,
    display_units: models.DisplayUnits | None = None,
) -> float | None:
    """
    Solve for the minimum portfolio balance entering `retirement_year` required to
    fund all post-retirement expenses and taxes through `end_year` without shortfall.
    """
    errors = models.validate_plan(plan)
    if errors:
        raise ValueError(" ".join(errors))

    units = plan.display_units if display_units is None else display_units
    total_post_ret_expenses = _total_nominal_retirement_expenses_usd(plan)
    if total_post_ret_expenses <= _DUST_EPS:
        return 0.0

    template = retirement_entry_template(plan)
    if not template:
        return None

    assumptions = plan.assumptions
    rates = plan.currencies
    ret_start_idx = assumptions.retirement_year - assumptions.start_year
    end_idx = assumptions.end_year - assumptions.start_year

    def survives(candidate_usd: float) -> bool:
        base_states = _initialize_person_states(plan)
        for p_state in base_states:
            for acc in p_state.accounts:
                acc.balance_usd = 0.0
                acc.cost_basis_usd = 0.0
        for p_idx, a_idx, weight, basis_ratio in template:
            bal = candidate_usd * weight
            acc = base_states[p_idx].accounts[a_idx]
            acc.balance_usd = bal
            acc.cost_basis_usd = bal * basis_ratio

        for year_index in range(ret_start_idx, end_idx + 1):
            _, _, _, _, _, _, shortfall = _step_retirement_year(
                person_states=base_states,
                rates=rates,
                year_index=year_index,
                inflation_rate=assumptions.inflation_rate,
                strategy=plan.retirement_withdrawal_strategy,
            )
            if shortfall > _EPS:
                return False
        return True

    if survives(0.0):
        return 0.0

    lo = 0.0
    hi = max(1.0, total_post_ret_expenses * 2.0)
    found_upper = False
    for _ in range(60):
        if survives(hi):
            found_upper = True
            break
        lo = hi
        hi *= 2.0

    if not found_upper:
        return None

    for _ in range(60):
        if (hi - lo) <= _EPS * max(1.0, hi):
            break
        mid = 0.5 * (lo + hi)
        if survives(mid):
            hi = mid
        else:
            lo = mid

    required_display = models.usd_to_currency(hi, plan.display_currency, rates)
    if units is models.DisplayUnits.REAL:
        required_display /= (1.0 + assumptions.inflation_rate) ** ret_start_idx
    return required_display


def minimum_safe_retirement_year(plan: models.RetirementPlan) -> int | None:
    """
    Return the earliest retirement year in [start_year, end_year] for which the
    deterministic projection completes through end_year with no shortfall.
    """
    errors = models.validate_plan(plan)
    if errors:
        raise ValueError(" ".join(errors))

    for candidate in range(plan.assumptions.start_year, plan.assumptions.end_year + 1):
        candidate_plan = replace(
            plan,
            assumptions=replace(plan.assumptions, retirement_year=candidate),
        )
        if project_retirement(candidate_plan).year_money_runs_out is None:
            return candidate
    return None


def _clone_person_states(states: list[_PersonState]) -> list[_PersonState]:
    return [
        _PersonState(
            person=p_state.person,
            label=p_state.label,
            accounts=[
                _AccountState(
                    id=acc.id,
                    label=acc.label,
                    balance_usd=acc.balance_usd,
                    cost_basis_usd=acc.cost_basis_usd,
                    return_rate_pre_retirement=acc.return_rate_pre_retirement,
                    return_rate_post_retirement=acc.return_rate_post_retirement,
                    contribution_percent=acc.contribution_percent,
                )
                for acc in p_state.accounts
            ],
            ytd_realized_gains_usd=0.0,
        )
        for p_state in states
    ]


def post_retirement_expense_shares(plan: models.RetirementPlan) -> tuple[float, ...]:
    """
    Return per-person shares (summing to 1.0) proportional to each person's configured
    post-retirement expense in USD, falling back to an equal split if all are zero.
    """
    raw_usd = [
        models.currency_to_usd(
            person.annual_expense_post_retirement,
            person.annual_expense_currency,
            plan.currencies,
        )
        for person in plan.people
    ]
    total_usd = sum(raw_usd)
    if total_usd <= _DUST_EPS:
        n = len(plan.people)
        return tuple(1.0 / n for _ in plan.people)
    return tuple(val / total_usd for val in raw_usd)


def _configured_annual_post_ret_expense_usd(plan: models.RetirementPlan) -> float:
    return sum(
        models.currency_to_usd(
            person.annual_expense_post_retirement,
            person.annual_expense_currency,
            plan.currencies,
        )
        for person in plan.people
    )


def maximum_post_retirement_expenses_by_retirement_year(
    plan: models.RetirementPlan,
) -> models.MaxExpenseByRetirementYearResult:
    """
    For each candidate retirement year in [start_year, end_year], solve for the maximum
    combined annual post-retirement spending (in start-year real dollars, display_currency)
    that survives through end_year without shortfall.
    Returns None for retirement years where pre-retirement deficits already deplete the portfolio.
    """
    errors = models.validate_plan(plan)
    if errors:
        raise ValueError(" ".join(errors))

    assumptions = plan.assumptions
    rates = plan.currencies
    num_years = assumptions.end_year - assumptions.start_year + 1
    shares = post_retirement_expense_shares(plan)
    configured_real_usd = _configured_annual_post_ret_expense_usd(plan)
    configured_real_display = models.usd_to_currency(configured_real_usd, plan.display_currency, rates)

    acc_states = _initialize_person_states(plan)
    acc_failed = False

    retirement_years: list[int] = []
    max_expenses_real: list[float | None] = []
    prev_max_usd: float | None = None

    for candidate_idx in range(num_years):
        candidate_year = assumptions.start_year + candidate_idx
        retirement_years.append(candidate_year)

        if acc_failed:
            max_expenses_real.append(None)
        else:
            entry_balance_usd = sum(p_state.total_balance_usd for p_state in acc_states)
            if entry_balance_usd <= _DUST_EPS:
                max_expenses_real.append(0.0)
                prev_max_usd = 0.0
            else:
                inf_fac_entry = (1.0 + assumptions.inflation_rate) ** candidate_idx
                safe_inf = inf_fac_entry if inf_fac_entry > 1e-30 else 1e-30
                hard_upper = (12.0 * (entry_balance_usd * 1.01 + 1.0)) / safe_inf

                def survives(total_annual_real_usd: float) -> bool:
                    sim_states = _clone_person_states(acc_states)
                    annual_per_person = [total_annual_real_usd * s for s in shares]
                    for y_idx in range(candidate_idx, num_years):
                        _, _, _, _, _, _, shortfall = _step_retirement_year(
                            person_states=sim_states,
                            rates=rates,
                            year_index=y_idx,
                            inflation_rate=assumptions.inflation_rate,
                            strategy=plan.retirement_withdrawal_strategy,
                            annual_expenses_real_usd=annual_per_person,
                        )
                        if shortfall > _EPS:
                            return False
                    return True

                lo = 0.0
                rem_years = num_years - candidate_idx
                hi = max(1.0, (entry_balance_usd / max(1, rem_years)) * 2.0 / safe_inf)
                if prev_max_usd is not None and prev_max_usd > 0.0:
                    hi = max(hi, prev_max_usd * 2.0)
                hi = min(hi, hard_upper)

                while hi < hard_upper and survives(hi):
                    lo = hi
                    hi = min(hard_upper, hi * 2.0)

                for _ in range(60):
                    if (hi - lo) <= _EPS * max(1.0, hi):
                        break
                    mid = 0.5 * (lo + hi)
                    if survives(mid):
                        lo = mid
                    else:
                        hi = mid

                prev_max_usd = lo
                max_expenses_real.append(models.usd_to_currency(lo, plan.display_currency, rates))

        if candidate_idx < num_years - 1 and not acc_failed:
            _, _, _, _, _, _, acc_shortfall = _step_accumulation_year(
                person_states=acc_states,
                rates=rates,
                year_index=candidate_idx,
                inflation_rate=assumptions.inflation_rate,
            )
            if acc_shortfall > _EPS:
                acc_failed = True

    return models.MaxExpenseByRetirementYearResult(
        display_currency=plan.display_currency,
        start_year=assumptions.start_year,
        inflation_rate=assumptions.inflation_rate,
        retirement_years=tuple(retirement_years),
        max_annual_expenses_real=tuple(max_expenses_real),
        configured_annual_expense_real=configured_real_display,
        target_success_rate=None,
    )
