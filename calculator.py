from __future__ import annotations

from dataclasses import dataclass, replace
import math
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
        accs = self.accounts
        n = len(accs)
        if n == 0:
            return 0.0
        if n == 1:
            return accs[0].balance_usd
        return sum(account.balance_usd for account in accs)


def _person_bal_and_basis(p_state: _PersonState) -> tuple[float, float]:
    accs = p_state.accounts
    n = len(accs)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        acc = accs[0]
        return acc.balance_usd, acc.cost_basis_usd
    bal = 0.0
    basis = 0.0
    for acc in accs:
        bal += acc.balance_usd
        basis += acc.cost_basis_usd
    return bal, basis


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

    total_bal, total_basis = _person_bal_and_basis(person_state)
    if total_bal <= _DUST_EPS:
        return 0.0, 0.0, target_net_usd

    gain_ratio = max(0.0, total_bal - total_basis) / total_bal

    is_zero_tax = (
        gain_ratio == 0.0
        or schedule == ((None, 0.0),)
        or (
            schedule[0][1] == 0.0
            and schedule[0][0] is not None
            and person_state.ytd_realized_gains_usd
            + min(target_net_usd, total_bal) * gain_ratio
            <= float(schedule[0][0])
        )
    )
    if is_zero_tax:
        if target_net_usd <= total_bal:
            fraction = target_net_usd / total_bal
            actual_gross = target_net_usd
            actual_tax = 0.0
            unmet_net = 0.0
            person_state.ytd_realized_gains_usd += target_net_usd * gain_ratio
        else:
            fraction = 1.0
            actual_gross = total_bal
            actual_tax = 0.0
            unmet_net = target_net_usd - total_bal
            person_state.ytd_realized_gains_usd += total_bal * gain_ratio
    else:
        ytd = person_state.ytd_realized_gains_usd
        req_gross = -1.0
        req_tax = 0.0
        for upper_g, rate in schedule:
            if upper_g is None or ytd < float(upper_g):
                denom = 1.0 - gain_ratio * rate
                if denom > 0.0:
                    cand_gross = target_net_usd / denom
                    if upper_g is None or ytd + cand_gross * gain_ratio <= float(upper_g):
                        req_gross = cand_gross
                        req_tax = cand_gross - target_net_usd
                break

        if req_gross < 0.0:
            req_gross, req_tax = taxes.solve_gross_withdrawal_for_net_need(
                net_need_usd=target_net_usd,
                gain_ratio=gain_ratio,
                ytd_realized_gains_usd=ytd,
                schedule=schedule,
            )

        if req_gross <= total_bal:
            fraction = req_gross / total_bal
            actual_gross = req_gross
            actual_tax = req_tax
            unmet_net = 0.0
            person_state.ytd_realized_gains_usd = ytd + req_gross * gain_ratio
        else:
            fraction = 1.0
            actual_gross = total_bal
            realized_gain = actual_gross * gain_ratio
            actual_tax = taxes.incremental_capital_gains_tax(
                realized_gain_usd=realized_gain,
                ytd_realized_gains_usd=ytd,
                schedule=schedule,
            )
            actual_net = actual_gross - actual_tax
            unmet_net = max(0.0, target_net_usd - actual_net)
            person_state.ytd_realized_gains_usd = ytd + realized_gain

    accs = person_state.accounts
    if len(accs) == 1:
        acc = accs[0]
        if fraction >= 1.0 - _DUST_EPS:
            acc.balance_usd = 0.0
            acc.cost_basis_usd = 0.0
        else:
            remaining_fraction = 1.0 - fraction
            acc.balance_usd *= remaining_fraction
            acc.cost_basis_usd *= remaining_fraction
            if acc.balance_usd < _DUST_EPS:
                acc.balance_usd = 0.0
                acc.cost_basis_usd = 0.0
    else:
        if fraction >= 1.0 - _DUST_EPS:
            for acc in accs:
                acc.balance_usd = 0.0
                acc.cost_basis_usd = 0.0
        else:
            remaining_fraction = 1.0 - fraction
            for acc in accs:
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
    schedules_override: Mapping[str, tuple[tuple[float | None, float], ...]] | None = None,
) -> tuple[float, float, float]:
    """
    Pass 1: Each person draws from their own accounts under their own tax rules.
    Pass 2: Any unmet net need spills over pro-rata to other people with remaining balances.
    """
    schedules = (
        schedules_override
        if schedules_override is not None
        else {
            p_state.person.id: taxes.effective_capital_gains_schedule_usd(
                ordinary_income_usd=ordinary_income_by_person_id.get(p_state.person.id, 0.0),
                regime_id=p_state.person.tax_regime,
                rates=rates,
                inflation_factor=inflation_factor,
            )
            for p_state in person_states
        }
    )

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
    schedules_override: Mapping[str, tuple[tuple[float | None, float], ...]] | None = None,
) -> tuple[float, float, float]:
    """
    Post-retirement tax-optimal shared household withdrawal order:
      Tier 1: Fill expiring 0% capital-gains brackets (e.g., US standard deduction + 0% LTCG room).
      Tier 2: Draw from permanent 0%-CGT accounts (e.g., Hong Kong) or zero-gain accounts.
      Tier 3: Draw from remaining accounts in ascending order of effective marginal CGT rate.
    """
    if total_need_usd <= _DUST_EPS:
        return 0.0, 0.0, 0.0

    schedules = (
        schedules_override
        if schedules_override is not None
        else {
            p_state.person.id: taxes.effective_capital_gains_schedule_usd(
                ordinary_income_usd=0.0,
                regime_id=p_state.person.tax_regime,
                rates=rates,
                inflation_factor=inflation_factor,
            )
            for p_state in person_states
        }
    )

    if len(person_states) == 1:
        p_state = person_states[0]
        return _withdraw_from_person(p_state, total_need_usd, schedules[p_state.person.id])

    unmet = total_need_usd
    total_gross = 0.0
    total_cg_tax = 0.0

    # Tier 1: Harvest expiring 0% capital-gains brackets first.
    tier1_caps: list[tuple[_PersonState, float, tuple[tuple[float | None, float], ...]]] = []
    for p_state in person_states:
        sched = schedules[p_state.person.id]
        if sched[0][1] != 0.0 or sched[0][0] is None:
            continue
        avail_gain = float(sched[0][0]) - p_state.ytd_realized_gains_usd
        if avail_gain <= _DUST_EPS:
            continue
        bal, basis = _person_bal_and_basis(p_state)
        if bal <= _DUST_EPS:
            continue
        gain_ratio = max(0.0, bal - basis) / bal
        if gain_ratio <= _DUST_EPS:
            continue
        cap = min(bal, avail_gain / gain_ratio)
        if cap > _DUST_EPS:
            tier1_caps.append((p_state, cap, sched))

    if tier1_caps and unmet > _DUST_EPS:
        if len(tier1_caps) == 1:
            p_state, cap, sched = tier1_caps[0]
            alloc = min(unmet, cap)
            gross, cg_tax, left = _withdraw_from_person(p_state, alloc, sched)
            total_gross += gross
            total_cg_tax += cg_tax
            unmet = max(0.0, unmet - max(0.0, alloc - left))
        else:
            sum_cap = sum(cap for _, cap, _ in tier1_caps)
            need_for_t1 = unmet
            covered_t1 = 0.0
            for p_state, cap, sched in tier1_caps:
                alloc = cap if sum_cap <= need_for_t1 + _DUST_EPS else need_for_t1 * (cap / sum_cap)
                gross, cg_tax, left = _withdraw_from_person(p_state, alloc, sched)
                total_gross += gross
                total_cg_tax += cg_tax
                covered_t1 += max(0.0, alloc - left)
            unmet = max(0.0, unmet - covered_t1)

    # Tier 2: Draw from permanent 0% CGT regimes or zero-gain accounts.
    if unmet > _DUST_EPS:
        tier2_bals: list[tuple[_PersonState, float, tuple[tuple[float | None, float], ...]]] = []
        for p_state in person_states:
            sched = schedules[p_state.person.id]
            if sched == ((None, 0.0),):
                bal = p_state.total_balance_usd
                if bal > _DUST_EPS:
                    tier2_bals.append((p_state, bal, sched))
                continue
            bal, basis = _person_bal_and_basis(p_state)
            if bal <= _DUST_EPS:
                continue
            gain_ratio = max(0.0, bal - basis) / bal
            if gain_ratio <= _DUST_EPS:
                tier2_bals.append((p_state, bal, sched))

        if tier2_bals:
            if len(tier2_bals) == 1:
                p_state, bal, sched = tier2_bals[0]
                alloc = min(unmet, bal)
                gross, cg_tax, left = _withdraw_from_person(p_state, alloc, sched)
                total_gross += gross
                total_cg_tax += cg_tax
                unmet = max(0.0, unmet - max(0.0, alloc - left))
            else:
                sum_bal = sum(bal for _, bal, _ in tier2_bals)
                need_for_t2 = unmet
                covered_t2 = 0.0
                for p_state, bal, sched in tier2_bals:
                    alloc = bal if sum_bal <= need_for_t2 + _DUST_EPS else need_for_t2 * (bal / sum_bal)
                    gross, cg_tax, left = _withdraw_from_person(p_state, alloc, sched)
                    total_gross += gross
                    total_cg_tax += cg_tax
                    covered_t2 += max(0.0, alloc - left)
                unmet = max(0.0, unmet - covered_t2)

    # Tier 3: Draw from remaining accounts in ascending order of effective marginal CGT rate.
    while unmet > _DUST_EPS:
        rem: list[tuple[_PersonState, float, float]] = []
        for p_state in person_states:
            bal, basis = _person_bal_and_basis(p_state)
            if bal > _DUST_EPS:
                rem.append((p_state, bal, basis))

        if not rem:
            break

        if len(rem) == 1:
            p_state, _bal, _basis = rem[0]
            gross, cg_tax, left = _withdraw_from_person(p_state, unmet, schedules[p_state.person.id])
            total_gross += gross
            total_cg_tax += cg_tax
            unmet = left
            break

        candidates: list[tuple[_PersonState, float, float, float]] = []
        for p_state, bal, basis in rem:
            eff_rate, max_net = _active_bracket_info(
                bal, basis, p_state.ytd_realized_gains_usd, schedules[p_state.person.id]
            )
            candidates.append((p_state, bal, eff_rate, max_net))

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
    schedules_override: Mapping[str, tuple[tuple[float | None, float], ...]] | None = None,
    monthly_factors_override: Mapping[str, float] | None = None,
    stop_on_shortfall: bool = False,
) -> tuple[float, float, float, float, float, float, float]:
    """
    Simulate one retirement year over 12 monthly steps:
      - At the start of each month, withdraw 1/12 of annual spending need using the configured
        post-retirement withdrawal strategy (`PER_PERSON` or `TAX_OPTIMAL`).
      - Remaining balances compound at monthly nominal post-retirement rates.
    Returns USD totals: (0.0, expenses, 0.0, gross_withdrawal, 0.0, cg_tax, shortfall).
    """
    inflation_factor = (1.0 + inflation_rate) ** year_index

    is_tax_opt = strategy is models.RetirementWithdrawalStrategy.TAX_OPTIMAL
    single_person = len(person_states) == 1

    if is_tax_opt or single_person:
        monthly_need_by_id: dict[str, float] = {}
        ordinary_zero_by_id: dict[str, float] = {}
        if annual_expenses_real_usd is not None:
            base_total = 0.0
            for p_idx, p_state in enumerate(person_states):
                p_state.ytd_realized_gains_usd = 0.0
                base_total += float(annual_expenses_real_usd[p_idx])
            total_expense = base_total * inflation_factor
        else:
            total_expense = 0.0
            for p_state in person_states:
                p_state.ytd_realized_gains_usd = 0.0
                person = p_state.person
                base_exp_usd = models.currency_to_usd(
                    person.annual_expense_post_retirement, person.annual_expense_currency, rates
                )
                total_expense += base_exp_usd * inflation_factor
    else:
        monthly_need_by_id = {}
        ordinary_zero_by_id = {}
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
        monthly_factors = (
            monthly_factors_override
            if monthly_factors_override is not None
            else {
                acc.id: (1.0 + acc.return_rate_post_retirement) ** (1.0 / 12.0)
                for p_state in person_states
                for acc in p_state.accounts
            }
        )
        acc_factors = [
            (acc, monthly_factors[acc.id])
            for p_state in person_states
            for acc in p_state.accounts
        ]
    else:
        acc_factors = []

    schedules = (
        schedules_override
        if schedules_override is not None
        else {
            p_state.person.id: taxes.effective_capital_gains_schedule_usd(
                ordinary_income_usd=0.0,
                regime_id=p_state.person.tax_regime,
                rates=rates,
                inflation_factor=inflation_factor,
            )
            for p_state in person_states
        }
    )

    only_person = person_states[0] if single_person else None
    only_sched = schedules[only_person.person.id] if only_person is not None else ()
    single_acc_factor = acc_factors[0] if len(acc_factors) == 1 else None

    total_gross_withdrawal = 0.0
    total_cg_tax = 0.0
    total_shortfall = 0.0

    for month in range(12):
        if only_person is not None:
            gross, cg_tax, unmet = _withdraw_from_person(
                only_person, total_monthly_need, only_sched
            )
        elif is_tax_opt:
            gross, cg_tax, unmet = _withdraw_tax_optimal(
                person_states=person_states,
                total_need_usd=total_monthly_need,
                rates=rates,
                inflation_factor=inflation_factor,
                schedules_override=schedules,
            )
        else:
            gross, cg_tax, unmet = _withdraw_with_spillover(
                person_states=person_states,
                needs_by_person_id=monthly_need_by_id,
                ordinary_income_by_person_id=ordinary_zero_by_id,
                rates=rates,
                inflation_factor=inflation_factor,
                schedules_override=schedules,
            )
        total_gross_withdrawal += gross
        total_cg_tax += cg_tax
        total_shortfall += unmet
        if stop_on_shortfall and total_shortfall > _EPS:
            break

        if single_acc_factor is not None:
            acc, factor = single_acc_factor
            if acc.balance_usd > 0.0:
                acc.balance_usd *= factor
        elif monthly_growth_override is None:
            for acc, factor in acc_factors:
                if acc.balance_usd > 0.0:
                    acc.balance_usd *= factor
        else:
            for p_idx, p_state in enumerate(person_states):
                for a_idx, acc in enumerate(p_state.accounts):
                    if acc.balance_usd > 0.0:
                        acc.balance_usd *= float(monthly_growth_override[p_idx][a_idx][month])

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


def _withdraw_1acc(
    bal: float,
    basis: float,
    ytd: float,
    target_net: float,
    sched: tuple[tuple[float | None, float], ...],
) -> tuple[float, float, float, float]:
    if target_net <= _DUST_EPS:
        return bal, basis, ytd, 0.0
    if bal <= _DUST_EPS:
        return bal, basis, ytd, target_net

    gain_ratio = (bal - basis) / bal if bal > basis else 0.0
    u0, r0 = sched[0]
    if (
        gain_ratio == 0.0
        or sched == ((None, 0.0),)
        or (
            r0 == 0.0
            and u0 is not None
            and ytd + (target_net if target_net < bal else bal) * gain_ratio <= float(u0)
        )
    ):
        if target_net <= bal:
            frac = target_net / bal
            ytd += target_net * gain_ratio
            unmet = 0.0
        else:
            frac = 1.0
            ytd += bal * gain_ratio
            unmet = target_net - bal
    else:
        req_gross = -1.0
        for upper_g, rate in sched:
            if upper_g is None or ytd < float(upper_g):
                denom = 1.0 - gain_ratio * rate
                if denom > 0.0:
                    cand_gross = target_net / denom
                    if upper_g is None or ytd + cand_gross * gain_ratio <= float(upper_g):
                        req_gross = cand_gross
                break
        if req_gross < 0.0:
            req_gross, _ = taxes.solve_gross_withdrawal_for_net_need(
                net_need_usd=target_net,
                gain_ratio=gain_ratio,
                ytd_realized_gains_usd=ytd,
                schedule=sched,
            )
        if req_gross <= bal:
            frac = req_gross / bal
            ytd += req_gross * gain_ratio
            unmet = 0.0
        else:
            frac = 1.0
            realized_gain = bal * gain_ratio
            actual_tax = taxes.incremental_capital_gains_tax(
                realized_gain_usd=realized_gain,
                ytd_realized_gains_usd=ytd,
                schedule=sched,
            )
            ytd += realized_gain
            unmet = target_net - (bal - actual_tax)
            if unmet < 0.0:
                unmet = 0.0

    if frac >= 1.0 - _DUST_EPS:
        return 0.0, 0.0, ytd, unmet

    rem_frac = 1.0 - frac
    bal *= rem_frac
    basis *= rem_frac
    if bal < _DUST_EPS:
        return 0.0, 0.0, ytd, unmet
    return bal, basis, ytd, unmet


def _eval_1p1a_retirement(
    init_bal: float,
    init_basis: float,
    fac: float,
    total_annual_real_usd: float,
    inf_factors: Sequence[float],
    scheds: Sequence[tuple[tuple[float | None, float], ...]],
    candidate_idx: int,
    num_years: int,
) -> tuple[bool, float]:
    bal = init_bal
    basis = init_basis
    for y_idx in range(candidate_idx, num_years):
        ytd = 0.0
        need = (total_annual_real_usd * inf_factors[y_idx]) / 12.0
        if need <= _DUST_EPS:
            for _ in range(12):
                if bal > 0.0:
                    bal *= fac
            continue

        sched = scheds[y_idx]
        u0, r0 = sched[0]
        all_zero_cgt = sched == ((None, 0.0),)
        year_shortfall = 0.0
        for _ in range(12):
            if bal <= _DUST_EPS:
                year_shortfall += need
                if year_shortfall > _EPS:
                    return False, 0.0
                continue

            gain_ratio = (bal - basis) / bal if bal > basis else 0.0
            if (
                gain_ratio == 0.0
                or all_zero_cgt
                or (
                    r0 == 0.0
                    and u0 is not None
                    and ytd + (need if need < bal else bal) * gain_ratio <= float(u0)
                )
            ):
                if need <= bal:
                    frac = need / bal
                    ytd += need * gain_ratio
                    unmet = 0.0
                else:
                    frac = 1.0
                    ytd += bal * gain_ratio
                    unmet = need - bal
            else:
                req_gross = -1.0
                for upper_g, rate in sched:
                    if upper_g is None or ytd < float(upper_g):
                        denom = 1.0 - gain_ratio * rate
                        if denom > 0.0:
                            cand_gross = need / denom
                            if upper_g is None or ytd + cand_gross * gain_ratio <= float(upper_g):
                                req_gross = cand_gross
                        break
                if req_gross < 0.0:
                    req_gross, _ = taxes.solve_gross_withdrawal_for_net_need(
                        net_need_usd=need,
                        gain_ratio=gain_ratio,
                        ytd_realized_gains_usd=ytd,
                        schedule=sched,
                    )
                if req_gross <= bal:
                    frac = req_gross / bal
                    ytd += req_gross * gain_ratio
                    unmet = 0.0
                else:
                    frac = 1.0
                    realized_gain = bal * gain_ratio
                    actual_tax = taxes.incremental_capital_gains_tax(
                        realized_gain_usd=realized_gain,
                        ytd_realized_gains_usd=ytd,
                        schedule=sched,
                    )
                    ytd += realized_gain
                    unmet = need - (bal - actual_tax)
                    if unmet < 0.0:
                        unmet = 0.0

            if frac >= 1.0 - _DUST_EPS:
                bal = 0.0
                basis = 0.0
            else:
                rem_frac = 1.0 - frac
                bal *= rem_frac
                basis *= rem_frac
                if bal < _DUST_EPS:
                    bal = 0.0
                    basis = 0.0

            if unmet > 0.0:
                year_shortfall += unmet
                if year_shortfall > _EPS:
                    return False, 0.0

            if bal > 0.0:
                bal *= fac

    return True, bal


def _eval_2p1a_tax_optimal_retirement(
    b0: float,
    c0: float,
    f0: float,
    b1: float,
    c1: float,
    f1: float,
    total_annual_real_usd: float,
    inf_factors: Sequence[float],
    scheds0: Sequence[tuple[tuple[float | None, float], ...]],
    scheds1: Sequence[tuple[tuple[float | None, float], ...]],
    candidate_idx: int,
    num_years: int,
) -> tuple[bool, float]:
    for y_idx in range(candidate_idx, num_years):
        if b1 == 0.0:
            return _eval_1p1a_retirement(
                b0, c0, f0, total_annual_real_usd, inf_factors, scheds0, y_idx, num_years
            )
        if b0 == 0.0:
            return _eval_1p1a_retirement(
                b1, c1, f1, total_annual_real_usd, inf_factors, scheds1, y_idx, num_years
            )
        y0 = 0.0
        y1 = 0.0
        total_need = (total_annual_real_usd * inf_factors[y_idx]) / 12.0
        if total_need <= _DUST_EPS:
            for _ in range(12):
                if b0 > 0.0:
                    b0 *= f0
                if b1 > 0.0:
                    b1 *= f1
            continue

        sch0 = scheds0[y_idx]
        sch1 = scheds1[y_idx]
        s0_u0, s0_r0 = sch0[0]
        s1_u0, s1_r0 = sch1[0]
        s0_perm_zero = sch0 == ((None, 0.0),)
        s1_perm_zero = sch1 == ((None, 0.0),)
        s0_cap0 = float(s0_u0) if s0_r0 == 0.0 and s0_u0 is not None else -1.0
        s1_cap0 = float(s1_u0) if s1_r0 == 0.0 and s1_u0 is not None else -1.0
        year_shortfall = 0.0

        for _ in range(12):
            unmet = total_need

            # Tier 1: Harvest expiring 0% CGT brackets.
            cap0 = 0.0
            if s0_cap0 >= 0.0 and b0 > _DUST_EPS:
                avail0 = s0_cap0 - y0
                if avail0 > _DUST_EPS and b0 > c0:
                    gr0 = (b0 - c0) / b0
                    if gr0 > _DUST_EPS:
                        v0 = min(b0, avail0 / gr0)
                        if v0 > _DUST_EPS:
                            cap0 = v0
            cap1 = 0.0
            if s1_cap0 >= 0.0 and b1 > _DUST_EPS:
                avail1 = s1_cap0 - y1
                if avail1 > _DUST_EPS and b1 > c1:
                    gr1 = (b1 - c1) / b1
                    if gr1 > _DUST_EPS:
                        v1 = min(b1, avail1 / gr1)
                        if v1 > _DUST_EPS:
                            cap1 = v1

            if cap0 > 0.0 and cap1 > 0.0:
                sum_cap = cap0 + cap1
                need_t1 = unmet
                alloc0 = cap0 if sum_cap <= need_t1 + _DUST_EPS else need_t1 * (cap0 / sum_cap)
                alloc1 = cap1 if sum_cap <= need_t1 + _DUST_EPS else need_t1 * (cap1 / sum_cap)
                b0, c0, y0, left0 = _withdraw_1acc(b0, c0, y0, alloc0, sch0)
                b1, c1, y1, left1 = _withdraw_1acc(b1, c1, y1, alloc1, sch1)
                covered = max(0.0, alloc0 - left0) + max(0.0, alloc1 - left1)
                unmet = max(0.0, unmet - covered)
            elif cap0 > 0.0:
                alloc0 = unmet if unmet < cap0 else cap0
                b0, c0, y0, left0 = _withdraw_1acc(b0, c0, y0, alloc0, sch0)
                unmet = max(0.0, unmet - max(0.0, alloc0 - left0))
            elif cap1 > 0.0:
                alloc1 = unmet if unmet < cap1 else cap1
                b1, c1, y1, left1 = _withdraw_1acc(b1, c1, y1, alloc1, sch1)
                unmet = max(0.0, unmet - max(0.0, alloc1 - left1))

            # Tier 2: Permanent 0% CGT regimes or zero-gain accounts.
            if unmet > _DUST_EPS:
                t2_0 = 0.0
                if b0 > _DUST_EPS:
                    if s0_perm_zero or (max(0.0, b0 - c0) / b0) <= _DUST_EPS:
                        t2_0 = b0
                t2_1 = 0.0
                if b1 > _DUST_EPS:
                    if s1_perm_zero or (max(0.0, b1 - c1) / b1) <= _DUST_EPS:
                        t2_1 = b1

                if t2_0 > 0.0 and t2_1 > 0.0:
                    sum_bal = t2_0 + t2_1
                    need_t2 = unmet
                    alloc0 = t2_0 if sum_bal <= need_t2 + _DUST_EPS else need_t2 * (t2_0 / sum_bal)
                    alloc1 = t2_1 if sum_bal <= need_t2 + _DUST_EPS else need_t2 * (t2_1 / sum_bal)
                    b0, c0, y0, left0 = _withdraw_1acc(b0, c0, y0, alloc0, sch0)
                    b1, c1, y1, left1 = _withdraw_1acc(b1, c1, y1, alloc1, sch1)
                    covered = max(0.0, alloc0 - left0) + max(0.0, alloc1 - left1)
                    unmet = max(0.0, unmet - covered)
                elif t2_0 > 0.0:
                    alloc0 = unmet if unmet < t2_0 else t2_0
                    b0, c0, y0, left0 = _withdraw_1acc(b0, c0, y0, alloc0, sch0)
                    unmet = max(0.0, unmet - max(0.0, alloc0 - left0))
                elif t2_1 > 0.0:
                    alloc1 = unmet if unmet < t2_1 else t2_1
                    b1, c1, y1, left1 = _withdraw_1acc(b1, c1, y1, alloc1, sch1)
                    unmet = max(0.0, unmet - max(0.0, alloc1 - left1))

            # Tier 3: Ascending effective marginal CGT rate.
            while unmet > _DUST_EPS:
                pos0 = b0 > _DUST_EPS
                pos1 = b1 > _DUST_EPS
                if not pos0 and not pos1:
                    break
                if pos0 and not pos1:
                    b0, c0, y0, left0 = _withdraw_1acc(b0, c0, y0, unmet, sch0)
                    unmet = left0
                    break
                if pos1 and not pos0:
                    b1, c1, y1, left1 = _withdraw_1acc(b1, c1, y1, unmet, sch1)
                    unmet = left1
                    break

                eff0, max_net0 = _active_bracket_info(b0, c0, y0, sch0)
                eff1, max_net1 = _active_bracket_info(b1, c1, y1, sch1)
                min_eff = eff0 if eff0 < eff1 else eff1
                use0 = eff0 <= min_eff + 1e-9
                use1 = eff1 <= min_eff + 1e-9
                need_now = unmet
                covered_now = 0.0
                if use0 and use1:
                    bal_sum = b0 + b1
                    alloc0 = min(need_now * (b0 / bal_sum), max_net0)
                    alloc1 = min(need_now * (b1 / bal_sum), max_net1)
                    if alloc0 > _DUST_EPS:
                        b0, c0, y0, left0 = _withdraw_1acc(b0, c0, y0, alloc0, sch0)
                        covered_now += max(0.0, alloc0 - left0)
                    if alloc1 > _DUST_EPS:
                        b1, c1, y1, left1 = _withdraw_1acc(b1, c1, y1, alloc1, sch1)
                        covered_now += max(0.0, alloc1 - left1)
                elif use0:
                    alloc0 = min(need_now, max_net0)
                    if alloc0 > _DUST_EPS:
                        b0, c0, y0, left0 = _withdraw_1acc(b0, c0, y0, alloc0, sch0)
                        covered_now = max(0.0, alloc0 - left0)
                else:
                    alloc1 = min(need_now, max_net1)
                    if alloc1 > _DUST_EPS:
                        b1, c1, y1, left1 = _withdraw_1acc(b1, c1, y1, alloc1, sch1)
                        covered_now = max(0.0, alloc1 - left1)

                if covered_now <= _DUST_EPS:
                    break
                unmet = max(0.0, unmet - covered_now)

            if unmet > 0.0:
                year_shortfall += unmet
                if year_shortfall > _EPS:
                    return False, 0.0

            if b0 > 0.0:
                b0 *= f0
            if b1 > 0.0:
                b1 *= f1

    return True, b0 + b1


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

    inf_factors = [(1.0 + assumptions.inflation_rate) ** y_idx for y_idx in range(num_years)]
    schedules_by_year = [
        {
            person.id: taxes.effective_capital_gains_schedule_usd(
                ordinary_income_usd=0.0,
                regime_id=person.tax_regime,
                rates=rates,
                inflation_factor=inf_factors[y_idx],
            )
            for person in plan.people
        }
        for y_idx in range(num_years)
    ]
    monthly_factors_by_id = {
        acc.id: (1.0 + acc.return_rate_post_retirement) ** (1.0 / 12.0)
        for person in plan.people
        for acc in person.accounts
    }

    is_single_zero_cgt = (
        len(plan.people) == 1
        and len(plan.people[0].accounts) == 1
        and taxes.TAX_REGIMES[plan.people[0].tax_regime].capital_gains_brackets is None
    )
    hk_fast_ok = False
    cost_from_year_start: list[float] | None = None
    if is_single_zero_cgt:
        g_m = monthly_factors_by_id[plan.people[0].accounts[0].id]
        if g_m > 0.0:
            cost_arr = [0.0] * num_years
            d = 0.0
            valid_hk = True
            for y_idx in range(num_years - 1, -1, -1):
                c_y = inf_factors[y_idx] / 12.0
                for _ in range(12):
                    d = c_y + d / g_m
                if not math.isfinite(d) or d <= 0.0:
                    valid_hk = False
                    break
                cost_arr[y_idx] = d
            if valid_hk:
                hk_fast_ok = True
                cost_from_year_start = cost_arr

    max_cgt_rate = 0.0
    for person in plan.people:
        cg_brackets = taxes.TAX_REGIMES[person.tax_regime].capital_gains_brackets
        if cg_brackets is not None:
            for b in cg_brackets:
                max_cgt_rate = max(max_cgt_rate, float(b.rate))

    envelope_ok = False
    cost_opt: list[float] | None = None
    cost_pess: list[float] | None = None
    if monthly_factors_by_id and not hk_fast_ok:
        g_min = min(monthly_factors_by_id.values())
        g_max = max(monthly_factors_by_id.values())
        if g_min > 0.0 and g_max > 0.0:
            c_opt = [0.0] * num_years
            d_opt = 0.0
            valid_env = True
            for y_idx in range(num_years - 1, -1, -1):
                c_y = inf_factors[y_idx] / 12.0
                for _ in range(12):
                    d_opt = c_y + d_opt / g_max
                if not math.isfinite(d_opt) or d_opt <= 0.0:
                    valid_env = False
                    break
                c_opt[y_idx] = d_opt

            if valid_env:
                if g_min == g_max:
                    c_pess = c_opt
                else:
                    c_pess = [0.0] * num_years
                    d_pess = 0.0
                    for y_idx in range(num_years - 1, -1, -1):
                        c_y = inf_factors[y_idx] / 12.0
                        for _ in range(12):
                            d_pess = c_y + d_pess / g_min
                        if not math.isfinite(d_pess) or d_pess <= 0.0:
                            valid_env = False
                            break
                        c_pess[y_idx] = d_pess
                if valid_env:
                    envelope_ok = True
                    cost_opt = c_opt
                    cost_pess = c_pess

    acc_states = _initialize_person_states(plan)
    acc_failed = False

    retirement_years: list[int] = []
    max_expenses_real: list[float | None] = []
    prev_max_usd: float | None = None
    prev_eff_ratio: float | None = None
    single_person_plan = len(plan.people) == 1

    fast_1p1a = single_person_plan and len(plan.people[0].accounts) == 1 and not hk_fast_ok
    fast_1p1a_fac = monthly_factors_by_id[plan.people[0].accounts[0].id] if fast_1p1a else 0.0
    fast_1p1a_scheds = (
        [schedules_by_year[y_idx][plan.people[0].id] for y_idx in range(num_years)]
        if fast_1p1a
        else []
    )

    fast_2p1a_opt = (
        len(plan.people) == 2
        and len(plan.people[0].accounts) == 1
        and len(plan.people[1].accounts) == 1
        and plan.retirement_withdrawal_strategy is models.RetirementWithdrawalStrategy.TAX_OPTIMAL
    )
    fast_2p_f0 = monthly_factors_by_id[plan.people[0].accounts[0].id] if fast_2p1a_opt else 0.0
    fast_2p_f1 = monthly_factors_by_id[plan.people[1].accounts[0].id] if fast_2p1a_opt else 0.0
    fast_2p_s0 = (
        [schedules_by_year[y_idx][plan.people[0].id] for y_idx in range(num_years)]
        if fast_2p1a_opt
        else []
    )
    fast_2p_s1 = (
        [schedules_by_year[y_idx][plan.people[1].id] for y_idx in range(num_years)]
        if fast_2p1a_opt
        else []
    )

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
                prev_eff_ratio = None
            elif hk_fast_ok and cost_from_year_start is not None:
                lo = (entry_balance_usd / cost_from_year_start[candidate_idx]) * (1.0 - 1e-12)
                prev_max_usd = lo
                max_expenses_real.append(models.usd_to_currency(lo, plan.display_currency, rates))
            else:
                inf_fac_entry = inf_factors[candidate_idx]
                safe_inf = inf_fac_entry if inf_fac_entry > 1e-30 else 1e-30
                hard_upper = (12.0 * (entry_balance_usd * 1.01 + 1.0)) / safe_inf

                if fast_1p1a:
                    p0_acc = acc_states[0].accounts[0]
                    init_b0 = p0_acc.balance_usd
                    init_c0 = p0_acc.cost_basis_usd

                    def eval_retirement(total_annual_real_usd: float) -> tuple[bool, float]:
                        return _eval_1p1a_retirement(
                            init_b0,
                            init_c0,
                            fast_1p1a_fac,
                            total_annual_real_usd,
                            inf_factors,
                            fast_1p1a_scheds,
                            candidate_idx,
                            num_years,
                        )
                elif fast_2p1a_opt:
                    p0_acc = acc_states[0].accounts[0]
                    p1_acc = acc_states[1].accounts[0]
                    init_b0 = p0_acc.balance_usd
                    init_c0 = p0_acc.cost_basis_usd
                    init_b1 = p1_acc.balance_usd
                    init_c1 = p1_acc.cost_basis_usd

                    def eval_retirement(total_annual_real_usd: float) -> tuple[bool, float]:
                        return _eval_2p1a_tax_optimal_retirement(
                            init_b0,
                            init_c0,
                            fast_2p_f0,
                            init_b1,
                            init_c1,
                            fast_2p_f1,
                            total_annual_real_usd,
                            inf_factors,
                            fast_2p_s0,
                            fast_2p_s1,
                            candidate_idx,
                            num_years,
                        )
                else:
                    def eval_retirement(total_annual_real_usd: float) -> tuple[bool, float]:
                        sim_states = _clone_person_states(acc_states)
                        annual_per_person = (
                            [total_annual_real_usd]
                            if single_person_plan
                            else [total_annual_real_usd * s for s in shares]
                        )
                        for y_idx in range(candidate_idx, num_years):
                            _, _, _, _, _, _, shortfall = _step_retirement_year(
                                person_states=sim_states,
                                rates=rates,
                                year_index=y_idx,
                                inflation_rate=assumptions.inflation_rate,
                                strategy=plan.retirement_withdrawal_strategy,
                                annual_expenses_real_usd=annual_per_person,
                                schedules_override=schedules_by_year[y_idx],
                                monthly_factors_override=monthly_factors_by_id,
                                stop_on_shortfall=True,
                            )
                            if shortfall > _EPS:
                                return False, 0.0
                        end_bal = 0.0
                        for p_state in sim_states:
                            end_bal += p_state.total_balance_usd
                        return True, end_bal

                lo = 0.0
                hi = hard_upper
                hi_verified = False
                surv_pts: list[tuple[float, float]] = []

                def test_point(cand: float) -> bool:
                    nonlocal lo, hi, hi_verified
                    ok, end_bal = eval_retirement(cand)
                    if ok:
                        if cand > lo:
                            lo = cand
                        if all(abs(pt[0] - cand) > 1e-15 * max(1.0, cand) for pt in surv_pts):
                            surv_pts.append((cand, end_bal))
                            if len(surv_pts) > 2:
                                surv_pts.sort(key=lambda pt: pt[0])
                                surv_pts[:] = surv_pts[-2:]
                    else:
                        if not hi_verified or cand < hi:
                            hi = cand
                            hi_verified = True
                    return ok

                e_notax = 0.0
                env_lo = 0.0
                env_hi = hard_upper
                tested_env_hi = False

                if envelope_ok and cost_opt is not None and cost_pess is not None:
                    e_notax = entry_balance_usd / cost_opt[candidate_idx]
                    env_lo = (1.0 - max_cgt_rate) * (entry_balance_usd / cost_pess[candidate_idx]) * 0.995
                    env_hi = min(hard_upper, e_notax * 1.005)

                    if prev_eff_ratio is not None and e_notax > 0.0:
                        pred = e_notax * prev_eff_ratio
                        if env_lo < env_hi * 0.999999:
                            pred = max(env_lo, min(env_hi * 0.999999, pred))
                        else:
                            pred = min(hard_upper * 0.999999, pred)

                        if pred > 0.0 and test_point(pred):
                            p2 = pred * 0.999
                            if p2 > 0.0:
                                test_point(p2)
                        else:
                            p_lo = pred * 0.995 if pred * 0.995 > env_lo else env_lo
                            if hi_verified and p_lo >= hi:
                                p_lo = 0.5 * hi
                            if p_lo > 0.0 and not test_point(p_lo):
                                if env_lo > 0.0 and env_lo < p_lo:
                                    test_point(env_lo)
                            elif len(surv_pts) == 1 and hi_verified:
                                p_mid = 0.5 * (lo + hi)
                                if lo < p_mid < hi:
                                    test_point(p_mid)
                    else:
                        if env_lo > 0.0 and env_lo <= hard_upper:
                            test_point(env_lo)
                        mid0 = 0.5 * (lo + env_hi)
                        if mid0 > lo and (not hi_verified or mid0 < hi):
                            test_point(mid0)
                else:
                    rem_years = num_years - candidate_idx
                    bracket_hi = max(1.0, (entry_balance_usd / max(1, rem_years)) * 2.0 / safe_inf)
                    if prev_max_usd is not None and prev_max_usd > 0.0:
                        bracket_hi = max(bracket_hi, prev_max_usd * 2.0)
                    bracket_hi = min(bracket_hi, hard_upper)

                    while bracket_hi < hard_upper and test_point(bracket_hi):
                        bracket_hi = min(hard_upper, bracket_hi * 2.0)
                    if not hi_verified and bracket_hi >= hard_upper:
                        if test_point(hard_upper):
                            hi_verified = True
                            hi = hard_upper

                secant_stalls = 0
                used_secant_count = 0
                nudged_lo_once = False
                nudged_hi_once = False
                prev_width = (hi - lo) if hi_verified else float("inf")

                for _ in range(45):
                    if hi_verified and (hi - lo) <= 1e-6 * max(1.0, hi):
                        break

                    cand: float | None = None
                    used_secant = False

                    if secant_stalls < 2 and len(surv_pts) == 2:
                        if surv_pts[0][0] > surv_pts[1][0]:
                            surv_pts.reverse()
                        e1, b1 = surv_pts[0]
                        e2, b2 = surv_pts[1]
                        if e2 > e1 and b1 > b2 + 1e-18:
                            e_sec = e2 + b2 * (e2 - e1) / (b1 - b2)
                            if not hi_verified:
                                if e_sec <= lo + 0.5e-6 * max(1.0, lo):
                                    if not nudged_lo_once:
                                        cand = min(hard_upper, max(e_sec, lo) + 0.45e-6 * max(1.0, lo))
                                        nudged_lo_once = True
                                elif envelope_ok and e_sec > env_hi * 1.05 and not tested_env_hi and env_hi > lo:
                                    cand = env_hi
                                    tested_env_hi = True
                                elif used_secant_count == 0:
                                    cand = min(hard_upper, lo + 0.98 * (e_sec - lo))
                                    used_secant = True
                                else:
                                    cand = min(hard_upper, e_sec)
                                    used_secant = True
                            else:
                                eps_margin = 1e-12 * max(1.0, hi)
                                if lo + eps_margin < e_sec < hi - eps_margin:
                                    if used_secant_count == 0:
                                        cand = lo + 0.98 * (e_sec - lo)
                                    else:
                                        cand = e_sec
                                    used_secant = True
                                elif e_sec >= hi - eps_margin and not nudged_hi_once:
                                    nudge = hi - 0.5e-6 * max(1.0, hi)
                                    if lo + eps_margin < nudge < hi - eps_margin:
                                        cand = nudge
                                        nudged_hi_once = True

                    if cand is None:
                        if hi_verified:
                            cand = 0.5 * (lo + hi)
                        elif envelope_ok and not tested_env_hi and env_hi > lo and env_hi <= hard_upper:
                            cand = env_hi
                            tested_env_hi = True
                        else:
                            cand = min(hard_upper, max(lo * 1.25 + 1.0, (lo if lo > 0.0 else 1.0) * 2.0))

                    if cand <= lo or (hi_verified and cand >= hi):
                        if hi_verified:
                            cand = 0.5 * (lo + hi)
                            used_secant = False
                            if cand <= lo or cand >= hi:
                                break
                        else:
                            break

                    ok = test_point(cand)
                    if not ok and cand >= hard_upper and not hi_verified:
                        hi = hard_upper
                        hi_verified = True
                    if used_secant:
                        used_secant_count += 1

                    if hi_verified:
                        new_width = hi - lo
                        if used_secant:
                            if new_width > 0.75 * prev_width:
                                secant_stalls += 1
                            else:
                                secant_stalls = 0
                        prev_width = new_width
                    elif ok and cand >= hard_upper:
                        hi = hard_upper
                        hi_verified = True
                        break

                prev_max_usd = lo
                if envelope_ok and e_notax > _DUST_EPS and lo > 0.0:
                    prev_eff_ratio = lo / e_notax
                else:
                    prev_eff_ratio = None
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
