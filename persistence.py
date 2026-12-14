from __future__ import annotations

import json
from typing import Any

import constants
import models


def plan_to_dict(plan: models.RetirementPlan) -> dict[str, Any]:
    return {
        "schema_version": constants.SCHEMA_VERSION,
        "assumptions": {
            "inflation_rate": plan.assumptions.inflation_rate,
            "start_year": plan.assumptions.start_year,
            "retirement_year": plan.assumptions.retirement_year,
            "end_year": plan.assumptions.end_year,
        },
        "display_currency": plan.display_currency,
        "display_units": plan.display_units.value,
        "retirement_withdrawal_strategy": plan.retirement_withdrawal_strategy.value,
        "currencies": dict(plan.currencies),
        "monte_carlo": {
            "enabled": plan.monte_carlo.enabled,
            "num_simulations": plan.monte_carlo.num_simulations,
            "target_success_rate": plan.monte_carlo.target_success_rate,
            "seed": plan.monte_carlo.seed,
        },
        "people": [
            {
                "id": person.id,
                "name": person.name,
                "base_income": person.base_income,
                "base_income_currency": person.base_income_currency,
                "annual_expense_pre_retirement": person.annual_expense_pre_retirement,
                "annual_expense_post_retirement": person.annual_expense_post_retirement,
                "annual_expense_currency": person.annual_expense_currency,
                "income_growth": person.income_growth,
                "tax_regime": person.tax_regime.value,
                "accounts": [
                    {
                        "id": account.id,
                        "name": account.name,
                        "balance": account.balance,
                        "cost_basis": account.cost_basis,
                        "currency": account.currency,
                        "return_rate_pre_retirement": account.return_rate_pre_retirement,
                        "return_rate_post_retirement": account.return_rate_post_retirement,
                        "volatility_pre_retirement": account.volatility_pre_retirement,
                        "volatility_post_retirement": account.volatility_post_retirement,
                        "contribution_percent": account.contribution_percent,
                    }
                    for account in person.accounts
                ],
            }
            for person in plan.people
        ],
    }


def plan_to_json(plan: models.RetirementPlan) -> str:
    return json.dumps(plan_to_dict(plan), indent=2)


def _parse_tax_regime(raw_value: Any) -> models.TaxRegimeId:
    text = str(raw_value or "")
    for regime in models.TaxRegimeId:
        if text == regime.value:
            return regime
    return constants.DEFAULT_TAX_REGIME


def _parse_display_units(raw_value: Any) -> models.DisplayUnits:
    text = str(raw_value or "")
    for unit in models.DisplayUnits:
        if text == unit.value:
            return unit
    return constants.DEFAULT_DISPLAY_UNITS


def _parse_withdrawal_strategy(raw_value: Any) -> models.RetirementWithdrawalStrategy:
    text = str(raw_value or "")
    for strategy in models.RetirementWithdrawalStrategy:
        if text == strategy.value:
            return strategy
    return constants.DEFAULT_RETIREMENT_WITHDRAWAL_STRATEGY


def _migrate_v1_dict(data: dict[str, Any]) -> dict[str, Any]:
    raw_currencies = dict(constants.DEFAULT_CURRENCIES)
    for code, rate in dict(data.get("currencies") or {}).items():
        raw_currencies[str(code)] = float(rate)

    display_currency = str(data.get("display_currency") or constants.DEFAULT_CURRENCY)
    raw_assumptions = dict(data.get("assumptions") or {})
    raw_people = list(data.get("people") or [])

    inflation_rate = float(raw_assumptions.get("inflation_rate", constants.DEFAULT_INFLATION_RATE))

    if {"start_year", "retirement_year", "end_year"}.issubset(raw_assumptions):
        start_year = int(raw_assumptions["start_year"])
        retirement_year = int(raw_assumptions["retirement_year"])
        end_year = int(raw_assumptions["end_year"])
    else:
        start_year = int(
            raw_assumptions.get("start_year", raw_assumptions.get("starting_year", constants.DEFAULT_START_YEAR))
        )
        if "retirement_year" in raw_assumptions and raw_assumptions["retirement_year"] is not None:
            retirement_year = int(raw_assumptions["retirement_year"])
        elif raw_people:
            offsets = [
                max(0, int(p.get("retirement_age", 65)) - int(p.get("current_age", 40)))
                for p in raw_people
            ]
            retirement_year = start_year + min(offsets)
        else:
            retirement_year = max(start_year, constants.DEFAULT_RETIREMENT_YEAR)

        if "end_year" in raw_assumptions and raw_assumptions["end_year"] is not None:
            end_year = int(raw_assumptions["end_year"])
        elif raw_assumptions.get("life_expectancy") is not None:
            life_target = int(raw_assumptions["life_expectancy"])
            min_current_age = min((int(p.get("current_age", 40)) for p in raw_people), default=40)
            end_year = start_year + max(0, life_target - min_current_age)
        elif raw_assumptions.get("years") is not None:
            end_year = start_year + max(0, int(raw_assumptions["years"]))
        else:
            end_year = max(retirement_year, constants.DEFAULT_END_YEAR)

    retirement_year = max(start_year, retirement_year)
    end_year = max(retirement_year, end_year)

    legacy_base = raw_assumptions.get("base_income", constants.DEFAULT_BASE_INCOME)
    legacy_base_ccy = str(raw_assumptions.get("base_income_currency", constants.DEFAULT_CURRENCY))
    legacy_expense = raw_assumptions.get("annual_expense", 0.0)
    legacy_expense_ccy = str(raw_assumptions.get("annual_expense_currency", constants.DEFAULT_CURRENCY))

    migrated_people: list[dict[str, Any]] = []
    for person_index, raw_person in enumerate(raw_people):
        base_income = (
            float(raw_person["base_income"])
            if "base_income" in raw_person and raw_person["base_income"] is not None
            else float(legacy_base if person_index == 0 else constants.DEFAULT_BASE_INCOME)
        )
        base_income_currency = str(raw_person.get("base_income_currency") or legacy_base_ccy)
        person_legacy_expense = raw_person.get("annual_expense")
        if person_legacy_expense is None:
            person_legacy_expense = legacy_expense

        if (
            "annual_expense_pre_retirement" in raw_person
            and raw_person["annual_expense_pre_retirement"] is not None
        ):
            expense_pre = float(raw_person["annual_expense_pre_retirement"])
        else:
            expense_pre = float(person_legacy_expense)

        if (
            "annual_expense_post_retirement" in raw_person
            and raw_person["annual_expense_post_retirement"] is not None
        ):
            expense_post = float(raw_person["annual_expense_post_retirement"])
        else:
            expense_post = expense_pre

        expense_currency = str(
            raw_person.get("annual_expense_currency") or legacy_expense_ccy or base_income_currency
        )
        income_growth = float(raw_person.get("income_growth", constants.DEFAULT_INCOME_GROWTH))
        tax_regime = _parse_tax_regime(raw_person.get("tax_bracket", raw_person.get("tax_regime")))

        migrated_accounts: list[dict[str, Any]] = []
        for acc_index, raw_account in enumerate(raw_person.get("accounts") or []):
            balance = float(raw_account.get("balance", 0.0))
            cost_basis = (
                float(raw_account["cost_basis"])
                if "cost_basis" in raw_account and raw_account["cost_basis"] is not None
                else balance
            )
            legacy_return = raw_account.get("return_rate", raw_account.get("return"))
            if raw_account.get("return_rate_pre_retirement") is not None:
                pre_ret = float(raw_account["return_rate_pre_retirement"])
            elif raw_account.get("pre_retirement_return_rate") is not None:
                pre_ret = float(raw_account["pre_retirement_return_rate"])
            elif legacy_return is not None:
                pre_ret = float(legacy_return)
            else:
                pre_ret = constants.DEFAULT_RETURN_PRE_RETIREMENT

            if raw_account.get("return_rate_post_retirement") is not None:
                post_ret = float(raw_account["return_rate_post_retirement"])
            elif raw_account.get("post_retirement_return_rate") is not None:
                post_ret = float(raw_account["post_retirement_return_rate"])
            elif legacy_return is not None:
                post_ret = float(legacy_return)
            else:
                post_ret = pre_ret

            migrated_accounts.append(
                {
                    "id": str(raw_account.get("id") or f"person-{person_index + 1}-account-{acc_index + 1}"),
                    "name": str(raw_account.get("name") or f"Account {acc_index + 1}"),
                    "balance": balance,
                    "cost_basis": cost_basis,
                    "currency": str(raw_account.get("currency") or constants.DEFAULT_CURRENCY),
                    "return_rate_pre_retirement": pre_ret,
                    "return_rate_post_retirement": post_ret,
                    "volatility_pre_retirement": float(
                        raw_account.get(
                            "volatility_pre_retirement",
                            constants.DEFAULT_VOLATILITY_PRE_RETIREMENT,
                        )
                    ),
                    "volatility_post_retirement": float(
                        raw_account.get(
                            "volatility_post_retirement",
                            constants.DEFAULT_VOLATILITY_POST_RETIREMENT,
                        )
                    ),
                    "contribution_percent": float(
                        raw_account.get("contribution_percent", constants.DEFAULT_CONTRIBUTION_PERCENT)
                    ),
                }
            )

        migrated_people.append(
            {
                "id": str(raw_person.get("id") or f"person-{person_index + 1}"),
                "name": str(raw_person.get("name") or f"Person {person_index + 1}"),
                "base_income": base_income,
                "base_income_currency": base_income_currency,
                "annual_expense_pre_retirement": expense_pre,
                "annual_expense_post_retirement": expense_post,
                "annual_expense_currency": expense_currency,
                "income_growth": income_growth,
                "tax_regime": tax_regime.value,
                "accounts": migrated_accounts,
            }
        )

    return {
        "schema_version": constants.SCHEMA_VERSION,
        "assumptions": {
            "inflation_rate": inflation_rate,
            "start_year": start_year,
            "retirement_year": retirement_year,
            "end_year": end_year,
        },
        "display_currency": display_currency,
        "display_units": constants.DEFAULT_DISPLAY_UNITS.value,
        "retirement_withdrawal_strategy": constants.DEFAULT_RETIREMENT_WITHDRAWAL_STRATEGY.value,
        "currencies": raw_currencies,
        "monte_carlo": {
            "enabled": False,
            "num_simulations": constants.DEFAULT_MONTE_CARLO_SIMULATIONS,
            "target_success_rate": constants.DEFAULT_MONTE_CARLO_TARGET_SUCCESS_RATE,
            "seed": constants.DEFAULT_MONTE_CARLO_SEED,
        },
        "people": migrated_people,
    }


def _parse_v2_dict(data: dict[str, Any]) -> models.RetirementPlan:
    raw_assumptions = data["assumptions"]
    assumptions = models.Assumptions(
        inflation_rate=float(raw_assumptions["inflation_rate"]),
        start_year=int(raw_assumptions["start_year"]),
        retirement_year=int(raw_assumptions["retirement_year"]),
        end_year=int(raw_assumptions["end_year"]),
    )

    raw_mc = dict(data.get("monte_carlo") or {})
    monte_carlo = models.MonteCarloConfig(
        enabled=bool(raw_mc.get("enabled", False)),
        num_simulations=int(raw_mc.get("num_simulations", constants.DEFAULT_MONTE_CARLO_SIMULATIONS)),
        target_success_rate=float(
            raw_mc.get("target_success_rate", constants.DEFAULT_MONTE_CARLO_TARGET_SUCCESS_RATE)
        ),
        seed=int(raw_mc.get("seed", constants.DEFAULT_MONTE_CARLO_SEED)),
    )

    currencies = {str(code): float(rate) for code, rate in dict(data["currencies"]).items()}

    people: list[models.Person] = []
    for person_index, raw_person in enumerate(data["people"]):
        accounts: list[models.Account] = []
        for acc_index, raw_account in enumerate(raw_person.get("accounts") or []):
            balance = float(raw_account["balance"])
            cost_basis = (
                float(raw_account["cost_basis"])
                if "cost_basis" in raw_account and raw_account["cost_basis"] is not None
                else balance
            )
            accounts.append(
                models.Account(
                    id=str(raw_account.get("id") or models.new_id(f"acc-{acc_index + 1}")),
                    name=str(raw_account["name"]),
                    balance=balance,
                    cost_basis=cost_basis,
                    currency=str(raw_account["currency"]),
                    return_rate_pre_retirement=float(raw_account["return_rate_pre_retirement"]),
                    return_rate_post_retirement=float(raw_account["return_rate_post_retirement"]),
                    volatility_pre_retirement=float(
                        raw_account.get(
                            "volatility_pre_retirement",
                            constants.DEFAULT_VOLATILITY_PRE_RETIREMENT,
                        )
                    ),
                    volatility_post_retirement=float(
                        raw_account.get(
                            "volatility_post_retirement",
                            constants.DEFAULT_VOLATILITY_POST_RETIREMENT,
                        )
                    ),
                    contribution_percent=float(raw_account["contribution_percent"]),
                )
            )
        people.append(
            models.Person(
                id=str(raw_person.get("id") or models.new_id(f"person-{person_index + 1}")),
                name=str(raw_person["name"]),
                base_income=float(raw_person["base_income"]),
                base_income_currency=str(raw_person["base_income_currency"]),
                annual_expense_pre_retirement=float(raw_person["annual_expense_pre_retirement"]),
                annual_expense_post_retirement=float(raw_person["annual_expense_post_retirement"]),
                annual_expense_currency=str(raw_person["annual_expense_currency"]),
                income_growth=float(raw_person["income_growth"]),
                tax_regime=_parse_tax_regime(raw_person["tax_regime"]),
                accounts=tuple(accounts),
            )
        )

    return models.RetirementPlan(
        assumptions=assumptions,
        display_currency=str(data["display_currency"]),
        display_units=_parse_display_units(data.get("display_units")),
        currencies=currencies,
        people=tuple(people),
        monte_carlo=monte_carlo,
        retirement_withdrawal_strategy=_parse_withdrawal_strategy(data.get("retirement_withdrawal_strategy")),
    )


def plan_from_dict(data: dict[str, Any]) -> models.RetirementPlan:
    plan, _ = load_plan_dict(data)
    return plan


def load_plan_dict(data: dict[str, Any]) -> tuple[models.RetirementPlan, bool]:
    if not isinstance(data, dict):
        raise ValueError("Plan JSON root must be an object.")
    if data.get("schema_version") == constants.SCHEMA_VERSION:
        return _parse_v2_dict(data), False
    migrated_dict = _migrate_v1_dict(data)
    return _parse_v2_dict(migrated_dict), True


def plan_from_json(raw: str) -> models.RetirementPlan:
    plan, _ = load_plan_json(raw)
    return plan


def load_plan_json(raw: str) -> tuple[models.RetirementPlan, bool]:
    data = json.loads(raw)
    return load_plan_dict(data)
