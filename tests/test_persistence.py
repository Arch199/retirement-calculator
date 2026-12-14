from __future__ import annotations

from dataclasses import replace
import json

import pytest

import constants
import models
import persistence


def test_default_plan_is_valid_and_coherent() -> None:
    plan = constants.default_plan()

    assert models.validate_plan(plan) == []
    assert plan.display_currency == "HKD"
    assert plan.display_units is models.DisplayUnits.REAL
    assert plan.retirement_withdrawal_strategy is models.RetirementWithdrawalStrategy.PER_PERSON
    assert plan.assumptions.start_year <= plan.assumptions.retirement_year <= plan.assumptions.end_year
    assert len(plan.people) == 1
    person = plan.people[0]
    assert person.tax_regime is models.TaxRegimeId.HK_SALARIES_2025_26
    assert person.base_income > 0.0
    assert person.annual_expense_pre_retirement > 0.0
    assert person.annual_expense_post_retirement > 0.0
    assert len(person.accounts) == 1
    assert person.accounts[0].cost_basis == person.accounts[0].balance


def test_v2_json_round_trip_preserves_all_fields() -> None:
    plan = models.RetirementPlan(
        assumptions=models.Assumptions(
            inflation_rate=0.025,
            start_year=2027,
            retirement_year=2042,
            end_year=2082,
        ),
        display_currency="USD",
        display_units=models.DisplayUnits.NOMINAL,
        currencies={"USD": 1.0, "HKD": 0.128, "EUR": 1.08},
        people=(
            models.Person(
                id="p-alpha",
                name="Alice",
                base_income=120_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=60_000.0,
                annual_expense_post_retirement=45_000.0,
                annual_expense_currency="USD",
                income_growth=0.035,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a-1",
                        name="Brokerage A",
                        balance=300_000.0,
                        cost_basis=180_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.075,
                        return_rate_post_retirement=0.05,
                        volatility_pre_retirement=0.16,
                        volatility_post_retirement=0.11,
                        contribution_percent=0.7,
                    ),
                    models.Account(
                        id="a-2",
                        name="Euro Savings",
                        balance=50_000.0,
                        cost_basis=40_000.0,
                        currency="EUR",
                        return_rate_pre_retirement=0.04,
                        return_rate_post_retirement=0.03,
                        volatility_pre_retirement=0.05,
                        volatility_post_retirement=0.04,
                        contribution_percent=0.3,
                    ),
                ),
            ),
        ),
        monte_carlo=models.MonteCarloConfig(
            enabled=True,
            num_simulations=750,
            target_success_rate=0.85,
            seed=123,
        ),
        retirement_withdrawal_strategy=models.RetirementWithdrawalStrategy.TAX_OPTIMAL,
    )

    raw = persistence.plan_to_json(plan)
    parsed_dict = json.loads(raw)
    assert parsed_dict["schema_version"] == constants.SCHEMA_VERSION
    assert parsed_dict["retirement_withdrawal_strategy"] == "tax_optimal"

    loaded, migrated = persistence.load_plan_json(raw)
    assert migrated is False
    assert loaded == plan


def test_v1_migration_preserves_zero_post_retirement_expense_and_point06_return() -> None:
    v1_payload = {
        "assumptions": {
            "inflation_rate": 0.03,
            "start_year": 2026,
            "retirement_year": 2046,
            "end_year": 2086,
        },
        "display_currency": "USD",
        "currencies": {"USD": 1.0, "HKD": 0.128, "AUD": 0.66},
        "people": [
            {
                "name": "Primary",
                "base_income": 100000.0,
                "base_income_currency": "USD",
                "annual_expense": 50000.0,
                "annual_expense_pre_retirement": 50000.0,
                "annual_expense_post_retirement": 0.0,
                "annual_expense_currency": "USD",
                "income_growth": 0.03,
                "tax_bracket": "US federal 2026",
                "accounts": [
                    {
                        "name": "Brokerage",
                        "balance": 200000.0,
                        "currency": "USD",
                        "return_rate": 0.08,
                        "return_rate_pre_retirement": 0.08,
                        "return_rate_post_retirement": 0.06,
                        "contribution_percent": 1.0,
                    }
                ],
            }
        ],
    }

    plan, migrated = persistence.load_plan_json(json.dumps(v1_payload))

    assert migrated is True
    person = plan.people[0]
    account = person.accounts[0]
    assert person.annual_expense_pre_retirement == 50000.0
    assert person.annual_expense_post_retirement == 0.0
    assert account.return_rate_pre_retirement == 0.08
    assert account.return_rate_post_retirement == 0.06
    assert account.cost_basis == 200000.0
    assert person.tax_regime is models.TaxRegimeId.US_FEDERAL_2026


def test_v1_migration_translates_legacy_ages_and_years() -> None:
    v1_payload = {
        "assumptions": {
            "inflation_rate": 0.03,
            "starting_year": 2030,
            "years": 20,
            "life_expectancy": 60,
        },
        "people": [
            {
                "name": "Primary",
                "current_age": 40,
                "retirement_age": 55,
                "base_income": 60000.0,
                "base_income_currency": "HKD",
                "annual_expense": 20000.0,
                "annual_expense_currency": "HKD",
                "tax_bracket": "Hong Kong salaries tax 2025/26",
                "accounts": [
                    {
                        "name": "Account",
                        "balance": 100000.0,
                        "currency": "HKD",
                        "return_rate": 0.05,
                    }
                ],
            }
        ],
    }

    plan, migrated = persistence.load_plan_json(json.dumps(v1_payload))

    assert migrated is True
    assert plan.assumptions.start_year == 2030
    assert plan.assumptions.retirement_year == 2045
    assert plan.assumptions.end_year == 2050
    assert plan.people[0].tax_regime is models.TaxRegimeId.HK_SALARIES_2025_26
    assert plan.people[0].accounts[0].return_rate_pre_retirement == 0.05
    assert plan.people[0].accounts[0].return_rate_post_retirement == 0.05


def test_v1_migration_without_life_expectancy_or_years_does_not_explode_end_year() -> None:
    v1_payload = {
        "assumptions": {
            "inflation_rate": 0.03,
            "starting_year": 2026,
        },
        "people": [
            {
                "name": "Primary",
                "current_age": 40,
                "retirement_age": 65,
                "accounts": [{"name": "A", "balance": 1000.0}],
            }
        ],
    }

    plan, migrated = persistence.load_plan_json(json.dumps(v1_payload))

    assert migrated is True
    assert plan.assumptions.start_year == 2026
    assert plan.assumptions.retirement_year == 2051
    assert plan.assumptions.end_year == constants.DEFAULT_END_YEAR
    assert plan.assumptions.end_year < 2200


def test_v1_migration_multi_person_uses_each_persons_retirement_offset() -> None:
    v1_payload = {
        "assumptions": {
            "inflation_rate": 0.03,
            "starting_year": 2026,
            "years": 40,
        },
        "people": [
            {"name": "Younger", "current_age": 30, "retirement_age": 65, "accounts": []},
            {"name": "Older", "current_age": 50, "retirement_age": 60, "accounts": []},
        ],
    }

    plan, migrated = persistence.load_plan_json(json.dumps(v1_payload))

    assert migrated is True
    # Older retires in 60 - 50 = 10 years (2036), not min(65,60) - min(30,50) = 30 years
    assert plan.assumptions.retirement_year == 2036
    assert plan.assumptions.end_year == 2066


def test_validate_plan_catches_invalid_configurations() -> None:
    base = constants.default_plan()

    bad_years = replace(
        base,
        assumptions=replace(base.assumptions, start_year=2050, retirement_year=2040, end_year=2030),
    )
    assert len(models.validate_plan(bad_years)) >= 2

    unknown_display_ccy = replace(base, display_currency="JPY")
    assert any("display_currency" in err or "JPY" in err for err in models.validate_plan(unknown_display_ccy))

    bad_fx = replace(base, currencies={"USD": 1.0, "HKD": 0.0, "AUD": 0.66})
    assert any("HKD" in err for err in models.validate_plan(bad_fx))

    bad_person_ccy = replace(
        base,
        people=(replace(base.people[0], base_income_currency="CHF"),),
    )
    assert any("CHF" in err for err in models.validate_plan(bad_person_ccy))

    bad_account = replace(
        base,
        people=(
            replace(
                base.people[0],
                accounts=(
                    replace(
                        base.people[0].accounts[0],
                        balance=-10.0,
                        cost_basis=-5.0,
                        currency="XYZ",
                        return_rate_pre_retirement=-1.0,
                        volatility_pre_retirement=-0.1,
                        contribution_percent=0.5,
                    ),
                ),
            ),
        ),
    )
    errors = models.validate_plan(bad_account)
    assert len(errors) >= 5

    zero_accounts_ok = replace(
        base,
        people=(replace(base.people[0], accounts=()),),
    )
    assert models.validate_plan(zero_accounts_ok) == []

    no_people = replace(base, people=())
    assert len(models.validate_plan(no_people)) >= 1

    bad_mc = replace(
        base,
        monte_carlo=models.MonteCarloConfig(enabled=True, num_simulations=0, target_success_rate=1.5, seed=1),
    )
    assert len(models.validate_plan(bad_mc)) >= 2


def test_currency_helpers_reject_missing_or_non_positive_rates() -> None:
    rates = {"USD": 1.0, "HKD": 0.128, "BAD": 0.0}

    with pytest.raises(ValueError):
        models.currency_to_usd(100.0, "JPY", rates)

    with pytest.raises(ValueError):
        models.usd_to_currency(100.0, "BAD", rates)
