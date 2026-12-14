from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app
import models
import persistence


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_format_money_uses_actual_currency_code_and_no_dollar_sign() -> None:
    assert app.format_money(1_234_567.89, "HKD") == "HKD 1,234,568"
    assert app.format_money(5_000.0, "AUD") == "AUD 5,000"
    assert "$" not in app.format_money(100.0, "HKD")


def test_parse_money_input_parses_commas_and_rejects_invalid_strings() -> None:
    assert app.parse_money_input(" 1,234.50 ") == pytest.approx(1234.5)
    assert app.parse_money_input("2,000") == pytest.approx(2000.0)
    assert app.parse_money_input(42) == pytest.approx(42.0)

    for bad in ("abc", "6%", "", "   ", "nan", "inf"):
        with pytest.raises(ValueError):
            app.parse_money_input(bad)

    with pytest.raises(ValueError):
        app.parse_money_input("-5", min_value=0.0)


def test_chart_builders_produce_valid_altair_specs() -> None:
    det_df = pd.DataFrame(
        [
            {"Year": 2026, "Portfolio": 100_000.0},
            {"Year": 2027, "Portfolio": 110_000.0},
        ]
    )
    det_chart = app.build_deterministic_chart(det_df, currency="HKD", retirement_year=2027)
    det_spec = det_chart.to_dict()
    assert "layer" in det_spec
    assert any(
        layer.get("mark", {}).get("type") == "rule" or layer.get("mark") == "rule"
        for layer in det_spec["layer"]
    )

    grouped_df = pd.DataFrame(
        [
            {"Year": 2026, "Group": "A", "Portfolio": 50_000.0},
            {"Year": 2026, "Group": "B", "Portfolio": 50_000.0},
        ]
    )
    grouped_chart = app.build_deterministic_chart(
        grouped_df, currency="HKD", retirement_year=2026, group_by=True
    )
    assert "layer" in grouped_chart.to_dict()

    mc_df = pd.DataFrame(
        [
            {"Year": 2026, "P10": 80_000.0, "P25": 90_000.0, "P50": 100_000.0, "P75": 110_000.0, "P90": 120_000.0},
            {"Year": 2027, "P10": 85_000.0, "P25": 95_000.0, "P50": 110_000.0, "P75": 125_000.0, "P90": 140_000.0},
        ]
    )
    mc_chart = app.build_monte_carlo_chart(mc_df, det_df, currency="HKD", retirement_year=2027)
    mc_spec = mc_chart.to_dict()
    assert len(mc_spec["layer"]) >= 4


def test_app_boots_cleanly_with_real_defaults_and_nominal_toggle() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

    assert not at.exception
    metric_map = {m.label: m.value for m in at.metric}
    assert "Starting portfolio" in metric_map
    assert "Projected ending portfolio" in metric_map
    assert "Minimum required at retirement" in metric_map
    assert "Earliest safe retirement year" in metric_map
    assert metric_map["Starting portfolio"].startswith("HKD ")

    # Minimum required at retirement always differs between real and nominal when inflation != 0
    real_req = metric_map["Minimum required at retirement"]
    # Also move retirement year to a surviving year (2055) to verify ending portfolio changes too
    at.slider(key="g0_retirement_year").set_value(2055).run()
    assert not at.exception
    real_end = {m.label: m.value for m in at.metric}["Projected ending portfolio"]
    assert real_end.startswith("HKD ")

    at.radio(key="g0_display_units").set_value("Nominal (future) dollars").run()
    assert not at.exception
    nom_map = {m.label: m.value for m in at.metric}
    assert nom_map["Minimum required at retirement"] != real_req
    assert nom_map["Projected ending portfolio"] != real_end


def test_app_monte_carlo_toggle_and_target_success_slider() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not at.exception

    at.checkbox(key="g0_mc_enabled").check().run()
    assert not at.exception

    metric_labels = {m.label for m in at.metric}
    assert "Success rate" in metric_labels
    assert "Median ending portfolio" in metric_labels

    slider = at.slider(key="g0_mc_target_pct")
    slider.set_value(95).run()
    assert not at.exception
    assert at.session_state["plan"].monte_carlo.target_success_rate == pytest.approx(0.95)


def test_app_deleting_first_account_preserves_second_account_state() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not at.exception

    at.button(key="g0_add_acc_person-1").click().run()
    assert not at.exception

    accounts = at.session_state["plan"].people[0].accounts
    assert len(accounts) == 2
    second_id = accounts[1].id

    at.text_input(key=f"g0_a_{second_id}_name").set_value("Kept Brokerage").run()
    at.text_input(key=f"g0_a_{second_id}_balance").set_value("750,000").run()
    at.text_input(key=f"g0_a_{second_id}_cost_basis").set_value("500,000").run()
    at.number_input(key=f"g0_a_{second_id}_contrib_pct").set_value(100.0).run()
    assert not at.exception

    first_id = accounts[0].id
    at.button(key=f"g0_del_acc_{first_id}").click().run()
    assert not at.exception

    remaining_accounts = at.session_state["plan"].people[0].accounts
    assert len(remaining_accounts) == 1
    assert remaining_accounts[0].id == second_id
    assert remaining_accounts[0].name == "Kept Brokerage"
    assert remaining_accounts[0].balance == pytest.approx(750_000.0)
    assert remaining_accounts[0].cost_basis == pytest.approx(500_000.0)
    assert at.text_input(key=f"g0_a_{second_id}_name").value == "Kept Brokerage"


def test_app_single_year_horizon_and_add_remove_person() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not at.exception

    # Setting start_year == end_year must not crash the retirement year slider
    at.number_input(key="g0_end_year").set_value(2026).run()
    assert not at.exception

    # Add a person and remove them
    at.button(key="add_person_btn").click().run()
    assert not at.exception
    assert len(at.session_state["plan"].people) == 2

    second_person_id = at.session_state["plan"].people[1].id
    at.button(key=f"g0_del_person_{second_person_id}").click().run()
    assert not at.exception
    assert len(at.session_state["plan"].people) == 1


def test_app_retirement_withdrawal_strategy_and_tooltips() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not at.exception

    # Cost basis field must have an explanatory tooltip
    cost_basis_input = at.text_input(key="g0_a_account-1_cost_basis")
    assert cost_basis_input.help and "cost" in cost_basis_input.help.lower()

    # Post-retirement withdrawal strategy selector defaults to PER_PERSON and switches cleanly
    selector = at.selectbox(key="g0_withdrawal_strategy")
    assert "post-retirement" in (selector.label + " " + (selector.help or "")).lower()
    assert at.session_state["plan"].retirement_withdrawal_strategy is models.RetirementWithdrawalStrategy.PER_PERSON

    selector.set_value("Tax-optimal (shared household)").run()
    assert not at.exception
    assert at.session_state["plan"].retirement_withdrawal_strategy is models.RetirementWithdrawalStrategy.TAX_OPTIMAL


def test_app_save_plan_json_immediately_includes_latest_toggles_and_edits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[str] = []
    real_download_button = st.download_button

    def spy_download_button(*args: object, **kwargs: object) -> bool:
        data = kwargs.get("data")
        if data is None and len(args) >= 2:
            data = args[1]
        if isinstance(data, str):
            captured_payloads.append(data)
        return real_download_button(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(st, "download_button", spy_download_button)

    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not at.exception

    # Toggle withdrawal strategy and immediately inspect exported JSON (single rerun!)
    captured_payloads.clear()
    at.selectbox(key="g0_withdrawal_strategy").set_value("Tax-optimal (shared household)").run()
    assert not at.exception
    assert captured_payloads, "Expected Save plan as JSON download button to render"
    exported_dict = json.loads(captured_payloads[-1])
    assert exported_dict["retirement_withdrawal_strategy"] == "tax_optimal"

    # Toggle Monte Carlo on and immediately inspect exported JSON (single rerun!)
    captured_payloads.clear()
    at.checkbox(key="g0_mc_enabled").check().run()
    assert not at.exception
    exported_dict = json.loads(captured_payloads[-1])
    assert exported_dict["monte_carlo"]["enabled"] is True

    # Edit account balance and immediately inspect exported JSON (single rerun!)
    captured_payloads.clear()
    at.text_input(key="g0_a_account-1_balance").set_value("2,500,000").run()
    assert not at.exception
    loaded_plan, migrated = persistence.load_plan_json(captured_payloads[-1])
    assert migrated is False
    assert loaded_plan == at.session_state["plan"]
    assert loaded_plan.people[0].accounts[0].balance == pytest.approx(2_500_000.0)


def test_max_expense_chart_builder_deterministic_mc_and_empty() -> None:
    import math

    det_df = pd.DataFrame(
        [
            {"Retirement year": 2026, "Max annual expense": 100_000.0, "Configured annual expense": 300_000.0},
            {"Retirement year": 2027, "Max annual expense": 150_000.0, "Configured annual expense": 300_000.0},
            {"Retirement year": 2028, "Max annual expense": 220_000.0, "Configured annual expense": 300_000.0},
            {"Retirement year": 2029, "Max annual expense": 350_000.0, "Configured annual expense": 300_000.0},
        ]
    )
    det_chart = app.build_max_expense_chart(det_df, currency="HKD", retirement_year=2028)
    det_spec = det_chart.to_dict()
    assert "layer" in det_spec
    assert any(
        layer.get("mark", {}).get("type") == "rule" or layer.get("mark") == "rule"
        for layer in det_spec["layer"]
    )

    # Vertical rule should be omitted when retirement_year is outside the zoomed range
    zoomed_df = det_df[det_df["Retirement year"] >= 2028]
    zoomed_chart = app.build_max_expense_chart(zoomed_df, currency="HKD", retirement_year=2026)
    zoomed_spec = zoomed_chart.to_dict()
    assert not any(
        layer.get("mark", {}).get("type") == "rule" or layer.get("mark") == "rule"
        for layer in zoomed_spec["layer"]
    )

    mc_df = pd.DataFrame(
        [
            {"Retirement year": 2026, "Max annual expense": 80_000.0, "Configured annual expense": 300_000.0},
            {"Retirement year": 2027, "Max annual expense": 120_000.0, "Configured annual expense": 300_000.0},
            {"Retirement year": 2028, "Max annual expense": 180_000.0, "Configured annual expense": 300_000.0},
            {"Retirement year": 2029, "Max annual expense": 290_000.0, "Configured annual expense": 300_000.0},
        ]
    )
    mc_chart = app.build_max_expense_chart(
        det_df,
        currency="HKD",
        retirement_year=2028,
        mc_df=mc_df,
        target_success_rate=0.90,
    )
    mc_spec = mc_chart.to_dict()
    assert len(mc_spec["layer"]) >= 4

    empty_df = pd.DataFrame(
        [
            {"Retirement year": 2026, "Max annual expense": math.nan, "Configured annual expense": 300_000.0},
            {"Retirement year": 2027, "Max annual expense": math.nan, "Configured annual expense": 300_000.0},
        ]
    )
    empty_chart = app.build_max_expense_chart(empty_df, currency="HKD", retirement_year=2026)
    assert "layer" in empty_chart.to_dict()


def test_app_renders_max_expense_graph_and_range_slider() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not at.exception

    subheaders = [s.value for s in at.subheader]
    assert "Maximum sustainable post-retirement expenses" in subheaders

    range_slider = at.slider(key="g0_max_exp_year_range")
    assert range_slider.value == (2026, 2086)

    range_slider.set_value((2030, 2055)).run()
    assert not at.exception
    assert at.slider(key="g0_max_exp_year_range").value == (2030, 2055)

    at.radio(key="g0_display_units").set_value("Nominal (future) dollars").run()
    assert not at.exception

    at.checkbox(key="g0_mc_enabled").check().run()
    assert not at.exception

    # Single-year horizon must not crash the retirement-year range slider
    at.number_input(key="g0_end_year").set_value(2026).run()
    assert not at.exception



