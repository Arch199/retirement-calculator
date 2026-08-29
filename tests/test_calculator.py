from app import TAX_BRACKETS, default_config, progressive_tax, project_retirement


def test_progressive_tax_uses_marginal_rates() -> None:
    brackets = [
        {"up_to": 10000.0, "rate": 0.10},
        {"up_to": 50000.0, "rate": 0.20},
        {"up_to": None, "rate": 0.30},
    ]

    assert progressive_tax(50000.0, brackets) == 9000.0
    assert progressive_tax(60000.0, brackets) == 12000.0
    assert progressive_tax(-1.0, brackets) == 0.0


def test_projection_includes_starting_year_and_configured_horizon() -> None:
    config = default_config()
    config["assumptions"]["years"] = 5
    config["assumptions"]["starting_year"] = 2030

    projection = project_retirement(config)

    assert len(projection) == 6
    assert projection.iloc[0]["Year"] == 2030
    assert projection.iloc[-1]["Year"] == 2035
    assert projection.iloc[0]["Portfolio"] == 250000.0


def test_sidebar_portfolio_scales_account_allocations() -> None:
    config = default_config()
    config["assumptions"]["current_portfolio"] = 100000.0
    config["assumptions"]["years"] = 0

    projection = project_retirement(config)

    assert projection.iloc[0]["Portfolio"] == 100000.0


def test_account_returns_are_applied_independently() -> None:
    config = default_config()
    config["assumptions"]["years"] = 1
    config["assumptions"]["base_income"] = 0.0
    config["assumptions"]["static_extra_income"] = 0.0
    config["assumptions"]["dividend_yield"] = 0.0
    config["people"][0]["accounts"] = [
        {"name": "Conservative", "balance": 100.0, "return": 0.0},
        {"name": "Growth", "balance": 100.0, "return": 0.10},
    ]
    config["assumptions"]["current_portfolio"] = 200.0

    projection = project_retirement(config)

    assert projection.iloc[1]["Portfolio"] == 210.0


def test_projection_converts_mixed_currency_accounts_to_display_currency() -> None:
    config = default_config()
    config["assumptions"]["years"] = 0
    config["assumptions"]["current_portfolio"] = 100.0
    config["assumptions"]["current_portfolio_currency"] = "USD"
    config["display_currency"] = "EUR"
    config["currencies"]["EUR"] = 2.0
    config["people"][0]["accounts"] = [
        {"name": "USD account", "balance": 50.0, "currency": "USD", "return": 0.0},
        {"name": "EUR account", "balance": 25.0, "currency": "EUR", "return": 0.0},
    ]

    projection = project_retirement(config)

    assert projection.iloc[0]["Portfolio"] == 50.0


def test_default_config_uses_supported_currency_defaults_and_tax_presets() -> None:
    config = default_config()

    assert set(config["currencies"]) == {"USD", "HKD", "AUD"}
    assert set(TAX_BRACKETS) == {"US federal 2026", "Hong Kong salaries tax 2025/26"}
    assert config["people"][0]["tax_bracket"] == "US federal 2026"
