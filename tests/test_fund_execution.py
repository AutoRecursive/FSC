import pytest

from fully_self_capitalism.research.fund_execution import FundFeeModel, SettlementLedger


def test_redemption_fee_depends_on_holding_days() -> None:
    fees = FundFeeModel()

    assert fees.redemption_rate(6) == 0.015
    assert fees.redemption_rate(7) == 0.005
    assert fees.redemption_rate(29) == 0.005
    assert fees.redemption_rate(30) == 0.0
    assert FundFeeModel(redemption_multiplier=2).redemption_rate(6) == 0.03


def test_redemption_cash_arrives_after_two_sessions() -> None:
    ledger = SettlementLedger(cash=0.0, settlement_days=2)

    fee = ledger.redeem(10_000, holding_days=30, session=4)

    assert fee == 0
    assert ledger.advance(5) == 0
    assert ledger.advance(6) == 10_000
    assert ledger.cash == 10_000


def test_c_share_service_fee_is_charged_daily() -> None:
    fees = FundFeeModel(annual_service_rate=0.004)

    assert fees.daily_service_fee(100_000) == pytest.approx(100_000 * 0.004 / 365.25)
