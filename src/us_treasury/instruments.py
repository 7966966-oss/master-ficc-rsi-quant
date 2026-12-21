"""US Treasury Futures Instrument Definitions (CME ZT / ZF / ZN / ZB) with realistic CTD specs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class USTInstrument:
    code: str
    cn_name: str
    cme_symbol: str
    tenor_years: float
    mod_duration: float              # Representative CME CTD Modified Duration at ~4% yield
    convexity: float                 # Representative CME CTD Convexity at ~4% yield
    yield_bid_ask_bp: float          # One-way yield bid-ask spread in bps
    annual_roll_drag_bps: float      # Annualized quarterly CME futures roll friction (bps, applied on |w|)
    contract_notional_usd: float     # CME standard futures contract face value (USD)
    unit_desc: str

    @property
    def one_way_cost_bps(self) -> float:
        # Clean price impact bps = yield bid-ask (bp) * modified duration
        return round(self.yield_bid_ask_bp * self.mod_duration, 4)


UST_INSTRUMENTS: tuple[USTInstrument, ...] = (
    USTInstrument(
        code="UST_2Y",
        cn_name="2年期美债期货 (CME ZT)",
        cme_symbol="ZT",
        tenor_years=2.0,
        mod_duration=1.90,
        convexity=4.2,
        yield_bid_ask_bp=0.25,
        annual_roll_drag_bps=4.0,
        contract_notional_usd=200_000.0,
        unit_desc="CME ZT 20万美元/手",
    ),
    USTInstrument(
        code="UST_5Y",
        cn_name="5年期美债期货 (CME ZF)",
        cme_symbol="ZF",
        tenor_years=5.0,
        mod_duration=4.35,
        convexity=21.0,
        yield_bid_ask_bp=0.25,
        annual_roll_drag_bps=5.0,
        contract_notional_usd=100_000.0,
        unit_desc="CME ZF 10万美元/手",
    ),
    USTInstrument(
        code="UST_10Y",
        cn_name="10年期美债期货 (CME ZN)",
        cme_symbol="ZN",
        tenor_years=10.0,
        mod_duration=6.85,           # Realistic CME ZN CTD (~6.5y-7.0y deliverable basket)
        convexity=54.0,
        yield_bid_ask_bp=0.25,
        annual_roll_drag_bps=6.0,
        contract_notional_usd=100_000.0,
        unit_desc="CME ZN 10万美元/手",
    ),
    USTInstrument(
        code="UST_30Y",
        cn_name="30年期超长美债期货 (CME ZB)",
        cme_symbol="ZB",
        tenor_years=30.0,
        mod_duration=12.80,          # Realistic CME ZB CTD (~15y-25y deliverable basket; UB is ~16y)
        convexity=195.0,
        yield_bid_ask_bp=0.40,
        annual_roll_drag_bps=8.0,
        contract_notional_usd=100_000.0,
        unit_desc="CME ZB 10万美元/手",
    ),
)

UST_CODES: tuple[str, ...] = tuple(i.code for i in UST_INSTRUMENTS)
UST_META_BY_CODE: dict[str, USTInstrument] = {i.code: i for i in UST_INSTRUMENTS}
