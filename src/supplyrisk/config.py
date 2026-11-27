"""Central configuration: paths, seeds and the per-task dataset registry.

Every modelling decision that matters for leakage is declared here, with a
reason, so it can be audited (docs/leakage_audit.md) and enforced by tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
RESULTS = ROOT / "reports" / "results"
POWERBI = ROOT / "powerbi"
EXPORTS = POWERBI / "exports"
DOCS = ROOT / "docs"

SEED = 42
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train / validation / test, chronological

# Risk tiers on the model's predicted disruption probability (documented in README).
RISK_TIERS = {"Low": (0.0, 0.40), "Medium": (0.40, 0.70), "High": (0.70, 1.0001)}


@dataclass(frozen=True)
class Task:
    key: str
    name: str
    dataset: str
    question: str
    raw_path: Path
    target: str
    event_time: str
    simulated: bool
    categorical: tuple[str, ...]
    numeric: tuple[str, ...]
    # columns that must never be model features: {column: reason}
    leakage: dict[str, str] = field(default_factory=dict)
    dropped: dict[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


GLOBAL = Task(
    key="global",
    name="Shipment disruption",
    dataset="Global Supply Chain Risk & Logistics (2024–2026)",
    question="Will this shipment be disrupted?",
    raw_path=DATA_RAW / "global" / "global_supply_chain_risk_2026.csv",
    target="Disruption_Occurred",
    event_time="Date",
    simulated=True,  # dataset is published as synthetic on Kaggle
    categorical=("Origin_Port", "Destination_Port", "Transport_Mode", "Product_Category",
                 "Weather_Condition"),
    numeric=("Distance_km", "Weight_MT", "Fuel_Price_Index", "Geopolitical_Risk_Score",
             "Carrier_Reliability_Score"),
    leakage={
        "Lead_Time_Days": "Realised lead time: per-km lead time is ~2.4x higher for disrupted "
                          "shipments in every mode, i.e. it is measured after the outcome. Used only "
                          "to date when each shipment's outcome became known (Date + Lead_Time_Days).",
    },
    dropped={"Shipment_ID": "Row identifier, no predictive meaning."},
    notes=(
        "Weather_Condition timing is undocumented by the publisher. It is treated as the condition "
        "forecast at dispatch; a sensitivity run without it is reported (NB05).",
        "Every Hurricane shipment (990/990) is disrupted: a deterministic rule in the synthetic data.",
        "No supplier or carrier identifier exists; Carrier_Reliability_Score is a score, not an entity.",
    ),
)

DATACO = Task(
    key="dataco",
    name="Late delivery",
    dataset="DataCo Smart Supply Chain (Constante, Silva & Pereira, Mendeley Data, CC BY 4.0)",
    question="Will this order ship later than scheduled?",
    raw_path=DATA_RAW / "dataco" / "DataCoSupplyChainDataset.csv",
    target="Late_delivery_risk",
    event_time="order date (DateOrders)",
    simulated=False,
    categorical=("Type", "Shipping Mode", "Market", "Order Region", "Customer Segment",
                 "Department Name", "Category Name"),
    numeric=("Days for shipment (scheduled)", "Order Item Quantity", "Order Item Product Price",
             "Order Item Discount Rate", "Sales"),
    leakage={
        "Days for shipping (real)": "Actual shipping days; label is defined as real > scheduled.",
        "Delivery Status": "Encodes the label exactly (Late delivery <=> label 1).",
        "shipping date (DateOrders)": "Equals order date + real shipping days; known only after "
                                      "the outcome. Used only as the outcome-known timestamp.",
        "Order Status": "Current order state (CANCELED / SUSPECTED_FRAUD are always label 0); "
                        "not known at order time.",
        "Benefit per order": "Realised profit, booked after fulfilment.",
        "Order Profit Per Order": "Realised profit, booked after fulfilment.",
        "Order Item Profit Ratio": "Realised profit ratio, booked after fulfilment.",
        "Sales per customer": "Customer-level aggregate over the whole period (includes future orders).",
        "Product Status": "Stock status snapshot at extraction time, not at order time.",
    },
    dropped={
        "Customer Email": "PII (masked).", "Customer Password": "PII (masked).",
        "Customer Fname": "PII.", "Customer Lname": "PII.", "Customer Street": "PII.",
        "Customer Zipcode": "Quasi-identifier.", "Order Zipcode": "86% missing.",
        "Product Description": "100% missing.", "Product Image": "URL, no signal.",
        "Customer Id": "Identifier.", "Order Customer Id": "Identifier.", "Order Id": "Identifier.",
        "Order Item Id": "Identifier.", "Order Item Cardprod Id": "Identifier.",
        "Product Card Id": "Identifier (Product Name kept for analytics only).",
        "Category Id": "Duplicate of Category Name.", "Product Category Id": "Duplicate of Category Name.",
        "Department Id": "Duplicate of Department Name.",
        "Latitude": "Store location, not destination; not used as a feature.",
        "Longitude": "Store location, not destination; not used as a feature.",
        "Order Item Discount": "Collinear with discount rate x price.",
        "Order Item Total": "Collinear with Sales.", "Product Price": "Duplicate of item price.",
        "Customer City": "High cardinality; region/market kept.",
        "Customer State": "High cardinality.", "Customer Country": "Store country (2 values).",
        "Order City": "High cardinality.", "Order State": "High cardinality.",
        "Order Country": "164 values; Order Region kept instead.",
        "Product Name": "Kept for analytics, not a feature (catalogue changes in 2017).",
    },
    notes=(
        "Orders with Delivery Status 'Shipping canceled' (7,754) never shipped, so lateness is "
        "undefined; they are excluded from the modelling population and reported separately.",
        "Order volume halves from Oct 2017 and the product catalogue changes in 2017 Q2: the "
        "test period is a genuine distribution shift.",
    ),
)

CASRA = Task(
    key="casra",
    name="Next-day supplier high-disruption",
    dataset="CaSRA Supplier Disruption Prediction Dataset (Rahman & Rahman) — SIMULATED",
    question="Will this supplier be in a high-disruption state tomorrow?",
    raw_path=DATA_RAW / "casra" / "repo" / "Supplier_Disruption_LogTable_Coded.csv",
    target="high_next_day",  # derived; see notes
    event_time="date",
    simulated=True,
    categorical=("supplier",),
    numeric=("kg_score", "Em_Score", "twitter_alert", "weather_risk", "economic_risk", "geo_risk",
             "tech_risk", "downtime_hours"),
    leakage={
        "high_disruption_p (same day)": "Publisher-computed logistic formula of the same-row "
                                        "features (logit R^2 = 0.9994). Predicting it from those "
                                        "features is circular, so it is only used as the source of "
                                        "the next-day label and as a lagged history feature.",
    },
    notes=(
        "The dataset ships no binary label. Target = 1 if the supplier's high_disruption_p on day "
        "t+1 is at or above the TRAINING-period 75th percentile. All features are known at end of day t.",
        "Day-to-day autocorrelation of high_disruption_p is ~0 for every supplier, so only stable "
        "supplier-level differences are learnable. Small sample: 10 suppliers x 60 days.",
    ),
)

TASKS = {t.key: t for t in (GLOBAL, DATACO, CASRA)}

for _p in (DATA_INTERIM, DATA_PROCESSED, MODELS, FIGURES, RESULTS, EXPORTS, DOCS):
    _p.mkdir(parents=True, exist_ok=True)
