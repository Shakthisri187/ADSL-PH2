# Typology 03: Circular Round-Tripping & Shadow Ring Loops

## Pattern Definition
Funds depart an originating entity through 2+ intermediate mule accounts across banks and loop back toward an affiliated origin account (`A -> B -> C -> A`), often used for artificial turnover or wash layering.

## Key Telemetry Indicators
- Simple directed cycles (`len >= 3`) in `cross_bank_edges UNION shadow_edges`
- High reciprocity / cycle density on the 2-3 hop ego-subgraph
- Honeypot diversion of intermediary `B` reveals onward `SHADOW_ROUTED` loop continuation in `shadow_edges`
