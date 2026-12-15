# Typology 02: Layered Cross-Bank Mule Chain (A -> B -> C -> D)

## Pattern Definition
Proceeds move rapidly across independent banking institutions (e.g., SBI -> AXIS -> IOB -> SBI) across 3+ hops to obscure audit lineage and delay seizure.

## Key Telemetry Indicators
- Rapid pass-through interval (`avg_pass_through_seconds` under 300s between incoming credit and onward debit)
- Progressive amount attenuation (90-98% forwarded per hop minus mule commission)
- Channel switching across hops (`IMPS -> UPI -> NEFT`)
- Cumulative noisy-OR chain score monotonically rising along downstream hops
