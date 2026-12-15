# Typology 01: Smurfing & Multi-Recipient Fan-Out

## Pattern Definition
Smurfing splits a large illicit sum into multiple smaller transfers across short intervals (typically 5-60 minutes) to sub-threshold recipients, evading fixed-amount alerts.

## Key Telemetry Indicators
- Elevated short-window outgoing count (`tx_count_24h` / 1h burst)
- High `fan_out_unique` with newly introduced counterparties (`recipient_is_new = true`)
- Repeated near-uniform transfer sizes (e.g., INR 9,500 - 49,000 splits) across IMPS/UPI
- Legitimate contrast: Payroll distribution (hard negative) repeats on fixed monthly cadence to stable employee beneficiaries with established histories.
