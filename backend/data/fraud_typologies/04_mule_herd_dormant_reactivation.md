# Typology 04: Dormant Account Reactivation & Mule Herd

## Pattern Definition
Previously dormant retail or low-activity accounts suddenly exhibit synchronized high-velocity inflows and outflows across shared devices or IP clusters.

## Key Telemetry Indicators
- Account with prior low cadence (`is_dormant = true` or < 2 tx/month baseline) suddenly surging
- Shared `device_fingerprint` or device prefix appearing across disparate customer KYC profiles
- High `device_match` positive evidence score pushing Bayesian mule belief higher
