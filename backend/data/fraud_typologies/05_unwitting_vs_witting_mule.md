# Typology 05: Unwitting Intermediary / Victim vs. Witting Money Mule

## Pattern Definition
Not every participant handling suspicious proceeds is a witting mule conspirator. Task-scam victims, misdirected freelance intermediaries, or compromised accounts require containment WITHOUT deceptive entrapment.

## Policy & Investigation Rule
- **CONFIDENT Witting Mule (`role = 'mule'`, `CONFIDENT_FRAUD`)**: Eligible for `HONEYPOT` shadow-routing capture to map downstream syndicates.
- **Unwitting Account (`role = 'unwitting'`)**: Must NEVER be placed in `HONEYPOT`; apply `LIEN` + mandatory verification (`STEPUP_CHALLENGE`) to protect funds while contacting account holder.
- **Innocent / Victim (`role in ('normal', 'victim')`)**: Never honeypotted; clear promptly on analyst verification.
