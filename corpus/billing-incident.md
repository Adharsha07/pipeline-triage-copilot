# Billing export incident review
Job: billing-export
Status: current

## diagnosis | Source currency alias changed
The incident review traced the missing currency to a source schema change. The source field was renamed from currency to invoice_currency while the export mapping still expected the old name.
