# Settlement rollup runbook
Job: settlement-rollup
Status: current

## check | Compare staging counts by settlement ID
Start by grouping the staging rows by settlement ID and comparing counts with the delivery ledger. Confirm whether the repeated IDs come from the same delivery before updating the published table.

## recovery | Rebuild the affected processing window
After deduplicating the repeated staging batch, rebuild only the affected processing window. Compare the resulting unique ID count with the delivery ledger before publishing.
