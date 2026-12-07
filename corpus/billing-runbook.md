# Billing export runbook
Job: billing-export
Status: current

## check | Compare the source and export schemas
Compare the input schema version and field names with the export mapping. Check the currency column and confirm that the mapper points to the field in the active source schema.

## recovery | Replay only the affected export window
After the mapping is corrected and validation succeeds, replay the affected export window using the original batch key. Leave previously published export windows in place.
