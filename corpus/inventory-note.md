# Inventory sync incident notes
Job: inventory-sync
Status: current

## note-alert | Alert behavior
A stale stock badge can remain visible while a feed is delayed. The badge is based on the last successful publication and does not by itself identify why an ingestion run failed.

## note-catalog | Scope of the update
This job updates stock quantities. The separate pricing feed owns product prices.
