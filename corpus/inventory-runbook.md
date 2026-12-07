# Inventory sync runbook
Job: inventory-sync
Status: current

## check | Check the supplier feed heartbeat
Start by checking the supplier feed heartbeat. Compare its latest arrival time with the 07:00 UTC delivery target. A stale heartbeat is a clue that the feed was unavailable.

## recovery | Use the existing checkpoint
After the feed becomes reachable, resume the inventory sync from the last committed checkpoint. Keep the existing watermark to avoid replaying already committed inventory changes.
