# Settlement rollup execution record
Job: settlement-rollup
Status: current

## observation | Merge stopped on duplicate keys
The settlement rollup halted its merge after seeing repeated settlement IDs in the staging batch. The rollup left the previously published table in place.

## note-batch | Stage arrival count
The staging manifest received two batches for the same fixture processing window. The manifest alone does not determine whether any settlement ID appears in both batches.
