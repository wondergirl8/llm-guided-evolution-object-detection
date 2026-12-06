# Fresh seeds 3 and 4: fixed 50 epochs and loss curves

The user requested fresh reruns of g05_slot4_p01, seeds 3 and 4, with loss curves
and a fixed 50-epoch budget. The older patience-10 jobs checkpointed and exited
on USR1; their successor 7458409 is held, preserving their history. It is not
automatically released, to avoid concurrently rerunning the superseded seeds.
Other seeds are preserved in that workflow. This new run imports no weights.

Training: 152 official challenging-training sequences, step 5 (99,883 images).
Validation: the fixed held-out 20 sequences, step 10 (6,733 images). Width 1280,
batch 2, unchanged SGD/backbone/BatchNorm settings. Early stopping is disabled.
Both seeds train for all 50 epochs. The epoch-50 checkpoint is then evaluated
once on all 59 official challenging-test sequences, every released frame.

After each epoch, evaluate losses on both complete sampled partitions at the
same frozen checkpoint, using model.eval(), no gradients, no optimizer updates,
and deterministic per-sequence proposal sampling. Means weight each batch by
its image count. Log total loss and each component. These are evaluation-mode
checkpoint losses, not online training-batch loss or last-batch loss. Preserve
and verify model buffers; restore Python/NumPy/CPU/CUDA RNG afterward so monitoring
does not change SGD. Sequence loss caches are checkpoint/protocol keyed. Interrupted
SGD resumes its exact next batch; interrupted loss scoring resumes by sequence.

Retain training/validation mAP curves each epoch too. Output per seed:
loss_curves.json (totals and components), loss_curves.csv, loss_curves.png,
learning_curves.png/json (AP), loss_epochs/NNN/{training,validation}/ sequence loss
records, plus model.pt/training.pt and final test reports. Report failures honestly.
Each allocation is at most eight hours, with a pre-armed automatic successor and
at most two concurrent training GPUs in the new run.
