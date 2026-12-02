# Training configs: reserved location

Only .gitkeep is present. No trainer, learner loop, training schema, or loader consumes this directory.

There is no training config to load and no supported command to run. The directories algorithms/, rollouts/, rewards/, and checkpointing/ are not yet connected into a parameter-update pipeline.

A future training configuration should explicitly represent model/checkpoint identity, data selection, optimizer and schedule, batch dimensions, random seeds, save cadence, and device settings. Validate bounds before allocating large arrays or opening datasets. Keep architecture config in configs/model/ and do not silently copy it here.

Adding JSON to this directory alone will not start training; the loader, consumer, and tests must be implemented together.
