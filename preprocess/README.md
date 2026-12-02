# Multimodal preprocess → compact packet → model / EpiDebug

Raw **video / audio / images / text / sensors** are too large for any context window.
This package **ingests** them, produces a **bounded** `CompactMultimodalPacket`, then:

1. Feeds embeddings + short text into the VLA / WAM
2. Drops a packet into `deploy/epidebug_inbox/` for the EpiDebug process

```powershell
python scripts/mm_ingest_demo.py --image calib_images/frame_0001.jpg --text "Pick up the red cube."
python scripts/run_generalize_train.py --smoke
```
