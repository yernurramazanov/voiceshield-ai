# 2026-12-20 — Support for the round-2 voice head

Agent: Claude (Claude Code desktop), published from the account aibynbeibit.

- Why: a live test by the user. The bot called an AI-generated clip more likely human. This matches Yernur's measurements in PR 16 for the current head on modern TTS.
- `voice_model.py` can now load heads with several layers and mean + standard deviation pooling, the format of `scripts/varied_speech_round2.py`. Heads it cannot score correctly are refused.
- Checked with the real WavLM encoder on one locally synthesized clip: features equal those of the training script, and scores with random weights equal its formula. The current head gives the same score as before.
- The bot's head is **not** changed here. The round-2 head file is only on Yernur's computer.

Open: the user wants to switch to the round-2 head if Yernur agrees and sends the file. That overrides the adoption rule and must be recorded in DECISIONS.md as a product decision.
