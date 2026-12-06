# Session note — local audio evaluation harness

Resumed VoiceShield AI from the shared conversation. The local project folder from that conversation was not present in this workspace, so I cloned the public repository at `62d0961` into `work/VoiceShieldAI`, then moved the working copy to `outputs/VoiceShieldAI` for the user.

Added an audio evaluation CLI and instructions for a local JSONL manifest. The CLI requires both real and synthetic labels in the requested split, limits each encoded file to 20 MB, loads the pinned LCNN, and reports aggregate metrics without paths or sample IDs. Documented the need to separate speakers, source recordings, and synthetic generation conditions across splits.

No audio dataset was available, so I did not run the detector or claim performance. Tests were not run. After the user authorized publication, I pushed the changes to `codex/audio-evaluation-harness` and opened draft PR #1; `main` was not changed.
