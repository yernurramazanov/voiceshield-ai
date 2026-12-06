# Local audio evaluation

The repository does not include audio. Keep approved samples and the manifest on the team's machine; do not commit recordings or upload private voices to a provider. Use only data whose license and collection terms permit this evaluation. Do not create synthetic speech by cloning an identifiable real person.

Create `evaluation/audio/manifest.jsonl` locally. Each line must be a JSON object with these fields:

```json
{"sample_id":"opaque-001","path":"samples/opaque-001.ogg","label":"real","split":"test","source":"dataset-name","condition":"codec-or-channel","consent_basis":"license-or-permission-reference"}
```

`label` is `real` or `synthetic`. `split` should be `train`, `dev`, or `test`. Paths are resolved relative to the manifest. Keep identifiers opaque and avoid names, usernames, or other personal data. The evaluator reads only the requested split, accepts files up to 20 MB, and writes aggregate metrics without paths or sample IDs.

Before reporting a test score, freeze the model revision, threshold, and test manifest. Split by speaker and original source recording; for synthetic samples, also avoid placing outputs from the same source voice or generator configuration in both development and test splits. Record the dataset version, license, labeling protocol, class balance, languages, codec/channel conditions, and limitations in a separate team-owned note. The code cannot verify those properties from audio alone.

Install FFmpeg and the optional model dependencies, then run from the repository root:

```powershell
python -m pip install -r requirements-audio.txt
python scripts/evaluate_audio.py --manifest evaluation/audio/manifest.jsonl --split test --output evaluation/audio/test-report.json
```

The first run may download the checksum-pinned model from its documented Hugging Face revision. The command requires a local approved dataset. No metric is claimed until it has been run on a frozen, labeled test split.

The reported EER is a discrete finite-sample estimate: it selects the observed threshold whose false-positive and false-negative rates are closest. Accuracy, precision, recall, F1, confusion matrix, and EER describe this supplied split only. The included third-party LCNN is research-only and is neither the team's own trained model nor a speaker-identity check.
