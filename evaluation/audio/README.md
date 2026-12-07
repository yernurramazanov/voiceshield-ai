# Local audio evaluation

The repository does not include audio. Keep approved samples and the manifest on the team's machine; do not commit recordings or upload private voices to a provider. Use only data whose license and collection terms permit this evaluation. Do not create synthetic speech by cloning an identifiable real person.

Create `evaluation/audio/manifest.jsonl` locally. Each line must be a JSON object with these fields:

```json
{"sample_id":"opaque-001","path":"samples/opaque-001.ogg","label":"real","split":"test","source":"dataset-name","condition":"codec-or-channel","consent_basis":"license-or-permission-reference","speaker_group_id":"opaque-speaker-01","source_group_id":"opaque-source-01"}
{"sample_id":"opaque-002","path":"samples/opaque-002.ogg","label":"synthetic","split":"test","source":"dataset-name","condition":"codec-or-channel","consent_basis":"license-or-permission-reference","speaker_group_id":"opaque-speaker-02","source_group_id":"opaque-source-02","generator_group_id":"opaque-generator-01"}
```

`label` is `real` or `synthetic`. `split` should be `train`, `dev`, or `test`. Paths are resolved relative to the manifest. Keep identifiers opaque and avoid names, usernames, or other personal data. The evaluator reads only the requested split, accepts files up to 20 MB, and writes aggregate metrics without paths or sample IDs. `speaker_group_id` and `source_group_id` should be stable opaque IDs on every row; `generator_group_id` is required on synthetic rows. These let the audit detect groups shared across splits without printing the IDs.

Before reporting a test score, freeze the model revision, threshold, and test manifest. Split by speaker and original source recording; for synthetic samples, also avoid placing outputs from the same source voice or generator configuration in both development and test splits. Record the dataset version, license, labeling protocol, class balance, languages, codec/channel conditions, and limitations in a separate team-owned note. The manifest audit checks declared group IDs only; it cannot verify that the labels or IDs match the audio.

One public candidate is the official [ASVspoof 2021 DF evaluation set](https://www.asvspoof.org/index2021.html). Its data is released under ODC-By, but the full Zenodo set is 34.5 GB in four archives, so this project does not download it automatically. Use the official keys and source maps to document labels and check overlap with ASVspoof 2019 before making a generalization claim. No ASVspoof audio is currently included in the repository.

Install FFmpeg and the optional model dependencies, then run from the repository root:

```powershell
python -m pip install -r requirements-audio.txt
python scripts/audit_audio_manifest.py --manifest evaluation/audio/manifest.jsonl
python scripts/evaluate_audio.py --manifest evaluation/audio/manifest.jsonl --split test --output evaluation/audio/test-report.json
```

The audit exits nonzero until applicable speaker, source-group, and synthetic-generator IDs are complete and disjoint across splits. The first evaluation run may download the checksum-pinned model from its documented Hugging Face revision. The command requires a local approved dataset. No metric is claimed until it has been run on a frozen, labeled test split.

The reported EER is a discrete finite-sample estimate: it selects the observed threshold whose false-positive and false-negative rates are closest. Accuracy, precision, recall, F1, confusion matrix, and EER describe this supplied split only. The included third-party LCNN is research-only and is neither the team's own trained model nor a speaker-identity check.

