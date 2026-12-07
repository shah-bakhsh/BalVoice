# BalVoice

Balochi speech research tools and model adaptation, with Arabic-first ASR and explicit evidence for each released capability. This project preserves the original recordings and separates training, validation and final test data using connected speaker/audio groups and transcript leakage exclusions.

**Work in progress. No final BalVoice model is released yet.** Full Whisper-small adaptation was launched on11,397recordings after data checks, a tiny/small baseline comparison, and real checkpoint tests. TwoCPUepochs are projected roughly42hours. Current progress retrieval is blocked by the local connection to Jupyter; completion is unverified. A separate Whisper-tiny diagnostic passed16optimizerupdates and adapter reload. See [PROGRESS.md](PROGRESS.md).

## Data

The supplied speech ZIP has14,055metadatarecords and13,637availableaudiofiles.418missingreferences,140decodefailuresand38duplicates were excluded.13,459recordings/15.2804measuredhours remain before234split-text exclusions. The frozen split has11,397training,1,349validationand479testrecordings.17provided speakerlabels are not17verified natural people. A separate Latin text collection has no paired audio and is not counted as supervised speech data.

The provider declares CC BY4.0. The user attests that the recorded people agreed to synthetic-voice training and publication. Signed consent documents and person identities have not been independently inspected. Private source recordings, original names, HMAC keys, references and predictions are excluded from Git. See [the license audit](docs/LICENSE_AUDIT.md).

## Run the tools

Use Python3.11ornewer and FFmpeg on Linux. Keep working data outside the source checkout or under its ignored `private/` directory.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
pytest
python -m balvoice.datasets.intake --archive /path/to/source.zip --private-output private/intake --report private/intake_report.json
python -m balvoice.datasets.prepare --archive /path/to/source.zip --private private/intake --output private/processed --workers 4
```

Training dependencies are optional: `pip install -e '.[training]'`. Do not replace or upgrade an existing shared Torch installation blindly. The tested server usesTorch2.14.1+cu126 onCPU, Transformers5.20.2 andPEFT0.21.2. Its CUDA driver currently fails initialization.

`BALVOICE_REAL_MODEL_TEST=1 pytest` additionally downloads the fixed official Whisper-tiny base and verifies a real update, adapter reload, and optimizer/RNG checkpoint continuation. This requires server memory and network access.

## Scope and current limits

- Original Whisper adaptation is attributed to its exact upstream revision; a stock model is never relabeled as trained BalVoice.
- Larger ASR, TTS, learnedG2P, conversation and Studio releases remain pending their own training, data and evaluation checks.
- Whisper has no Balochi language token. Valid upstream conditioning is selected on validation data; it does not certify the recognized language.
- No native-reviewed benchmark, MOS, perfect accuracy, direct Latin speech training or general conversational ability is claimed.

Model and dataset licenses are separate from the original project code. Publication receipts will identify exact revisions and clean inference checks for each release.
