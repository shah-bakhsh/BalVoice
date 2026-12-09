# BalVoice

Balochi speech research tools and model adaptation, with Arabic-first ASR and explicit evidence for each released capability. This project preserves the original recordings and separates training, validation and final test data using connected speaker/audio groups and transcript leakage exclusions.

**Public experimental speech research release — v0.1.1.** ASR and both TTS training runs completed on the existing Linux server. All three adapters are public. On the frozen 479-record test partition, Whisper-small adaptation reduced CER from 48.54% to 25.05% and WER from 95.83% to 61.65%. ASR requires transcript review. The two TTS checkpoints are public research previews with failed generated-speech intelligibility checks. See [PROGRESS.md](PROGRESS.md), [evaluation reports](reports/) and [training operations](docs/TRAINING.md).

**Voice-quality follow-up:** the owner's [six-clip listening review](reports/native_listening_feedback_v1.json) found natural references and a target-mel reconstruction understandable, while generated speech was not understandable and had unclear voices. Cache and trained-head dispatch checks did not reveal an inference defect. A [bounded private training comparison](docs/superpowers/plans/2026-12-09-tts-generation-pilot.md) investigates generation from text. Its candidates need listening review; they do not replace the public weights or establish improved speech quality.

The [100-update pilot results](reports/tts_generation_pilot_v1.json) are negative: both continuations have worse generation proxies and more capped outputs than the unchanged parent on the four declared prompts. Neither candidate was promoted. Small improvements in mel loss did not establish better speech.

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
- BalTTS uses 11,135 eligible pairs from two provided voice groups: 8,891 training, 1,106 validation and 1,138 test. These are known-voice, unseen-prompt partitions; speaker identity and consistency are unverified. ASR holdouts are excluded.
- Larger ASR, learned G2P, conversation and Studio releases remain pending their own compute, data and evaluation checks. No pronunciation labels or validated conversational generator were supplied.
- Whisper has no Balochi language token. Valid upstream conditioning is selected on validation data; it does not certify the recognized language.
- No native-reviewed benchmark, MOS, perfect accuracy, direct Latin speech training or general conversational ability is claimed.

Model and dataset licenses are separate from the original project code. Publication receipts identify exact revisions and the associated inference and artifact checks.

## Inference and release scope

Public models: [BalASR-Small](https://huggingface.co/shah-bakhsh/BalASR-Small), [BalTTS](https://huggingface.co/shah-bakhsh/BalTTS) (research preview), and [BalTTS-Multispeaker](https://huggingface.co/shah-bakhsh/BalTTS-Multispeaker) (research preview). Each has a v0.1.1 tag and expanded [model card](docs/model_cards/). See the [release report](reports/FINAL_RELEASE_REPORT.md) and [exact revisions](reports/publication_receipts.json).

Each model export includes a standalone [inference example](examples/inference.py), its trained safetensors adapter, local processor/tokenizer, pinned base configuration and actual evaluation. Base weights are downloaded separately. Follow the model card's installation and download instructions; inputs longer than 30 seconds must be split before ASR inference.

This release covers dataset preparation, ASR/TTS adaptation, checkpointing, evaluation and model export. FastAPI, Studio, larger ASR, learned G2P, validated Latin speech and conversation are not implemented or released. No existing OCR, text-model or robot-command repository is overwritten.
