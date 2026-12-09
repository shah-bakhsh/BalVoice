---
language:
- bal
license: apache-2.0
base_model: openai/whisper-small
base_model_relation: adapter
pipeline_tag: automatic-speech-recognition
library_name: peft
tags:
- balvoice
- balochi
- arabic-script
- lora
- experimental
---
# BalASR-Small

Balochi speech-to-text research adapter based on OpenAI Whisper-small, with Arabic-script output evaluated on held-out recordings.

**Release: v0.1.1 — public experimental ASR.** The model improves over its fixed base in the measured test, but still makes substantial transcription errors. Review generated transcripts before using them.

## Measured results

All 479 frozen test recordings were scored. Lower error is better.

| Model | Character error rate | Word error rate |
|---|---:|---:|
| BalASR-Small | 25.05% | 61.65% |
| Fixed unadapted Whisper-small | 48.54% | 95.83% |

Strict scoring preserves letters, punctuation, case and joining marks; CER includes spaces. Two capped predictions remain scored. Evaluation also includes all 1,349 validation recordings. Full edit counts, dialect/script breakdowns and timing are in evaluation.json.

## Training and supported scope

| Item | Recorded value |
|---|---|
| Architecture | Whisper-small with original rank-16 q/v LoRA |
| Training recordings | 11,397 |
| Training audio | 12.4154 measured hours |
| Optimizer updates | 2,000; completed the predefined validation early-stopping schedule |
| Selected checkpoint | step_0001200, selected by validation loss |
| Validation selection | Deterministic 64-record subset; test scores did not select checkpoints |
| Conditioning | Urdu decoder conditioning; Whisper has no Balochi language token |
| Evaluated output | Arabic-script Balochi; Latin speech remains unvalidated |

Training is Southern, validation is an Eastern aggregate source label, and test is predominantly Southern/Western with only four Eastern examples. These proportions limit dialect-wide claims. Speaker-group and transcript/audio protections do not establish independently verified natural-person separation.

## Quick start

Use an isolated Python environment on Linux. Install FFmpeg for ASR audio decoding. The base weights download separately; allow enough RAM and disk for the base model and adapter. Inference was tested on the existing Linux CPU server with Torch 2.14.1+cu126, Transformers 5.20.2, PEFT 0.21.2 and four CPU threads.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install huggingface_hub
    python -c 'from huggingface_hub import snapshot_download; snapshot_download("shah-bakhsh/BalASR-Small", revision="v0.1.1", local_dir="BalASR-Small")'
    python -m pip install -r BalASR-Small/requirements.txt
    python BalASR-Small/inference.py BalASR-Small --audio /path/to/clip.wav

Public downloads require no account approval. For reproducibility, keep the v0.1.1 tag or record its exact commit. Run the bundled inference.py example to load the local processor and trained adapter onto the recorded base revision. CPU inference can be slow; latency and memory depend on the machine.

## Input and use

The example accepts a nonempty audio file up to 25 MiB and 30 seconds, decodes it to 16 kHz mono with FFmpeg, then returns the transcript and generation-cap metadata. Split longer recordings first; oversized inputs fail rather than silently losing audio.

Suitable current uses include research comparisons and draft transcripts with human correction. The model does not provide translation, conversation, a verified language detector, diarization or validated Latin transcription. There is no independently native-reviewed benchmark certification.

## Files and verification

| File | Purpose |
|---|---|
| adapter_model.safetensors | Trained LoRA weights and, for TTS, the trained text/acoustic modules |
| adapter_config.json | Adapter architecture |
| release.json | Base revision, model settings, artifact hashes and publication status |
| evaluation.json | Original measured validation/test results |
| training.json | Frozen training settings and provenance hashes |
| verification.json | Loading, trained-tensor and inference evidence |
| inference.py / requirements.txt | Standalone loading example and runtime dependencies |
| Processor/tokenizer files | Exact text/audio preprocessing artifacts |
| SOURCE_CREDITS.md / LICENSE | Attribution and license information |

The original trained exports and exact Hub downloads passed standalone inference in a separate server environment. That environment inherited the existing shared Torch installation and pinned public base cache, with isolated PEFT/SentencePiece and no training-source PYTHONPATH. ASR reproduced three selected-checkpoint predictions; TTS generated finite, bounded audio for each included voice. These are inference mechanics checks. Native intelligibility and speaker consistency are separate questions.

v0.1.1 updates documentation and public access to the existing validation-selected checkpoints. Training weights, tokenizer, loader and measured evaluation are unchanged. The original evaluation file retains the status flags recorded at training time; release.json separately records current publication status.

## Data, attribution and permissions

Source: the supplied Balochi Academy NLP / Thaheer Production speech archive, whose provider metadata declares CC BY 4.0. Source archive SHA256: 00d9a4ee337f2300b4e2775276c2455bb5eb96b8bf7af065eb4fa1b4079e1915.

Preparation retained 13,459 decodable, deduplicated recordings / 15.2804 measured hours before further split-text exclusions. ASR partitions contain 11,397 train, 1,349 validation and 479 test recordings. The original source task label was ASR. The owner separately attested that the recorded people agreed to synthetic-voice training and publication; signed documents and natural-person identities were not independently inspected.

Raw recordings, original personal metadata, private mappings, consent records and optimizer files are excluded. Supplied account labels are not verified natural-person identities. An unpaired Latin text collection was not counted as supervised Latin speech.

Base: [openai/whisper-small](https://huggingface.co/openai/whisper-small), revision 973afd24965f72e36ca33b3055d56a652f456b4d. The adapter release uses Apache 2.0; base weights and source data retain their own terms. Original adaptation and engineering: Shah Bakhsh / ZÁNTIRA, 2026. Full credits are in SOURCE_CREDITS.md.

## Related work and citation

[Code, training and evaluation reports](https://github.com/shah-bakhsh/BalVoice) · [BalASR-Small](https://huggingface.co/shah-bakhsh/BalASR-Small) · [BalTTS](https://huggingface.co/shah-bakhsh/BalTTS) · [BalTTS-Multispeaker](https://huggingface.co/shah-bakhsh/BalTTS-Multispeaker)

Cite Shah Bakhsh / ZÁNTIRA, BalVoice experimental Balochi speech adaptation (2026), this model's exact commit, and the original Whisper or SpeechT5 publication with the pinned upstream revision. No state-of-the-art, production readiness or perfect-accuracy claim is made.
