---
language:
- bal
license: mit
base_model: microsoft/speecht5_tts
base_model_relation: adapter
pipeline_tag: text-to-speech
library_name: peft
tags:
- balvoice
- balochi
- arabic-script
- lora
- experimental
---
# BalTTS-Multispeaker

Balochi text-to-speech research adapter based on Microsoft SpeechT5, trained with Arabic-script text and two permitted pseudonymous voice groups.

**Release: v0.1.1 — public research preview. Generated-speech intelligibility checks failed.** Loading and bounded waveform generation work, but this checkpoint does not yet establish a usable Balochi speaking voice. It is public at the owner's request to support inspection and reproducible research.

## What was trained

The adaptation learns Balochi character embeddings with explicit word-space preservation, rank-16 attention LoRA, the acoustic postnet and voice-group vectors. This is the multispeaker parent run.

| Item | Recorded value |
|---|---|
| Training pairs | 8,891 |
| Training audio | 9.7366 measured hours |
| Validation / test pairs | 1,106 / 1,138 |
| Completed epochs / optimizer updates | 2 / 2,224 |
| Selected checkpoint | step_0002100 |
| Voice IDs | voice_01, voice_02 |
| Text profile | Arabic-script Balochi; Latin speech remains unvalidated |

## Measured quality

| Full held-out test | Mel loss, lower is better |
|---|---:|
| Trained checkpoint | 0.668282 |
| Initializer: unadapted SpeechT5 with identical new-character initialization | 5.027625 |

Improved mel loss did not establish intelligible generated speech. The separate synthesis checks used 16 held-out prompts and a fixed, unadapted Whisper-small as a limited proxy:

| Input to proxy ASR | CER ratio | WER ratio |
|---|---:|---:|
| Generated speech | 1.796848 | 1.865079 |
| Natural reference speech | 1.288967 | 1.706349 |

Ratios are error counts divided by reference counts and can exceed 1 because of insertions. The proxy is not a native listening score and also struggles with some natural recordings. 16 of 16 generated waveforms passed the finite/length screen; 3 reached the generation cap. Valid waveforms do not establish intelligibility. Native MOS is unavailable, speaker consistency is unverified, and one held-out input has an unknown character.

## Quick start

Use an isolated Python environment on Linux. Install FFmpeg for ASR audio decoding. The base weights download separately; allow enough RAM and disk for the base model and adapter. Inference was tested on the existing Linux CPU server with Torch 2.14.1+cu126, Transformers 5.20.2, PEFT 0.21.2 and four CPU threads.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install huggingface_hub
    python -c 'from huggingface_hub import snapshot_download; snapshot_download("shah-bakhsh/BalTTS-Multispeaker", revision="v0.1.1", local_dir="BalTTS-Multispeaker")'
    python -m pip install -r BalTTS-Multispeaker/requirements.txt
    python BalTTS-Multispeaker/inference.py BalTTS-Multispeaker --text "بلوچی زبان" --voice voice_01 --output speech.wav

Public downloads require no account approval. For reproducibility, keep the v0.1.1 tag or record its exact commit. Run the bundled inference.py example to load the local processor and trained adapter onto the recorded base revision. CPU inference can be slow; latency and memory depend on the machine.

Choose voice_01 or voice_02 with the --voice option. These are provided recording groups, not independently verified person identities.


## Limits and research use

The loader accepts up to 300 normalized text characters and rejects unknown tokens. Output is bounded to approximately 15 seconds. The SpeechT5 base and HiFi-GAN vocoder are obtained at the exact revisions in release.json. New adapter and voice-vector weights use safetensors; the official pinned base tensor files use Torch's restricted weights-only loader.

Use this checkpoint to investigate adaptation, alignment, acoustic generation and failure cases. Reliable assistive speech, voice identity, native naturalness, Latin pronunciation and production deployment are unvalidated. No speech translation, conversational assistant or pronunciation model is included.

TTS evaluation holds out normalized prompts within known provided voice groups. All ASR validation/test recordings were excluded. This is not unseen-speaker evaluation, and no native listening review has occurred.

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

The TTS package also contains speaker_vectors.safetensors with the permitted pseudonymous voice-group vectors.

The original trained exports and exact Hub downloads passed standalone inference in a separate server environment. That environment inherited the existing shared Torch installation and pinned public base cache, with isolated PEFT/SentencePiece and no training-source PYTHONPATH. ASR reproduced three selected-checkpoint predictions; TTS generated finite, bounded audio for each included voice. These are inference mechanics checks. Native intelligibility and speaker consistency are separate questions.

v0.1.1 updates documentation and public access to the existing validation-selected checkpoints. Training weights, tokenizer, loader and measured evaluation are unchanged. The original evaluation file retains the status flags recorded at training time; release.json separately records current publication status.

## Data, attribution and permissions

Source: the supplied Balochi Academy NLP / Thaheer Production speech archive, whose provider metadata declares CC BY 4.0. Source archive SHA256: 00d9a4ee337f2300b4e2775276c2455bb5eb96b8bf7af065eb4fa1b4079e1915.

Preparation retained 13,459 decodable, deduplicated recordings / 15.2804 measured hours before further split-text exclusions. ASR partitions contain 11,397 train, 1,349 validation and 479 test recordings. The original source task label was ASR. The owner separately attested that the recorded people agreed to synthetic-voice training and publication; signed documents and natural-person identities were not independently inspected.

Raw recordings, original personal metadata, private mappings, consent records and optimizer files are excluded. Supplied account labels are not verified natural-person identities. An unpaired Latin text collection was not counted as supervised Latin speech.

Base: [microsoft/speecht5_tts](https://huggingface.co/microsoft/speecht5_tts), revision 30fcde30f19b87502b8435427b5f5068e401d5f6. The adapter release uses MIT; base weights and source data retain their own terms. Original adaptation and engineering: Shah Bakhsh / ZÁNTIRA, 2026. Full credits are in SOURCE_CREDITS.md.

## Related work and citation

[Code, training and evaluation reports](https://github.com/shah-bakhsh/BalVoice) · [BalASR-Small](https://huggingface.co/shah-bakhsh/BalASR-Small) · [BalTTS](https://huggingface.co/shah-bakhsh/BalTTS) · [BalTTS-Multispeaker](https://huggingface.co/shah-bakhsh/BalTTS-Multispeaker)

Cite Shah Bakhsh / ZÁNTIRA, BalVoice experimental Balochi speech adaptation (2026), this model's exact commit, and the original Whisper or SpeechT5 publication with the pinned upstream revision. No state-of-the-art, production readiness or perfect-accuracy claim is made.
