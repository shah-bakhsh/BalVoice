# BalVoice public research release — v0.1.1, 2026-12-09

The existing Linux server completed ASR and two synthesis training runs. This is a scoped speech research release, with explicit limits.

| Component | Training and evaluation | Release treatment |
|---|---|---|
| [BalASR-Small](https://huggingface.co/shah-bakhsh/BalASR-Small) | Whisper-small, original rank-16 q/v LoRA; 11,397 training recordings; 2,000 updates through validation early stopping; best step 1,200 | Public experimental v0.1.1; evaluated weights and loading inputs preserved |
| [BalTTS-Multispeaker](https://huggingface.co/shah-bakhsh/BalTTS-Multispeaker) | SpeechT5 adaptation, two provided voice groups; 8,891 training pairs; two epochs / 2,224 updates; best step 2,100 | Public v0.1.1 research preview by owner request; generated-speech intelligibility failed |
| [BalTTS](https://huggingface.co/shah-bakhsh/BalTTS) | Single-voice continuation from selected multi model; 5,121 training pairs; one epoch / 641 updates | Public v0.1.1 research preview by owner request; generated-speech intelligibility failed |
| BalSpeech preparation | 13,459 retained recordings / 15.2804 measured hours; 13,225 partitioned after further exclusions | Tooling public; source audio and personal metadata private |
| Medium/Large ASR | No full run | Blocked by unusable CUDA |
| G2P / Latin speech / conversation | No validated model or paired pronunciation/Latin speech evidence | Not released |
| FastAPI / Studio | Not implemented in this scoped release | Not released |

## ASR measurements

On all 479 frozen test recordings, strict CER is **25.05%** and WER is **61.65%**, versus fixed unadapted Whisper-small CER **48.54%** and WER **95.83%**. Two capped predictions remain scored. All 1,349 validation records were evaluated; checkpoint selection used a deterministic 64-record validation subset. Test scores did not select checkpoints. The selected adapter is step 1,200, rather than the last update. No independent native-reviewed benchmark or natural-person independence is claimed.

Training is Southern, validation is an Eastern aggregate source label, and test is predominantly Southern/Western with only four Eastern examples. These proportions limit broad dialect claims. Provided account labels are not independently verified people.

## Synthesis measurements

Full test mel losses are 0.668282 over 1,138 multispeaker pairs and 0.730989 over 693 single-voice pairs. Improved losses did not establish intelligibility. Generated stock-ASR proxy CER is 1.796848 for multi and 5.094737 for single on the declared small synthesis checks. Three of sixteen multi generations were capped. The proxy also struggles with some natural references; its errors are not a native MOS measurement. These results prevent a claimed usable public voice release.

Both TTS models are public research checkpoints with actual trained adapters, processors, learned voice vectors, configuration, attribution and full aggregate evaluation. The owner explicitly requested public access after being informed of the failed quality checks. Public availability does not upgrade these results or establish a usable speaking voice. Bounded finite waveforms establish inference mechanics only. Native MOS is unavailable; one held-out input has an unknown character. Voice-group consistency is unverified. TTS holds out prompts within known provided voice groups, excluding ASR holdouts.

## Verification

- **69 actual-server tests passed** in 12.83 seconds. Local: 64 passed, five server-only tests skipped. Ruff F/E9 and GitHub CI passed. The sole server warning concerns the known CUDA driver failure.
- Flat allowlists and hashes exclude optimizer/state files, original transcripts, raw recordings and personal mappings. Adapter tensors are finite and trained LoRA B tensors are nonzero.
- A separate server environment downloaded exact Hub revisions and matched every exported file hash. The standalone example loaded each downloaded adapter without a training-source PYTHONPATH. ASR reproduced three selected-model predictions exactly; both private TTS models produced bounded finite audio.
- That environment inherits the existing shared Torch installation and public pinned base cache, with isolated PEFT/SentencePiece. It verifies standalone adapter inference, not new training or native listening quality.
- Exact revisions and visibility are in publication_receipts.json. Source/model licenses and user-attested synthesis permission are documented separately. No paid resources, hardware resets or modifications to existing projects were used.
- Final review fixed future ASR resume/cache fingerprints. Historical completed configurations, metrics and weights were preserved. The stricter feature/code/runtime policy applies to future runs; no retroactive fingerprint is claimed.
- v0.1.1 updates model cards, source-credit wording and access metadata. The existing validation-selected weights, processors, loader and empirical results are byte-identical to the prior tested releases. Model cards include runnable tagged download examples and full training/quality tables. Scientific TTS quality flags remain false; current public research access is recorded separately.
- Fresh anonymous downloads checked all 47 files at the v0.1.1 revisions and passed strict file/inventory hashes. Inference evidence is reused only for identical model inputs; no fresh numerical model run or native listening review is claimed for this documentation release. See public_v011_verification.json.

## Use

Follow the ASR model card, pin the published commit, install its requirements in an isolated environment with sufficient RAM and FFmpeg, then run its bundled inference.py on an audio file up to 30 seconds / 25 MiB. Base weights are obtained separately at the recorded upstream revision. Longer recordings must be split; no silent truncation is used.

Code: [shah-bakhsh/BalVoice](https://github.com/shah-bakhsh/BalVoice). Raw data, private consent evidence and generated verification audio remain private. No perfect accuracy, production readiness, native voice quality, Latin speech capability or complete speech ecosystem is claimed.
