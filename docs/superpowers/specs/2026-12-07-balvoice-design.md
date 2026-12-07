# BalVoice: evidence-first speech development

Owner: Shah Bakhsh / ZÁNTIRA. The supplied master brief authorizes independent implementation in dependency order, existing-server use, and publication after verification. Existing repositories and source datasets remain unchanged. This is a separate project.

## Intent and actual starting point

Build useful Balochi speech recognition, speech-data tooling, evaluation, text processing, a modular API and a Studio. Speech synthesis, pronunciation models and conversation are independent components with separate evidence and permission requirements. A component is never reported as trained merely because a configuration exists.

The supplied archive is 1,156,578,942 bytes and has 14,055 metadata records but only 13,637 audio files (12,288 WebM and 1,349 WAV). Exactly 418 referenced files are absent. Metadata declares CC BY 4.0, provider approval/human verification, 17 speaker labels, and zero TTS records. Reported durations sum to 16.6135 hours; actual decodable retained hours have NOT been measured. Speaker labels are not independently verified natural-person identities. Dialect labels are provider declarations, predominantly southern. Preserve original labels alongside normalized taxonomy.

The separate authorized folder has text, dictionaries and a Latin tokenizer, not audio. Its labels do not establish matching Latin transcriptions for these recordings. Its source redistribution license remains unspecified. Existing text resources are used privately for orthographic analysis and recording prompts, not fabricated supervised audio pairs.

The existing server has 8 logical CPUs, approximately 60.5 GiB RAM and 1.44 TB free disk. CPU training works. Fresh CUDA allocation still fails, GPU1 reports an NVIDIA device error, and there are zero usable CUDA devices. Do not reset shared hardware or provision paid resources. Preserve the existing Torch environment.

## Approaches and decisions

1. **Adapt a pretrained speech recognizer, starting with a measured CPU-sized tier.** Recommended engineering choice under current resources. Compare openai/whisper-tiny and whisper-small validation baselines; use the smallest viable model for the first full original adaptation. Model cards name the actual architecture, not an implied parameter count. Do not invent a Balochi language token. Compare technically valid existing conditioning choices on validation data and verify Unicode/tokenizer roundtrips.
2. Train a large speech foundation model from scratch. Rejected under existing data and compute. Parameter count alone is not a quality measure.
3. Rebrand third-party Balochi checkpoints. Rejected. Eligible checkpoints may be attributed baselines after license review, never new BalVoice training claims. MMS remains a separately identified noncommercial baseline lane.

Use a single modular Python monorepo and machine-readable model/source registries. Implement and test shared data and inference components before integrations. Model loading uses native Transformers and PEFT adapter injection, fixed source revisions, safetensors and explicit device selection. No arbitrary remote model code or untrusted pickle loading.

## Data contracts and processing

Every record preserves source ID, original task field, exact original transcript, supplied dialect and speaker-label lineage. The archive's `split=asr` is a task label, not a training partition. Public IDs and speaker labels are pseudonymous; the private mapping and original filenames never enter GitHub or public datasets.

Intake checks archive paths, duplicate entries, CRC, metadata copies, IDs, referenced files, nonempty labels, source terms and archive SHA-256. Missing/corrupt/ambiguous pairs are quarantined without invented associations. Original ZIP is untouched and held privately on the server.

Decode with FFmpeg subprocess argument lists, bounded time/duration and no shell interpolation. Prepare 16 kHz mono ASR audio, retaining original recordings for future consented TTS. Measure actual samples, sample rate, duration, clipping, RMS, DC offset and silence. Energy VAD is explicitly a baseline, not a learned or human speech classifier. Do not aggressively denoise. Segmentation does not create labeled pairs without verified text alignment; overlong unaligned clips are quarantined from supervised ASR.

Deduplicate original bytes and normalized decoded PCM, detect acoustic near-duplicate candidates conservatively, and group/exclude confirmed leakage. Split by provided speaker groups with transcript/audio exclusion across partitions. Preserve a separate validation partition and final test partition. Do not force 80/10/10 with only 17 highly skewed labels. Report actual proportions and dialect coverage; do not claim verified person-disjoint or unseen-dialect accuracy without that evidence.

The public source registry distinguishes declared permissions from verified evidence, commercial/research/private lanes, and measured statistics from provider claims. On 2026-12-07 the user explicitly confirmed that the recorded people agreed to synthetic-voice training and publication. This is user-attested permission for the supplied archive; archive ASR approval alone was not used as TTS permission. Keep consent assertions and identities private, publishing only aggregate status.

## Text and model components

Default normalization is conservative NFC and whitespace handling, preserving Balochi letters, accents and meaningful joining marks. Arabic and Latin profiles are separate. No automatic Urdu/Persian folding or claimed reversible transliteration. A G2P baseline requires an attributed linguistic rule inventory; learned G2P needs verified pronunciation pairs. Unsupported conversions return explicit capability errors.

ASR has baseline, tiny-overfit, save/reload smoke, full bounded resumable training, best-validation selection and final independent diagnostics. Save optimizer/RNG/cursor and input/base/config hashes. Never truncate labels silently or use test records for selection. Record raw/normalized WER/CER, edit counts, confidence intervals where supported, latency, memory and per-dialect sample counts. All capped/unfinished outputs remain scored.

BalTTS and multispeaker training require synthesis permission, suitable aligned recordings and measured intelligibility. The permission assertion is now recorded, but actual voice consistency, aligned quality subsets and model training feasibility remain to validate. TTS-specific subsets may be selected from the archive's originally ASR-task records only after these checks; original task metadata remains unchanged. Large ASR runs are blocked by CUDA until suitable hardware exists; executable configurations are not published as trained checkpoints. Existing BalChat/Qwen continued-pretraining prototypes have no verified conversational suitability, so voice-chat integration remains unavailable until a tested generator and TTS exist. BalBERT is an encoder, not a chat backend.

## API and Studio

FastAPI exposes health/readiness, real model/language/voice inventories, ASR, TTS, G2P, normalization and voice-chat routes. Unavailable components return structured 503/capability responses. Production writes require configured authentication, bounded uploads, actual decoding validation, timeouts, cleanup, CORS policy and optional rate limits. Logs omit transcripts/audio. No permanent voice retention by default.

Studio uses the same functions, microphone/file input, explicit model/script support and RTL text. Controls are enabled only for actual available components. It does not display invented voices, benchmark scores or a working conversation loop when dependencies are unavailable.

## Publication and evidence

New BalVoice GitHub/Hugging Face repository names were checked; existing projects are preserved. Stage trained artifacts privately first. Public code excludes audio, private text, consent files, model caches and secrets. Dataset release requires license, privacy and speaker-term checks. Model release requires meaningful original adaptation, actual weights, exact base/source revisions, processor/tokenizer, measured evaluation, limitations and clean-download inference. No third-party base weights are republished unnecessarily. No paid resources or restrictive terms are accepted.

Each release has a component matrix with IMPLEMENTED/TESTED/TRAINED/EVALUATED/PUBLISHED/BLOCKED statuses. Current complete ecosystem claims are prohibited; publication is per genuinely verified component.
