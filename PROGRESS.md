# BalVoice progress

## 2026-12-07 — Discovery IN PROGRESS

- Read the complete user-supplied master brief. Safe independent implementation and existing-server use are authorized; paid resources and restrictive agreements are not.
- GitHub account audit found44repositories; BalVoice does not exist. Existing Robot Control is a5-command classifier, not general ASR. It and all existing projects will be preserved.
- Hugging Face inventory found existing text prototypes, encoders, OCR and a command classifier. Existing BalChat/Qwen prototypes have no verified conversational quality. Private Gemma ASR metadata was not available anonymously; no access restriction was bypassed.
- Authorized speech ZIP:1,156,578,942bytes,14,055metadata records,13,637physical audio files,418missing references,17provided speaker labels. ASR-only records; TTS0. All durations and provider human-verification labels remain unverified until actual checks. Latin folder is text/tokenizer only.
- Current server:8logicalCPU,~60.5GiBRAM(~56.7GiBavailable),1.44TBfree,Python3.12.15,FFmpeg/FFprobe available. Torch2.14.1+cu126,Transformers5.22.2,PEFT0.21.2,Accelerate1.15.0 present. CUDA still fails and GPU1 reportsUnknownError. No admin/hardware changes performed.
- Existing local laptop has~6GiBRAMwithlittlefree memory. Actual model loading/training belongs on the Linux server.
- The user explicitly confirmed that these recordings are of other people who agreed to synthetic-voice training and publication. Record this as user-attested permission for the supplied ZIP, not independently inspected consent documents. Do not re-ask for this same scope. TTS data selection can proceed; speaker consistency, quality, alignment and compute suitability still require checks.
- Read-only evidence is currently in ../research/balvoice_20261207/. No BalVoice model or dataset has been trained or published yet.

## Components

| Component | Current status |
|---|---|
| BalSpeech intake/quality/splits | IN PROGRESS |
| BalASR-Small | NOT STARTED; CPU-sized baseline selection planned |
| BalASR-Medium/Large | BLOCKED for full training by unusable CUDA |
| BalTTS / Multispeaker | IN PROGRESS: user-attested synthesis permission recorded; data quality/model resources still to validate |
| BalG2P | NOT STARTED; pronunciation evidence needed |
| BalSpeechBench | NOT STARTED; no native-independent benchmark certification |
| BalVoice conversation | BLOCKED: no validated generator/TTS chain |
| API / Studio | NOT STARTED |
| New publication | NOT STARTED |


## Intake implemented and tested

Task1 intake now has9passingtests covering unsafe ZIP paths, missing audio, duplicate IDs, metadata disagreement, empty labels, private speaker pseudonyms, and repeatability. Actual sourceSHA25600d9a4ee337f2300b4e2775276c2455bb5eb96b8bf7af065eb4fa1b4079e1915 passedfullZIPCRC. Exactly13,637availablepairs and418missingreferences were recorded without repair guesses. Available duration metadata sums16.1056hours; decoded hours are not yet measured. One provided speaker label looks like a corpus aggregate; it is not counted as one verified person and will not automatically become a synthetic voice. User-attested synthesis/publication permission is stored privately for this archive only.

Builder check of the written design found nothing important left. Ruling: use a new isolated nested Git repository on codex/balvoice, preserving all existing projects; masterbrief authorizes independent safe implementation, so no repeated design/permission gate is added. Newmodelprofiles remain constrainedby actual CPU/GPUtests. Adaption catalogue was inspected read-only: noWhisper/TTS training profile was listed, so noaudio training credits were spent.

Source transfer is privately staged under~/test/balvoice-20261207-run01 with0700rootpermissions. Largebodytransfer did notcomplete firstparts promptly; the owned transferhelper was stopped and restarted with512KiBchecksummedchunks, immediateHTTPerrorreporting and cancellation ofqueuedchunks onfailure. OriginalZIPunchanged. Actual transfercompletion is recorded only by transfer_status.json.
