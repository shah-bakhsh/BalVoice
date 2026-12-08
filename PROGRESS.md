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
| BalSpeech intake/quality/splits | VERIFIED:13,459retained/15.2804h;13,225partitioned after234text exclusions |
| BalASR-Small | RUNNING: Whisper-small, epoch 2 of 2; 1,450 updates at latest verified check |
| BalASR-Medium/Large | BLOCKED for full training by unusable CUDA |
| BalTTS / Multispeaker | RUNNING: full 8,891-pair multispeaker training; single-voice continuation queued |
| BalG2P | NOT STARTED; pronunciation evidence needed |
| BalSpeechBench |479-rowtestpartitionfrozen; no native-independent benchmark certification |
| BalVoice conversation | BLOCKED: no validated generator/TTS chain |
| API / Studio | NOT STARTED |
| New publication | NOT STARTED |


## Intake implemented and tested

Task1 intake now has9passingtests covering unsafe ZIP paths, missing audio, duplicate IDs, metadata disagreement, empty labels, private speaker pseudonyms, and repeatability. Actual sourceSHA25600d9a4ee337f2300b4e2775276c2455bb5eb96b8bf7af065eb4fa1b4079e1915 passedfullZIPCRC. Exactly13,637availablepairs and418missingreferences were recorded without repair guesses. Available duration metadata sums16.1056hours; decoded hours are not yet measured. One provided speaker label looks like a corpus aggregate; it is not counted as one verified person and will not automatically become a synthetic voice. User-attested synthesis/publication permission is stored privately for this archive only.

Builder check of the written design found nothing important left. Ruling: use a new isolated nested Git repository on codex/balvoice, preserving all existing projects; masterbrief authorizes independent safe implementation, so no repeated design/permission gate is added. Newmodelprofiles remain constrainedby actual CPU/GPUtests. Adaption catalogue was inspected read-only: noWhisper/TTS training profile was listed, so noaudio training credits were spent.

Source transfer is privately staged under~/test/balvoice-20261207-run01 with0700rootpermissions. Largebodytransfer did notcomplete firstparts promptly; the owned transferhelper was stopped and restarted with512KiBchecksummedchunks, immediateHTTPerrorreporting and cancellation ofqueuedchunks onfailure. OriginalZIPunchanged. Actual transfercompletion is recorded only by transfer_status.json.

## Verified server diagnostic and reviewed data/training foundation

- Full source transfer completed:1,156,578,942bytes; server assembly matches sourceSHA25600d9a4ee337f2300b4e2775276c2455bb5eb96b8bf7af065eb4fa1b4079e1915. A temporary connection timeout at93% recovered with checksum-based resume.
- Real CPU diagnostic loaded official Whisper-tiny at169d4a4341b33bc18d8881c4b69c2e104e1cc0af:37,760,640baseparameters,294,912trainableLoRAparameters.8sourceclipsdecoded;10Arabic/Latin tokenizer roundtrips passed.16optimizerupdates on2training-developmentexamples took0.827seconds/update onaverage. First/last2-update meanloss4.8953/0.6309. Reloadlossmatchedexactly0.0987430513. These are overfit/compatibility diagnostics, not held-out ASR accuracy.
- Ruling: the isolated environment inherits global system packages, not the old OCR virtual environment's private packages. Its actual tested Transformers version is5.20.2; pin that version rather than claiming5.22.2. PEFT0.21.2 was installed into the new environment after the first diagnostic correctly failed on its absence. SharedTorch was preserved.
- Independent review of initialcommit4542356 identified pre-launch blockers: pilot transcript overlap, interrupted checkpoint-pointer commits, conditioning identity, full-input integrity, actualprivate-root ignores, bounded WAV source rates, and stale consent receipt reuse. Regression tests were added before fixes.47lightweighttests nowpass; the real model/checkpoint integration test is being run separately on the server.
- Ruling: preserve the partly processed first data run and use private/processed_v2 after review changes to the frozen decoder/policy code. Only the owned preparation process was stopped. New preprocessing binds consent and speaker-group evidence hashes; pilot texts are excluded from both holdouts and the source must match the experiment's known archive hash.
- Whole-group splits report actual ratios;17provided labels are not17verified people. Full-data ASR training, TTS training, evaluation and new publication are still pending. Tiny/small validation and CPU comparison is implemented to inform the practical first tier.

## Full audio preparation verified

- Server preparationv2 completed:13,497filesdecoded;15.3272decodedhours;0durationcapped.140decodefailuresquarantined,38same-audio/same-textduplicatesremoved.13,459recordings/15.2804measuredhoursretained before split exclusions.196,228acousticcandidatecomparisons ran; no extra near-duplicate edges verified. This is a conservative screen, not proof all perceptual duplicates were found.
-234additionalrecords excluded by cross-partition/development transcript protections. Frozen partitions:train11,397/12.4154h/2Southernprovidedlabels;validation1,349/2.1340h/1Easternaggregateprovidedlabel;test479/0.4874h/14providedlabels(Southern365,Western110,Eastern4). Person independence is unverified; the source-aggregate validation group is not claimed to be one person.
- Retained script classification:Arabic13,400,mixed56,Latin3. These3Latin-letter labels are not a validated Latin Balochi speech corpus. Keep Latin speech capabilities unverified.
- All48tests passed on the actual server in18.05seconds, including real gradient update, safetensors reload and optimizer/RNG continuation. One warning accurately reports the broken CUDA driver; CPU tests passed. Fresh isolated probes still cannot allocate on either GPU; GPU1UnknownErrorpersists.
- Public-safe aggregate evidence copied toreports/{prepared_report,probe_report,runtime_versions}.json. Full references, predictions, source names and recordings remain private. Tiny/small24-rowvalidationconditioningandCPUtimingcomparisonisrunning;fulltraininghasnotyetstarted.

## First full ASR job launched; latest monitoring is blocked by connectivity

- The24-rowvalidation comparison completed on identical records. Whisper-tiny37,760,640parameters,Urduconditioning:CER1.12718/WER1.87446;Whisper-small241,734,912parameters,Urduconditioning:CER0.47670/WER0.91342. Persian conditioning was worse for both. These are unadapted validation-subset errors, not final test results.
- Small's three2-exampleCPUtrainingupdates took13.019,13.007,11.554seconds. Ruling: choose actualWhisper-small forBalASR-Small because of the substantially better measured validation errors and feasible existing-server memory. Twoepochs are projected roughly42CPUhours; this is a timing estimate, not a completion guarantee. Tiny remains a diagnostic/baseline, not a falsely named final Small release.
- A six-real-record complete-pipeline diagnostic finished twooptimizerupdates, selected a validation checkpoint and ran final baseline/adapted evaluation. It remains private and explicitly not full training. Full source manifest and final held-out test remain separate.
- The fullSmalljob was launched as serverPID365537 with twoepochs and the11,397-recordtrainingpartition. Its actual eligible-label count is established inside the run after decoder-length checks. A checkpoint is saved after the first real optimizer update and subsequently at100-update intervals or validation. No final training completion or publication is claimed.
- Current blocker: after launch, this Windows computer lost hostname resolution and rawTCPconnection to the known serveraddress fails withWindows10013(accessdenied). Tailscale service/self/server still reportonline. No firewall/VPN/DNS/TLS protections were changed or bypassed. A user check of Jupyter withVPNdisconnected has been requested. The last training launch receipt is preserved; current optimizer progress cannot yet be verified.
- Hugging Face CLI authentication is verified asshah-bakhsh. The connector currently fails transport, so the authenticated CLI remains the publication fallback. No new empty model repositories were created. Full training, held-out evaluation, clean loading, documentation and release gates must complete before final upload/publication.
- TTS data selection and SpeechT5 character-extension/LoRA/collation diagnostic code are prepared locally. They enforce user-attested permission, exclude ASR holdouts and aggregate source labels, preserve unseen TTS prompts, and make no Latin-speech or native-voice certification claims. Actual TTS preparation/model loading/training has NOT run because the connection was lost.51localtests pass; real server integration count remains48frombefore the newTTSmodules.

## 2026-12-08 — Connection restored and TTS pipeline verified

- Tailscale was stuck inNoState/starting on this computer. Its installed CLI documents that `tailscale up` with no flags reconnects without changing settings. That operation succeeded; Tailscale then reportedRunning/nohealtherrors and JupyterHTTPSreturned200. No authentication restriction, firewall, DNS, TLS or VPN-policy setting was bypassed or reset.
- LiveASRprocess365537isstillowned/alive. At the first check it had1,336optimizerupdates/10,688examplesseen, about47%of twoepochs. All14completecheckpoints through1,300passed file/configSHAchecks. Best measured validation-subset loss improved from1.7578(step200)to1.5814(step1200). These are losses, not finalCER/WER. Later checks show continued updates.
- FreshGPUallocationchecks still fail on bothisolatedindices;GPU1stillreportsUnknownError. LargerASRmodels remainblocked under the masterbrief's GPU gate and dependency on successfulSmall evaluation.
- TTS preparation completed:11,135pairedrecordings/12.1721hours,2providedvoicegroups. Prompt-grouped within-voice partitions:8,891train/1,106validation/1,138test.1,828ASRholdoutrows were excluded,217quality/lengthfailures and45outside-current-Arabic-profile rows excluded. Person identity/speaker consistency/alignment/nativeMOS remainunverified.
- The first12-updateTTSdiagnostic exposed a nativeSpeechT5/PEFTshared-embedding save failure. Ruling: export canonicalPEFTmodules_to_save tensors with automatic embedding rediscoverydisabled, cloning storagealiases for safetensors. Preserve the new text embeddings and the acoustic postnet, including itsBatchNormbuffers. Thefailedpilotfolderwaspreserved.
- RealTTSregressiontests and a new12-update diagnostic passed adapter reload exactly(loss2.2872326374bothbefore/after), plus exact next-step optimizer/RNG/learned-voice-vector continuation. Diagnosticloss4.4856to2.4548on2shorttrainingexamples;mean0.665seconds/update. This is not held-out speech quality.
- FullTTSdata preflight, targetmelcache, immutable checkpoint/voice/optimizer state, single/multivoice training modes and actual held-out synthesis/stock-ASRproxy checks are implemented.58server tests passed, including realmodel/feature/exporttests. A separate six-real-pair fullTTSworkflow completed2optimizerupdates, checkpoint selection/reload, held-out loss, finite bounded synthesis, baseline and natural/generatedASRproxy evaluation. It remainsprivate and explicitlynotfulltraining.
- FullTTSrun is awaiting independent pre-launch code review. No final voice model or new HuggingFacepublication is claimed. UnpairedLatin text remains text-only; Latin speech is unvalidated.

## 2026-12-08 — Review fixes verified; full voice queue running

- Independent TTS review identified a real tokenizer problem: Arabic text with and without a word space produced identical IDs after character extension. The explicit-space-v2 tokenizer preserves word boundaries, and actual encode/decode/save/reload regressions pass. Old diagnostic artifacts are preserved privately and do not qualify as released models.
- Shared canonical eligibility checks now bind every synthesis pair to its original ASR training record, source hash, script, quality, duration and user-attested permission. Voice-group mappings are bijective. Warm starts must come from the completed, validation-selected multispeaker checkpoint with matching source, split manifests, pinned base and voice mapping.
- The effective feature recipe and training configuration bind preprocessing, normalization, evaluation dependencies, runtime versions and original initialization. Changed input/code/cache recipes fail rather than silently reusing incompatible state. Synthesis outputs require canonical IDs and contained paths; invalid CLI modes cannot write status files.
- Fresh verification: 64 tests passed on the actual Linux server in 18.60 seconds, including real ASR and TTS gradients, safetensors, optimizer/RNG/voice continuation and feature/tokenizer checks. The only warning concerns the already broken CUDA driver. Local checks: 59 passed, 5 server-only tests skipped; Ruff F/E9 and Git whitespace checks pass.
- The corrected 12-update real TTS probe passed exact reload loss 2.2991144657 and next-step optimizer/RNG/voice continuation. It is a mechanics diagnostic on two short references, not evidence of held-out speech quality. No native MOS or Latin speech validation is claimed.
- A new six-real-pair complete workflow passed two multispeaker optimizer updates, final held-out checks, finite bounded audio generation and stock-ASR proxy evaluation. Its validation-selected checkpoint then passed a one-update single-voice continuation and clean reload. This is explicitly a small pipeline diagnostic, separate from full-data training.
- Full queue started as server process 669310; multispeaker child 669311 completed real optimizer updates on the 8,891-row training partition. Its first immutable checkpoint contains a 10,528,096-byte adapter and passed every manifest/config/file hash check. No bound code changed since launch. Target: two multispeaker epochs, then one single-voice epoch from the selected completed parent; early stopping can shorten either run.
- ASR remains running: latest contemporaneous check showed 1,452 updates, 11,613 examples seen and epoch index 1 of two planned epochs, approximately 51% of the example budget. Final full-holdout CER/WER remains pending. Voice jobs are detached from this laptop; no automatic publication is configured. Model releases still need completed evaluation, clean inference and artifact checks.
