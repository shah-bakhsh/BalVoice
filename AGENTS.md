# BalVoice project rules

Follow the user brief and documented design. Preserve original datasets and existing repositories. Keep all raw audio, personal speaker mappings, consent documents, caches and credentials out of Git. New artifacts are staged privately until their release checks pass.

Record implementation, measured tests, training/evaluation and blockers in PROGRESS.md. Source/model licenses and exact revisions are evidence, not assumptions. Never infer speech-synthesis consent from an ASR license. Never turn unpaired Latin text into claimed supervised audio labels.

Use speaker-group-aware, audio/text leakage checks. Do not call account labels verified human identities. Do not report native human review, MOS, trained weights, real-scan accuracy or model capability without actual evidence.

Use the existing Linux server without paid resources or hardware resets. Do not upgrade or damage its shared Torch environment. All subprocess calls use argument lists, bounded execution and project-contained output paths.

