# License and consent audit

Evidence gathered2026-12-07. Provider statements are distinguished from independently established provenance. Nothing in this file upgrades missing rights.

| Input or model | Evidence | Project treatment |
|---|---|---|
| Supplied Balochi Academy speech ZIP | `dataset_info.json` declaresCCBY4.0; original README and metadata snapshotted privately; archive SHA25600d9a4ee337f2300b4e2775276c2455bb5eb96b8bf7af065eb4fa1b4079e1915 | Private intake and preprocessing; provider attribution required. Original personal metadata excluded from public code. Public dataset release still requires its release checks. |
| Supplied speakers' synthesis permission | User explicitly confirmed the recorded people agreed to synthetic-voice training and publication | User-attested, scoped only to this ZIP. No signed documents inspected. Pseudonymous speaker groups; no verified-person claims. |
| Supplied Latin text/tokenizer folder | User authorized training; original source and redistribution terms not supplied | Private text analysis/training only; no raw public redistribution and no invented audio pairs. |
| [OpenAI Whisper HF weights](https://huggingface.co/openai/whisper-tiny) | HF weight cards declareApache2.0; exact revisions recorded in registry | Commercial-capable base candidate, subject to input-data rights. Do not confuse weight-card license with the separate upstream code license. |
| [Microsoft SpeechT5](https://huggingface.co/microsoft/speecht5_tts) and [vocoder](https://huggingface.co/microsoft/speecht5_hifigan) | HF model cards declareMIT | Commercial-capable TTS candidates; actual character coverage, adaptation and synthesis must be verified. Not yet a trained BalTTS release. |
| [MMS Balochi Arabic](https://huggingface.co/facebook/mms-tts-bcc-script_arabic) and [Latin](https://huggingface.co/facebook/mms-tts-bcc-script_latin) | CC BY-NC4.0 weight cards | Research-only baseline lane; do not combine into a commercial release or rebrand unchanged weights. |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | Card distinguishes Apache2.0 code from noncommercial pretrained weights | Research-only candidate; not a permissive commercial-weight base. |
| [F5-TTS](https://huggingface.co/SWivid/F5-TTS) | Card declaresCCBY-NC4.0 | Research-only candidate, not commercial-weight base. |
| Existing community Balochi Whisper models without a stated license | Inspected cards forAynkader/Balochi_STT andumairjamali/balochi-whisper-small-v3 lacked a declared license | Permission-needed candidates; public access is not a training/redistribution license. Their published accuracy claims are not this project's measured results. |

No paid resource, restricted dataset agreement, or third-party voice-cloning permission was inferred or accepted. Extra source discovery is evidence gathering, not automatic inclusion. Each new external source needs its own license/consent treatment.

Release update, 2026-12-09: the owner explicitly requested public research access to BalASR-Small, BalTTS and BalTTS-Multispeaker. Their v0.1.1 cards preserve upstream attribution, the source permission evidence and measured limitations. TTS quality flags remain failed; changing access does not certify intelligibility or natural-person identity. Raw recordings and personal metadata are not redistributed in the model repositories.
