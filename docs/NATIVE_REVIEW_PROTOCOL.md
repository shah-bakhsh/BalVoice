# Native listening review and remaining data

The owner has offered to review short Balochi speech samples. This records reviewer availability, not completed native evaluation. The first listening set is diagnostic; it is not an independent benchmark or a formal MOS study.

On 2026-12-09 the owner reported A, D and F understandable; B, C and E were not understandable, with unclear voices. Exact transcript matching was not explicitly confirmed and no numeric rating was supplied. The complete scope is recorded in reports/native_listening_feedback_v1.json. Subsequent experiments must preserve this negative finding rather than treating the initial model as usable speech.

## First listening set

Compare the supplied transcript with each natural reference before judging the generated versions. Source recordings and reference transcripts stay in the private listening folder, outside Git and the public model repositories.

| Clip | Purpose |
|---|---|
| A | Natural recording for prompt 1 |
| B | Multispeaker model generation for prompt 1 / voice_01 |
| C | Single-voice model generation for prompt 1 / voice_01 |
| D | Natural recording for prompt 2 |
| E | Multispeaker model generation for prompt 2 / voice_02 |
| F | Reference A reconstructed from its measured mel features with the stock vocoder |

For A and D, first confirm whether the transcript is correct Balochi for that recording, and identify the dialect if known. For B, C and E, report which words are correct, omitted, repeated, invented or mispronounced. For F, report whether the words remain as understandable as A. Report unclear or corrupted natural recordings rather than assuming their labels are correct.

Optional clarity and naturalness ratings use 1 to 5, where 1 is unintelligible/very unnatural and 5 is clear/natural. These small-sample ratings guide diagnosis; they do not establish a population-level MOS or verified speaker identity. Preserve the review date, sample IDs, model revision, reviewer pseudonym, corrections and uncertainty privately.

## How the result guides work

- If natural speech reconstructed from target mels is poor, investigate feature/vocoder compatibility and audio preprocessing first.
- If reconstruction works but teacher-forced model audio fails, investigate acoustic prediction and training.
- If teacher-forced prediction works but text-only generation fails, investigate text alignment, autoregressive generation and stopping.
- Check natural references as well as generated audio. The adapted ASR diagnostic has seen these source recordings in its own training, so it cannot certify independent intelligibility.
- Keep the original published models and reports. Any changed training setup becomes a separately versioned experiment, selected on validation evidence. Current reviewed examples become development material, not a newly blind final test.

## Data still needed for broader claims

**Latin speech:** a recording paired with a human-verified Latin-script Balochi transcription of those exact spoken words, plus dialect, source, permission and split metadata. Unpaired Latin text and automatic transliteration do not establish this supervision. Arabic and Latin transcriptions can describe the same recording when both are verified.

**Pronunciation / G2P:** Balochi word or phrase forms paired with verified phonemic/IPA pronunciations, an explicit target dialect and phoneme convention, source/license information and reviewer status. A spelling tokenizer is not a verified pronunciation dictionary.

**Independent benchmark:** newly reviewed recordings and transcripts held out from model training, diagnostic selection and revision decisions, with documented audio/text/group exclusions. Previously inspected test examples cannot become a newly blind benchmark merely by renaming their split.

**Speaker quality:** confirm consistency within each provided recording group before making natural-person or reliable voice-identity claims. Existing synthesis/publication permission for the supplied ZIP is user-attested and remains recorded; new collections need their own source-specific terms.

## Product gates

The public testing interface should identify ASR as experimental and require transcript review. TTS controls must disclose the failed quality checks and distinguish research generation from validated speech. Latin ASR/TTS, G2P and voice conversation remain unavailable until their own data and capability checks pass.
