# Server training operations

The authorized experiment is `/home/mukhtar/test/balvoice-20261207-run01` on the existing Linux server. Its private data and checkpoints remain outside the Git checkout. The experiment marker and configuration hashes bind the original archive, partitions, pinned models and code.

All three training runs completed by 2026-12-09:

| Job | Inputs | Execution |
|---|---|---|
| BalASR-Small | 11,397 training recordings; pinned OpenAI Whisper-small with original LoRA | Completed at 2,000 updates by validation early stopping; best step 1,200 |
| BalTTS-Multispeaker | 8,891 training pairs; two provided voice groups; pinned Microsoft SpeechT5 | Completed two epochs, 2,224 updates; best step 2,100 |
| BalTTS single voice | 5,121 training pairs; first pseudonymous voice group; selected completed multispeaker initialization | Completed one epoch, 641 updates; best step 641 |

Voice partitions hold out prompts within known voice groups. They exclude ASR validation/test recordings. Person identity and voice consistency are unverified. The raw corpus's task label remains ASR; permission for synthetic-voice training/publication was separately attested by the user.

The jobs used four CPU threads each and reduced process priority. CUDA allocation currently fails. Larger ASR runs remain blocked by the GPU gate. G2P lacks verified pronunciation pairs; conversational and Latin speech capabilities remain unavailable. TTS intelligibility checks failed. Its completed checkpoints are public research previews under the owner's later publication request, with the failed quality checks disclosed.

## Monitor without restarting

In the Jupyter terminal:

```bash
cd /home/mukhtar/test/balvoice-20261207-run01
python - <<'PY'
from pathlib import Path
import json
for name in ['train_status.json', 'tts_queue_status.json',
             'tts_multi_status.json', 'tts_single_status.json']:
    path = Path(name)
    print(name, json.loads(path.read_text()) if path.exists() else 'not started')
PY
```

The detached queue trains multispeaker first, waits for its completed evaluation, then starts single-voice continuation. A failed child stops the queue and writes an error; it does not repeatedly restart. Jobs survive this laptop disconnecting, but not a server reboot.

Do not start duplicate jobs or edit bound training code during a run. Recovery first checks the owned process, experiment marker and immutable snapshot hashes. Resume requires the same source, manifests, runtime/configuration and code; changed experiments need a new private run. Optimizer, RNG, cursors and learned voice vectors resume only from complete verified snapshots. Helper pointers can be reconstructed from those snapshots.

## Completion and publication

An optimizer reaching its target does not complete the release. Full held-out evaluation, baseline comparisons, selected-checkpoint clean reload and synthesis checks must finish. ASR reports actual CER/WER; TTS reports loss, waveform checks and explicitly limited stock-ASR proxies. The owner's six-clip diagnostic review found natural references and a target-mel reconstruction understandable, while the generated speech was not understandable and had unclear voices. No formal MOS or independent native benchmark has occurred. See [the feedback](../reports/native_listening_feedback_v1.json).

No automatic upload is configured. The completed adapters were staged privately, downloaded into a separate environment and tested. ASR became public experimentally. The owner subsequently requested public research access to both TTS checkpoints despite the disclosed failed intelligibility checks. All three are public at v0.1.1 with clear quality limits. See the release report and exact publication receipts. Public content excludes private recordings, original speaker metadata, consent evidence, credentials and raw predictions.

## Bounded generation pilot

The [generation pilot plan](superpowers/plans/2026-12-09-tts-generation-pilot.md) compares the unchanged parent checkpoint with two matched 100-update continuations: ordinary teacher forcing and two-pass decoder self-conditioning. These are private experiments with four preselected validation generation prompts, rather than replacement releases. Keep their code frozen during execution. Per-arm status is recorded in `tts_generation_pilot_{parent,baseline,self_condition}_status.json`, with queue status in `tts_generation_pilot_queue_status.json` under the experiment root.

The queue seals generated WAVs, prediction/evaluation/config files and checkpoint state in per-arm `artifact_receipt.json` manifests. Completed arms are verified and skipped on queue restart. The original training artifacts and public v0.1.1 weights remain intact. The existing real TTS test exercises exact next-step optimizer/RNG/voice continuation; the pilot workflow separately checks saved/reloaded validation-loss equivalence. Do not describe the latter as an executed pilot-specific resumed optimizer update.
