# Bounded TTS generation pilot

The owner requested better, usable models and confirmed that baseline references A/D and vocoder reconstruction F are understandable, while generated B/C/E are not. This is a small diagnostic review, not a benchmark or formal MOS.

Observed stage checks: natural-source and reconstructed audio remain much more recognizable than free-running generation; teacher-forced prediction is also substantially better. The adapted ASR used here saw the source recordings in training and is only a diagnostic proxy. Trained postnet dispatch is correct, and cached/full-context decoder outputs agree closely. No speculative inference patch is justified by those checks.

Hypothesis: additional adaptation and reduced dependence on perfect previous mel frames may improve free-running generation. This remains an experiment, not an established fix.

## Predeclared comparison

- Preserve the public v0.1.1 models and the completed original run.
- Initialize both arms from the same validation-selected multispeaker checkpoint, step 2,100, with the same voice vectors and a fresh AdamW optimizer.
- Same original training-only partition, data order, initialization, effective batch eight / microbatch two, learning rate 0.00003, warmup 20 and 100 optimizer updates per arm.
- Arm A: ordinary teacher-forced continuation.
- Arm B: two-pass decoder self-conditioning. A no-gradient, evaluation-mode first pass supplies predicted pre-postnet mel frames. A seeded per-frame mask gradually replaces up to 25% of decoder inputs over 20 updates. The first frame stays zero; padding and reduction-factor alignment are preserved. No actual reference text/audio is relabelled.
- Preserve training RNG and module mode across the extra first pass, so it does not update batch-normalization state or consume the second pass's dropout RNG. Detach predicted inputs.
- Immutable per-arm checkpoints include adapter, processor, voice vectors, optimizer, RNG, cursor and a code/config/source identity. Resume only identical experiments.
- Use a fixed validation-loss subset and four short, preselected validation prompts, two per provided voice group, for parent/A/B generation comparisons. Record selection and failures. Do not tune against the original final-test score.
- Score all declared validation outputs, including capped or empty outputs, with the same explicitly limited ASR proxy. Native listening review is required before treating a candidate as improved speech.
- This is a 100-update pilot per arm, not a new fully trained or production-certified model. Do not publish or replace model weights automatically.

## Implementation gates

1. Watch decoder-input tests fail before implementing the helper; verify reduction, masking, seed behavior, detached predictions and invalid-input rejection on the real Torch server.
2. Verify a real short update, save/reload and resumable state before launching the bounded arms.
3. Review the pilot code and fix important issues before full pilot execution.
4. Record actual progress, output hashes, validation coverage and observed limitations.

If the pilot does not improve free-running speech, preserve the negative result and revise the hypothesis. Latin speech, G2P, an independent native benchmark and larger-model compute retain their separate evidence requirements.
