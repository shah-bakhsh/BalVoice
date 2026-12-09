"""Bounded matched TTS adaptation experiment; never replaces published weights."""
import argparse
from dataclasses import asdict, replace
import gc
import importlib.metadata
import json
from pathlib import Path
import time

import torch
from safetensors.torch import load_file

from balvoice.asr.state import TrainingState, config_digest, epoch_order, verify_snapshot
from balvoice.datasets.intake import digest_file, write_json, write_rows
from balvoice.datasets.preflight import validate_partitions
from balvoice.tts.decoder_inputs import decoder_training_inputs
from balvoice.tts.features import TTSExamples
from balvoice.tts.model import TTSConfig, load_tts
from balvoice.tts.preflight import validate_tts_rows
from balvoice.tts.state import discover_tts_checkpoints, restore_tts_optimizer, save_tts_checkpoint
from train_tts import measure_loss, synthesize_checks


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def first_pass_predictions(model, batch):
    """Get pre-postnet predictions without changing training RNG or BN buffers."""
    captured=[]
    hook=model.speech_decoder_postnet.register_forward_hook(lambda module,args,out: captured.append(out[0].detach().clone()))
    rng=torch.get_rng_state()
    was_training=model.training
    try:
        model.eval()
        with torch.no_grad():
            model(**batch)
        if len(captured)!=1:
            raise ValueError('Expected exactly one acoustic projection pass')
        return captured[0]
    finally:
        hook.remove()
        torch.set_rng_state(rng)
        model.train(was_training)


def main(root, arm, smoke=False):
    root=Path(root).resolve()
    if arm not in {'parent','baseline','self_condition'}:
        raise ValueError('Unknown pilot arm')
    marker=json.loads((root/'project.json').read_text())
    if marker.get('project')!='BalVoice':
        raise ValueError('Unknown experiment root')
    source=marker['source_sha256']
    config=TTSConfig()
    processed=root/'private/processed_v2'
    manifest=root/'private/tts_data_v1/partitions.jsonl'
    rows=read_rows(manifest)
    asr_rows=read_rows(processed/'partitions.jsonl')
    exposed=json.loads((root/'private/development_exposure.json').read_text())['text_original']
    validate_partitions(asr_rows,processed,source,exposed)
    validate_tts_rows(rows,asr_rows,source)
    parent_run=root/'private/tts_multi_v1'
    parent_evaluation=json.loads((parent_run/'evaluation.json').read_text())
    parent_config=json.loads((parent_run/'run_config.json').read_text())
    if not parent_evaluation.get('training_complete') or not parent_evaluation.get('adapter_clean_reload_pass'):
        raise ValueError('The original multispeaker model must be completed and verified')
    parent=parent_run/'checkpoints'/parent_evaluation['best_checkpoint']
    verify_snapshot(parent,config_digest(parent_config))
    _,selected_parent=discover_tts_checkpoints(parent_run/'checkpoints',config_digest(parent_config))
    if (parent_config['tts']!=asdict(config) or parent_config['tts_manifest_sha256']!=digest_file(manifest)
            or parent_config['source_archive_sha256']!=source
            or parent_config['asr_manifest_sha256']!=digest_file(processed/'partitions.jsonl')
            or selected_parent is None or selected_parent.resolve()!=parent.resolve()):
        raise ValueError('Parent base/processor/data configuration changed')
    voices=parent_config['voice_ids']
    training=[row for row in rows if row['tts_partition']=='train']
    validation=sorted((row for row in rows if row['tts_partition']=='validation'),key=lambda row:row['id'])
    generation=[]
    for voice in voices:
        candidates=[row for row in validation if row['voice_id']==voice and 1<=row['duration_seconds']<=8]
        chosen=epoch_order([row['id'] for row in candidates],0,20261209)[:2]
        if len(chosen)!=2:
            raise ValueError('Four declared validation generation examples are required')
        generation.extend(next(row for row in candidates if row['id']==identifier) for identifier in chosen)
    label=('smoke_' if smoke else '')+arm
    run=root/'private/tts_generation_pilot_v1'/label
    run.mkdir(parents=True,exist_ok=True,mode=0o700)
    status=root/f'tts_generation_pilot_{label}_status.json'
    write_json(status,{'phase':'validating','arm':arm,'smoke':smoke})
    package=Path(__file__).resolve().parents[1]
    dependencies=[Path(__file__),package/'training/train_tts.py',
                  *sorted((package/'src/balvoice/tts').glob('*.py')),
                  *[package/path for path in ['src/balvoice/text/normalize.py','src/balvoice/audio/decode.py',
                      'src/balvoice/audio/quality.py','src/balvoice/asr/model.py','src/balvoice/asr/state.py',
                      'src/balvoice/datasets/intake.py','src/balvoice/datasets/preflight.py','src/balvoice/evaluation/asr.py']]]
    parameters={'purpose':'workflow_smoke' if smoke else 'bounded_training_pilot','arm':arm,
        'tts':asdict(config),'source_sha256':source,'manifest_sha256':digest_file(manifest),
        'asr_manifest_sha256':digest_file(processed/'partitions.jsonl'),
        'parent_snapshot_sha256':digest_file(parent/'snapshot.json'),
        'parent_checkpoint':parent.name,'voice_ids':voices,'optimizer_initialization':'fresh AdamW in both training arms',
        'target_updates':0 if arm=='parent' else 1 if smoke else 100,
        'learning_rate':.00003,'warmup_steps':20,'effective_batch_size':8,'micro_batch_size':2,
        'data_order_seed':20261209,'seed':42,'max_self_condition_probability':.25 if arm=='self_condition' else 0.,
        'self_condition_warmup':1 if smoke else 20,
        'validation_ids':[row['id'] for row in validation[:4 if smoke else 64]],
        'generation_validation_ids':[row['id'] for row in generation],
        'code_sha256':{str(path.relative_to(package)):digest_file(path) for path in dependencies},
        'runtime':{name:importlib.metadata.version(name) for name in ['torch','transformers','peft','numpy','scipy','sentencepiece','tokenizers']}}
    path=run/'run_config.json'
    if path.exists() and json.loads(path.read_text())!=parameters:
        raise ValueError('Pilot configuration changed; preserve this run and choose a new experiment')
    identity=config_digest(parameters)
    write_json(path,parameters)
    resume,_=discover_tts_checkpoints(run/'checkpoints',identity)
    torch.manual_seed(42)
    write_json(status,{'phase':'loading_model','arm':arm,'smoke':smoke})
    model,processor=load_tts(config,adapter=resume or parent,trainable=arm!='parent')
    vector_path=(resume or parent)/'speaker_vectors.safetensors'
    vectors=torch.nn.Parameter(load_file(vector_path)['speaker_vectors'].clone(),requires_grad=arm!='parent')
    dataset=TTSExamples(rows,processed,processor,config.revision,voices,root/'private/tts_mel_cache_v1')
    val_ids=parameters['validation_ids']
    selected=[row['id'] for row in training]
    order=epoch_order(selected,0,parameters['data_order_seed'])
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]+[vectors],lr=parameters['learning_rate'],weight_decay=.01) if arm!='parent' else None
    state=restore_tts_optimizer(optimizer,vectors,resume,identity) if resume else TrainingState()
    history=run/'history.jsonl'
    if history.exists():
        write_rows(history,[item for item in read_rows(history) if item['optimizer_updates']<=state.optimizer_updates])
    started=time.monotonic()
    while state.optimizer_updates<parameters['target_updates']:
        ids=order[state.cursor:state.cursor+8]
        if len(ids)!=8:
            raise ValueError('This bounded pilot must remain within one training epoch')
        features=[dataset.get(identifier) for identifier in ids]
        frames=sum(len(item['labels']) for item in features)
        model.train();optimizer.zero_grad(set_to_none=True)
        rate=parameters['learning_rate']*min(1.,(state.optimizer_updates+1)/parameters['warmup_steps'])
        for group in optimizer.param_groups:group['lr']=rate
        probability=parameters['max_self_condition_probability']*min(1.,(state.optimizer_updates+1)/parameters['self_condition_warmup'])
        losses=[]
        began=time.monotonic()
        for offset in range(0,8,2):
            from balvoice.tts.model import collate_tts
            batch=collate_tts(processor,features[offset:offset+2],vectors,model.config.reduction_factor)
            if probability:
                predicted=first_pass_predictions(model,batch)
                generator=torch.Generator().manual_seed(20261209+state.optimizer_updates*7+offset)
                batch['decoder_input_values']=decoder_training_inputs(batch['labels'],predicted,
                    model.config.reduction_factor,probability,generator)
            loss=model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError('Non-finite pilot training loss')
            count=sum(len(item['labels']) for item in features[offset:offset+2])
            (loss*count/frames).backward()
            losses.append((loss.item(),count))
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad]+[vectors],1.)
        optimizer.step()
        state=state.advance(len(ids),len(selected))
        measured=None
        if state.optimizer_updates==parameters['target_updates']:
            measured=measure_loss(model,dataset,val_ids,vectors)['frame_weighted_loss']
            state=replace(state,best_validation_loss=measured)
        if state.optimizer_updates==1 or state.optimizer_updates%25==0 or measured is not None:
            save_tts_checkpoint(model,processor,vectors,optimizer,state,identity,run/'checkpoints',measured)
        item={'phase':'training','arm':arm,'smoke':smoke,'optimizer_updates':state.optimizer_updates,
            'examples_seen':state.examples_seen,'training_loss':sum(value*count for value,count in losses)/frames,
            'sampling_probability':probability,'step_seconds':time.monotonic()-began,'target_updates':parameters['target_updates']}
        with history.open('a') as handle:handle.write(json.dumps(item)+'\n')
        write_json(status,item)
    before=measure_loss(model,dataset,val_ids,vectors)['frame_weighted_loss']
    if arm!='parent':
        snapshot,_=discover_tts_checkpoints(run/'checkpoints',identity)
        del model,optimizer;gc.collect()
        model,processor=load_tts(config,adapter=snapshot)
        vectors=load_file(snapshot/'speaker_vectors.safetensors')['speaker_vectors']
    after=measure_loss(model,dataset,val_ids,vectors)['frame_weighted_loss']
    if abs(before-after)>1e-5*max(1.,abs(before)):
        raise ValueError('Pilot save/reload changed fixed validation loss')
    write_json(status,{'phase':'validation_generation','arm':arm,'smoke':smoke,
                      'optimizer_updates':state.optimizer_updates,'adapter_reload_pass':True if arm!='parent' else None})
    synthesis=synthesize_checks(model,processor,vectors,voices,generation,processed,run,config)
    result={'purpose':parameters['purpose'],'arm':arm,'optimizer_updates':state.optimizer_updates,
        'examples_seen':state.examples_seen,'validation_subset_loss':after,'validation_records':len(val_ids),
        'adapter_reload_pass':True if arm!='parent' else None,'loaded_verified_parent':True,
        'synthesis_checks':synthesis,'elapsed_seconds':time.monotonic()-started,
        'native_quality_passed':False,'fully_trained_release':False,'public_release_ready':False,
        'pilot_complete':True,'trained_weights_replaced':False}
    write_json(run/'evaluation.json',result)
    write_json(status,dict(result,phase='complete'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('arm',choices=['parent','baseline','self_condition'])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    try:
        main(args.root,args.arm,args.smoke)
    except Exception as exc:
        label=('smoke_' if args.smoke else '')+args.arm
        write_json(args.root/f'tts_generation_pilot_{label}_status.json',{'phase':'failed','error_type':type(exc).__name__,'error':str(exc)[:700]})
        raise
