import os
import pytest

pytestmark=pytest.mark.skipif(os.environ.get('BALVOICE_REAL_MODEL_TEST')!='1',reason='Torch tests run on Linux server')


def test_decoder_self_conditioning_preserves_shift_and_padding():
    import torch
    from balvoice.tts.decoder_inputs import decoder_training_inputs
    labels=torch.tensor([[[10.],[20.],[30.],[40.]],[[10.],[20.],[-100.],[-100.]]])
    predicted=torch.tensor([[[1.],[2.],[3.],[4.]],[[1.],[2.],[3.],[4.]]],requires_grad=True)
    original=decoder_training_inputs(labels,predicted,2,0.,torch.Generator().manual_seed(1))
    assert torch.equal(original,torch.tensor([[[0.],[20.]],[[0.],[20.]]]))
    mixed=decoder_training_inputs(labels,predicted,2,1.,torch.Generator().manual_seed(1))
    assert torch.equal(mixed,torch.tensor([[[0.],[2.]],[[0.],[20.]]]))
    assert not mixed.requires_grad
    assert torch.equal(labels[1,2:],torch.full((2,1),-100.))


def test_decoder_self_conditioning_is_seeded_and_rejects_invalid_inputs():
    import torch
    from balvoice.tts.decoder_inputs import decoder_training_inputs
    labels=torch.arange(64,dtype=torch.float32).reshape(1,32,2)
    predictions=-labels
    first=decoder_training_inputs(labels,predictions,2,.5,torch.Generator().manual_seed(100))
    second=decoder_training_inputs(labels,predictions,2,.5,torch.Generator().manual_seed(100))
    assert torch.equal(first,second)
    for probability in [-.1,1.1,float('nan')]:
        with pytest.raises(ValueError):decoder_training_inputs(labels,predictions,2,probability,None)
    with pytest.raises(ValueError):decoder_training_inputs(labels,predictions[:,:3],2,.5,None)
    with pytest.raises(ValueError):decoder_training_inputs(labels[:,:3],predictions[:,:3],2,.5,None)


def test_first_pass_preserves_rng_training_mode_and_batchnorm_state(monkeypatch):
    from pathlib import Path
    import torch
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'training'))
    from pilot_tts_generation import first_pass_predictions

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm=torch.nn.BatchNorm1d(3)

        def forward(self,values):
            result=self.norm(values.transpose(1,2)).transpose(1,2)
            return result,result,torch.ones(1)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.speech_decoder_postnet=Head()

        def forward(self,labels):
            torch.rand(1)  # SpeechT5 prenet dropout consumes RNG even at inference.
            return self.speech_decoder_postnet(labels)[0]

    model=Model().train()
    before={name:value.clone() for name,value in model.named_buffers()}
    rng=torch.get_rng_state().clone()
    result=first_pass_predictions(model,{'labels':torch.ones(2,4,3)})
    assert result.shape==(2,4,3) and not result.requires_grad
    assert model.training and model.speech_decoder_postnet.training
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(value,before[name]) for name,value in model.named_buffers())
    assert not model.speech_decoder_postnet._forward_hooks
