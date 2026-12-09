"""Seeded, detached decoder inputs for a bounded self-conditioning experiment."""
import math


def decoder_training_inputs(labels, predictions, reduction_factor, probability, generator):
    import torch
    if (not isinstance(reduction_factor,int) or reduction_factor<1
            or not isinstance(probability,(int,float)) or not math.isfinite(probability)
            or not 0<=probability<=1):
        raise ValueError('Invalid decoder-input sampling policy')
    if (labels.ndim!=3 or predictions.shape!=labels.shape
            or labels.shape[1]<reduction_factor or labels.shape[1]%reduction_factor
            or labels.device!=predictions.device or not labels.is_floating_point()
            or not torch.isfinite(labels).all() or not torch.isfinite(predictions).all()):
        raise ValueError('Invalid aligned decoder-input tensors')
    target=labels.detach()[:,reduction_factor-1::reduction_factor]
    predicted=predictions.detach()[:,reduction_factor-1::reduction_factor]
    original_inputs=torch.zeros_like(target)
    predicted_inputs=torch.zeros_like(predicted)
    original_inputs[:,1:]=target[:,:-1]
    predicted_inputs[:,1:]=predicted[:,:-1]
    original_inputs.masked_fill_(original_inputs==-100,0.)
    predicted_inputs.masked_fill_(predicted_inputs==-100,0.)
    valid=(target!=-100).any(dim=-1,keepdim=True)
    replace=torch.rand((*target.shape[:2],1),device=labels.device,generator=generator)<probability
    return torch.where(replace&valid,predicted_inputs,original_inputs).detach()
