"""Energy VAD baseline; it does not certify that a recording contains speech."""
import numpy as np


def energy_vad(samples,rate,threshold=.008,frame_ms=20,min_seconds=.08,pad_seconds=.02):
    samples=np.asarray(samples,dtype=np.float32)
    if samples.ndim!=1 or rate<=0:raise ValueError('Expected mono audio and positive rate')
    if not len(samples) or not np.isfinite(samples).all():return []
    width=max(1,round(rate*frame_ms/1000))
    padded=np.pad(samples,(0,(-len(samples))%width)).reshape(-1,width)
    rms=np.sqrt(np.mean(padded.astype(np.float64)**2,axis=1))
    active=rms>=threshold
    regions=[];start=None
    for i,flag in enumerate(np.r_[active,False]):
        if flag and start is None:start=i
        elif not flag and start is not None:
            begin=start*width/rate;end=min(i*width,len(samples))/rate
            if end-begin>=min_seconds:
                begin=max(0,begin-pad_seconds);end=min(len(samples)/rate,end+pad_seconds)
                if regions and begin-regions[-1]['end']<=.1:regions[-1]['end']=end
                else:regions.append({'start':begin,'end':end})
            start=None
    return regions
