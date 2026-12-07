import hashlib
import math
import struct
import numpy as np

from .vad import energy_vad


def pcm_digest(samples,rate):
    values=np.asarray(samples,dtype='<f4')
    return hashlib.sha256(struct.pack('<I',rate)+values.tobytes()).hexdigest()


def analyze_audio(samples,rate,min_seconds=.25,max_seconds=30):
    values=np.asarray(samples,dtype=np.float32)
    if values.ndim!=1 or rate<=0:raise ValueError('Expected mono audio and positive rate')
    report={'duration_seconds':len(values)/rate,'sampling_rate':rate,'samples':len(values),
        'rms':None,'peak_abs':None,'dc_offset':None,'clipping_fraction':None,'silence_fraction':None,
        'vad_method':'energy_baseline','vad_intervals':[],'human_verified':False,'quality_flags':[]}
    flags=report['quality_flags']
    if not len(values):flags.append('empty_audio')
    elif not np.isfinite(values).all():flags.append('non_finite')
    else:
        squared=values.astype(np.float64)**2
        report.update(rms=float(np.sqrt(squared.mean())),peak_abs=float(np.abs(values).max()),
            dc_offset=float(values.mean()),clipping_fraction=float(np.mean(np.abs(values)>=.995)))
        width=max(1,round(rate*.02))
        frames=np.pad(values,(0,(-len(values))%width)).reshape(-1,width)
        report['silence_fraction']=float(np.mean(np.sqrt(np.mean(frames.astype(np.float64)**2,axis=1))<.008))
        report['vad_intervals']=energy_vad(values,rate)
        if report['rms']<1e-5:flags.append('silent_audio')
        if report['clipping_fraction']>.1:flags.append('severely_clipped')
        if abs(report['dc_offset'])>.2:flags.append('large_dc_offset')
        if report['silence_fraction']>.995:flags.append('almost_all_low_energy')
    if report['duration_seconds']<min_seconds:flags.append('too_short')
    if report['duration_seconds']>max_seconds:flags.append('too_long')
    hard={'empty_audio','non_finite','silent_audio','severely_clipped','large_dc_offset','too_short','too_long'}
    report['eligible']=not hard.intersection(flags)
    report['quality_score']=None if report['rms'] is None else round(max(0,1-.5*report['silence_fraction']-report['clipping_fraction']),4)
    return report


def _at_2k(samples,rate):
    from scipy.signal import resample_poly
    divisor=math.gcd(rate,2000)
    return resample_poly(np.asarray(samples,dtype=np.float64),2000//divisor,rate//divisor)


def near_duplicate(left,right,rate,threshold=.998,max_shift_seconds=.05):
    from scipy.signal import correlate
    x=_at_2k(left,rate);y=_at_2k(right,rate)
    if not len(x) or not len(y) or abs(len(x)-len(y))>max(100,.05*min(len(x),len(y))):return False
    x=x-x.mean();y=y-y.mean()
    if np.linalg.norm(x)<1e-8 or np.linalg.norm(y)<1e-8:return False
    corr=correlate(x,y,mode='full',method='fft')
    px=np.r_[0,np.cumsum(x*x)];py=np.r_[0,np.cumsum(y*y)]
    shift=round(max_shift_seconds*2000)
    for lag in range(-shift,shift+1):
        a=max(0,lag);b=max(0,-lag);length=min(len(x)-a,len(y)-b)
        if length<.9*min(len(x),len(y)):continue
        energy=(px[a+length]-px[a])*(py[b+length]-py[b])
        if energy>0 and abs(corr[len(y)-1+lag])/math.sqrt(energy)>=threshold:return True
    return False


def acoustic_fingerprint(samples,rate):
    x=_at_2k(samples,rate)
    x=x/max(float(np.sqrt(np.mean(x*x))),1e-8)
    rows=[]
    for frame in np.array_split(x,32):
        frame=np.pad(frame,(0,max(0,128-len(frame))))
        power=np.abs(np.fft.rfft(frame,n=256))**2
        rows.append([np.log1p(power[a:b].sum()) for a,b in [(0,16),(16,32),(32,64),(64,129)]])
    features=np.asarray(rows);features-=features.mean(axis=0)
    projection=np.random.default_rng(20261207).normal(size=(64,128))
    signs=projection@features.ravel()>=0
    number=sum(int(flag)<<index for index,flag in enumerate(signs))
    return f'{number:016x}'
