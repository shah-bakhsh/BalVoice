from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import subprocess
import wave

import numpy as np


class AudioDecodeError(ValueError):
    pass


class AudioPolicyError(AudioDecodeError):
    pass


@dataclass
class AudioBuffer:
    samples:np.ndarray
    sampling_rate:int
    capped:bool=False
    source_sampling_rate:int|None=None
    source_channels:int|None=None
    backend:str='unknown'

    @property
    def duration_seconds(self):return len(self.samples)/self.sampling_rate


def _wave_decode(path,rate,maximum):
    with wave.open(str(path),'rb') as handle:
        source_rate=handle.getframerate();channels=handle.getnchannels();width=handle.getsampwidth()
        rates={4000,8000,11025,12000,16000,22050,24000,32000,44100,48000,88200,96000,176400,192000}
        if source_rate not in rates:
            raise AudioPolicyError('WAV source rate is outside the bounded resampling policy')
        if handle.getcomptype()!='NONE' or width not in (1,2,3,4) or not 1<=channels<=8:
            raise AudioDecodeError('Unsupported PCM WAV format')
        count=min(handle.getnframes(),math.ceil(maximum*source_rate))
        capped=count<handle.getnframes();raw=handle.readframes(count)
    if len(raw)!=count*channels*width:raise AudioDecodeError('Incomplete WAV sample data')
    if width==1:values=(np.frombuffer(raw,dtype=np.uint8).astype(np.float32)-128)/128
    elif width==2:values=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768
    elif width==4:values=np.frombuffer(raw,dtype='<i4').astype(np.float32)/2147483648
    else:
        data=np.frombuffer(raw,dtype=np.uint8).reshape(-1,3).astype(np.int32)
        values=data[:,0]|(data[:,1]<<8)|(data[:,2]<<16)
        values=((values^0x800000)-0x800000).astype(np.float32)/8388608
    values=values.reshape(-1,channels).mean(axis=1)
    if source_rate!=rate:
        from scipy.signal import resample_poly
        divisor=math.gcd(source_rate,rate)
        values=resample_poly(values,rate//divisor,source_rate//divisor)
    values=np.asarray(values[:math.ceil(maximum*rate)],dtype=np.float32)
    return AudioBuffer(values,rate,capped,source_rate,channels,'pcm_wave')


def decode_audio(path,sample_rate=16000,max_seconds=31,timeout=30,ffmpeg=None):
    path=Path(path)
    if (isinstance(sample_rate,bool) or not isinstance(sample_rate,int) or not 4000<=sample_rate<=192000
            or not math.isfinite(max_seconds) or max_seconds<=0):
        raise ValueError('Invalid audio rate/duration limits')
    if not path.is_file() or path.stat().st_size==0:raise AudioDecodeError('Missing or empty audio file')
    if path.suffix.lower()=='.wav':
        try:return _wave_decode(path,sample_rate,max_seconds)
        except AudioPolicyError:raise
        except (wave.Error,EOFError,AudioDecodeError,ValueError):pass
    executable=ffmpeg or shutil.which('ffmpeg')
    if not executable:raise AudioDecodeError('FFmpeg is required to decode this audio container')
    command=[str(executable),'-nostdin','-hide_banner','-loglevel','error','-xerror','-threads','1',
        '-i',str(path),'-vn','-ac','1','-ar',str(sample_rate),'-t',str(max_seconds),'-f','f32le','pipe:1']
    try:result=subprocess.run(command,capture_output=True,timeout=timeout,check=False)
    except (subprocess.TimeoutExpired,OSError) as exc:raise AudioDecodeError('Audio decoder could not finish within its limit') from exc
    if result.returncode or len(result.stdout)%4:raise AudioDecodeError('Audio decoding failed')
    samples=np.frombuffer(result.stdout,dtype='<f4').copy()
    if len(samples)==0:raise AudioDecodeError('Audio decoder returned no samples')
    return AudioBuffer(samples,sample_rate,len(samples)>=math.ceil(max_seconds*sample_rate),backend='ffmpeg')
