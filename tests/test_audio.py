import hashlib
import wave

import numpy as np
import pytest

from balvoice.audio.decode import AudioDecodeError,decode_audio
from balvoice.audio.quality import analyze_audio,pcm_digest,near_duplicate
from balvoice.audio.vad import energy_vad


def wav(path,samples,rate=16000):
    values=np.asarray(samples)
    with wave.open(str(path),'wb') as handle:
        handle.setnchannels(1 if values.ndim==1 else values.shape[1])
        handle.setsampwidth(2);handle.setframerate(rate)
        handle.writeframes(np.rint(np.clip(values,-1,1)*32767).astype('<i2').tobytes())
    return path


def tone(seconds=1,rate=16000,frequency=440):
    return (0.2*np.sin(2*np.pi*frequency*np.arange(round(seconds*rate))/rate)).astype('float32')


def test_decode_stereo_to_mono_with_actual_duration(tmp_path):
    signal=tone()
    result=decode_audio(wav(tmp_path/'stereo.wav',np.column_stack([signal,signal])))
    assert result.sampling_rate==16000 and result.samples.ndim==1
    assert len(result.samples)==16000 and result.duration_seconds==1
    assert not result.capped
    assert np.max(np.abs(result.samples-signal))<0.0001


def test_resampling_preserves_duration(tmp_path):
    result=decode_audio(wav(tmp_path/'8k.wav',tone(.75,8000),8000))
    assert result.sampling_rate==16000 and abs(result.duration_seconds-.75)<0.001


def test_out_of_policy_wav_header_is_rejected_before_unbounded_resampling(tmp_path):
    source = wav(tmp_path / 'rate.wav', np.zeros(40), rate=4_000_000)
    with pytest.raises(AudioDecodeError, match='source rate'):
        decode_audio(source, ffmpeg='this-command-must-not-be-run')


def test_decoder_limits_are_explicit_not_silent_training_truncation(tmp_path):
    result=decode_audio(wav(tmp_path/'long.wav',tone(2)),max_seconds=.5)
    assert result.capped and len(result.samples)==8000


def test_corrupt_audio_is_rejected(tmp_path):
    path=tmp_path/'broken.wav';path.write_bytes(b'not an audio recording')
    with pytest.raises(AudioDecodeError):decode_audio(path)


def test_valid_signal_quality_is_measured():
    report=analyze_audio(tone(),16000)
    assert report['eligible'] and report['duration_seconds']==1
    assert report['clipping_fraction']==0
    assert report['rms']==pytest.approx(.2/np.sqrt(2),abs=.001)
    assert report['vad_method']=='energy_baseline'


@pytest.mark.parametrize('samples,reason',[(np.zeros(16000),'silent_audio'),
    (np.ones(16000),'severely_clipped'),(np.full(16000,np.nan),'non_finite'),
    (np.zeros(0),'empty_audio')])
def test_invalid_signal_is_not_marked_as_verified_speech(samples,reason):
    report=analyze_audio(samples,16000)
    assert not report['eligible'] and reason in report['quality_flags']
    assert report['human_verified'] is False


def test_energy_vad_intervals_are_bounded_and_cover_the_test_tone():
    samples=np.concatenate([np.zeros(4000),tone(.25),np.zeros(4000)])
    intervals=energy_vad(samples,16000)
    assert len(intervals)==1
    assert .20<=intervals[0]['start']<=.27 and .48<=intervals[0]['end']<=.55
    assert all(0<=row['start']<row['end']<=.75 for row in intervals)


def test_decoded_pcm_hash_includes_rate_and_is_repeatable():
    signal=tone()
    assert pcm_digest(signal,16000)==pcm_digest(signal.copy(),16000)
    assert pcm_digest(signal,16000)!=pcm_digest(signal,8000)
    assert len(pcm_digest(signal,16000))==64


def test_near_duplicate_check_rejects_a_different_waveform():
    signal=tone()
    rng=np.random.default_rng(5)
    assert near_duplicate(signal,signal*.5+rng.normal(0,.00001,len(signal)),16000)
    assert not near_duplicate(signal,tone(frequency=660),16000)
