#!/usr/bin/env python3
"""Runs inside an engine's own virtual environment and prints '[start --> end] text' lines as it recognises, the same shape
the other engines print, so the job reads every engine the same way.

    asr_runner.py <engine> <wav> <language> --model ID --ffmpeg PATH
"""
import argparse, gc, os, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

def configure_output():
    # The host decodes runner pipes as UTF-8, including under Windows code pages.
    if sys.platform != 'win32': return
    for stream in (sys.stdout, sys.stderr):
        try: stream.reconfigure(encoding='utf-8', errors='replace')
        except (AttributeError, OSError, ValueError): pass

def stamp(seconds):
    seconds = max(0.0, float(seconds)); h, rest = divmod(seconds, 3600); m, s = divmod(rest, 60)
    return f'{int(h):02d}:{int(m):02d}:{s:06.3f}'
def emit(start, end, text):
    text = ' '.join(str(text).split())
    if text: print(f'[{stamp(start)} --> {stamp(max(end, start))}] {text}', flush=True)

NAMES = {'zh': 'Chinese', 'en': 'English', 'ja': 'Japanese', 'ko': 'Korean', 'de': 'German', 'fr': 'French', 'es': 'Spanish', 'ru': 'Russian', 'pt': 'Portuguese', 'it': 'Italian'}

def diagnostic(message):
    print('[asr] ' + message, file=sys.stderr, flush=True)

def compute_candidates(ctranslate2):
    """Probe actual backend support, not just the presence of a CUDA device."""
    candidates = []
    try:
        if ctranslate2.get_cuda_device_count() > 0:
            supported = ctranslate2.get_supported_compute_types('cuda')
            diagnostic('CUDA supports: ' + ', '.join(sorted(supported)))
            precision = next((p for p in ('float16', 'int8_float16', 'int8_float32', 'int8', 'float32') if p in supported), None)
            if precision: candidates.append(('cuda', precision))
    except (RuntimeError, ValueError):
        diagnostic('CUDA capability probe failed; using CPU fallback')
    # CPU float32 remains a safe last attempt when the capability probe itself fails.
    try:
        supported = ctranslate2.get_supported_compute_types('cpu')
        diagnostic('CPU supports: ' + ', '.join(sorted(supported)))
    except (RuntimeError, ValueError):
        diagnostic('CPU capability probe failed; trying float32')
        supported = {'float32'}
    candidates.extend(('cpu', p) for p in ('int8', 'float32') if p in supported)
    if not candidates: raise RuntimeError('No supported CUDA/CPU compute type for faster-whisper')
    return candidates

BACKEND_ERROR = re.compile(r'cuda|cudnn|cublas|compute type|out of memory', re.I)

def transcribe_faster(args, samples, model_factory, candidates):
    for index, (device, precision) in enumerate(candidates):
        emitted = False; model = None
        diagnostic(f'Using {device} compute_type={precision}')
        try:
            model = model_factory(args.model, device=device, compute_type=precision)
            segments, _ = model.transcribe(samples, language=None if args.language == 'auto' else args.language, vad_filter=True, condition_on_previous_text=False, beam_size=5,
                                          initial_prompt=' '.join(x for x in (args.context, '以下是普通话的句子。' if args.language == 'zh' else '') if x) or None)
            for segment in segments:
                emit(segment.start, segment.end, segment.text)
                emitted = True
            return
        except (RuntimeError, ValueError) as error:
            # A lazy CUDA failure may appear on the first segment. Never restart after emitting subtitles:
            # that would duplicate a partial transcript. Model/file/download errors are not backend failures.
            if emitted or index + 1 == len(candidates) or not BACKEND_ERROR.search(str(error)): raise
            diagnostic(f'{device}/{precision} backend failed ({type(error).__name__}: {str(error)[:200]}); falling back to CPU')
            model = None; gc.collect()

def faster_whisper(args):
    from faster_whisper import WhisperModel
    import ctranslate2
    candidates = compute_candidates(ctranslate2)
    # The job's audio is already 16 kHz mono PCM: read it directly instead of letting the library decode it with PyAV
    # (faster-whisper 1.2 and PyAV 19 disagree about an argument, and the decoder is not needed here).
    import numpy, wave
    with wave.open(args.wav, 'rb') as audio: samples = numpy.frombuffer(audio.readframes(audio.getnframes()), dtype=numpy.int16).astype(numpy.float32) / 32768.0
    transcribe_faster(args, samples, WhisperModel, candidates)

def qwen3(args):
    # Qwen3-ASR returns text for a piece of audio, not timing: cut at pauses like a cloud service and put the pieces back.
    import asr_cloud
    from mlx_qwen3_asr import Session
    env = dict(os.environ)
    total = float(args.total)
    chunks = asr_cloud.plan_chunks(asr_cloud.silences(args.wav, args.ffmpeg, env), total)
    session = Session(model=args.model)
    scratch = Path(tempfile.mkdtemp(prefix='qwen3-'))
    try:
        for index, (start, end) in enumerate(chunks):
            path = scratch / f'c{index}.wav'
            subprocess.run([args.ffmpeg, '-y', '-loglevel', 'error', '-ss', f'{start:.3f}', '-t', f'{end - start:.3f}', '-i', args.wav, '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(path)], check=True, env=env, timeout=300)
            try: result = session.transcribe(str(path), language=None if args.language == 'auto' else NAMES.get(args.language), context=args.context)
            finally: path.unlink(missing_ok=True)
            for cue in asr_cloud.cues_from(asr_cloud.tidy(getattr(result, 'text', '') or ''), None, start, end): emit(cue['start'], cue['end'], cue['text'])
    finally:
        for leftover in scratch.glob('*'): leftover.unlink(missing_ok=True)
        scratch.rmdir()

# ---- sherpa-onnx engines (SenseVoice / Paraformer / Qwen3-ASR) ------------------------------------------------------
# One runtime, several models, all CPU-only: the same approach as SmartSub. The weights come from the snapshot the helper
# already downloaded, so nothing is fetched here.
SENTENCE_END, SOFT_END = '。！？!?；;…', '，,、：:'
def read_wave(path):
    """The whole file as int16 samples. One call, because slicing pieces out of memory is far cheaper than asking ffmpeg
    for every piece."""
    import wave
    import numpy
    with wave.open(str(path), 'rb') as audio:
        if audio.getframerate() != 16000 or audio.getnchannels() != 1: raise RuntimeError('音频不是 16 kHz 单声道')
        return numpy.frombuffer(audio.readframes(audio.getnframes()), dtype=numpy.int16)
def pieces(path, total, ffmpeg, env):
    """Decode durations grow faster than the audio does (a 5-minute file took ~19x a 1-minute one), so cut at pauses:
    the same chunking a cloud provider gets, about 20 s each."""
    import asr_cloud
    return asr_cloud.plan_chunks(asr_cloud.silences(path, ffmpeg, env), total)
def decode_piece(recognizer, raw, start, end):
    import numpy
    stream = recognizer.create_stream(); stream.accept_waveform(16000, raw[int(start * 16000):int(end * 16000)].astype(numpy.float32) / 32768.0)
    recognizer.decode_stream(stream)
    return stream.result
def threads():
    return max(1, min(4, os.cpu_count() or 2))
def token_text(tokens, bpe):
    """The words a list of tokens spells. Paraformer marks a continued word with '@@'; SenseVoice carries its own spaces."""
    import asr_cloud
    if not bpe: return asr_cloud.tidy(''.join(tokens))
    words, current = [], ''
    for token in tokens:
        if token.endswith('@@'): current += token[:-2]
        else: words.append(current + token); current = ''
    if current: words.append(current)
    out = ''
    for word in words:
        if re.search(r'[A-Za-z0-9]', word) and out and not out.endswith(' '): out += ' '
        out += word
    return asr_cloud.tidy(out)
def cues_from_tokens(tokens, timestamps, total, bpe):
    """Cut the token stream into subtitle cues at punctuation, a pause, or about 12 seconds, and keep each cue's times."""
    cues, buffer, start = [], [], None
    for index, token in enumerate(tokens):
        if start is None: start = float(timestamps[index])
        buffer.append(token)
        following = float(timestamps[index + 1]) if index + 1 < len(timestamps) else total
        text = token_text(buffer, bpe); tail = token.rstrip()[-1:]
        if text and (tail in SENTENCE_END or (tail in SOFT_END and len(text) >= 8) or following - float(timestamps[index]) >= 0.9 or following - start >= 12):
            cues.append({'start': round(start, 2), 'end': round(min(following, total), 2), 'text': text}); buffer, start = [], None
    if buffer:
        text = token_text(buffer, bpe)
        if text: cues.append({'start': round(start, 2), 'end': round(float(total), 2), 'text': text})
    return cues
def sherpa_token_engine(args, kind):
    import asr_cloud, sherpa_onnx
    folder = Path(args.model)
    if kind == 'sensevoice':
        language = args.language if args.language in ('zh', 'en', 'ja', 'ko', 'yue') else 'auto'
        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(tokens=str(folder / 'tokens.txt'), model=str(folder / 'model.int8.onnx'), num_threads=threads(), sample_rate=16000, feature_dim=80, decoding_method='greedy_search', provider='cpu', language=language, use_itn=True)
    else:
        recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(paraformer=str(folder / 'model.int8.onnx'), tokens=str(folder / 'tokens.txt'), num_threads=threads(), sample_rate=16000, feature_dim=80, decoding_method='greedy_search', provider='cpu')
    raw = read_wave(args.wav); total = len(raw) / 16000.0
    for start, end in pieces(args.wav, total, args.ffmpeg, dict(os.environ)):
        result = decode_piece(recognizer, raw, start, end)
        tokens, timestamps = result.tokens or [], result.timestamps or []
        if not tokens or len(tokens) != len(timestamps):
            text = asr_cloud.tidy(result.text or '')
            if text: emit(start, end, text)
            continue
        shifted = [start + float(value) for value in timestamps]
        for cue in cues_from_tokens(tokens, shifted, end, kind != 'sensevoice'): emit(cue['start'], cue['end'], cue['text'])
def qwen3_sherpa(args):
    # Qwen3-ASR returns text without timing: cut at pauses like a cloud service and put the sentences back on the timeline.
    import asr_cloud, sherpa_onnx
    folder = Path(args.model)
    recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(conv_frontend=str(folder / 'conv_frontend.onnx'), encoder=str(folder / 'encoder.int8.onnx'), decoder=str(folder / 'decoder.int8.onnx'), tokenizer=str(folder / 'tokenizer'), num_threads=threads(), provider='cpu')
    raw = read_wave(args.wav); total = len(raw) / 16000.0
    for start, end in pieces(args.wav, total, args.ffmpeg, dict(os.environ)):
        result = decode_piece(recognizer, raw, start, end)
        # This model sometimes answers in Traditional characters; subtitles here are Simplified.
        try:
            from zhconv import convert as simplified
            text = simplified(asr_cloud.tidy(result.text or ''), 'zh-cn')
        except ImportError: text = asr_cloud.tidy(result.text or '')
        for cue in asr_cloud.cues_from(text, None, start, end): emit(cue['start'], cue['end'], cue['text'])

def main():
    configure_output()
    parser = argparse.ArgumentParser(); parser.add_argument('engine'); parser.add_argument('wav'); parser.add_argument('language')
    parser.add_argument('--model', required=True); parser.add_argument('--ffmpeg', required=True); parser.add_argument('--total', default='0'); parser.add_argument('--context', default='')
    args = parser.parse_args()
    engines = {'faster-whisper': faster_whisper, 'mlx-qwen3': qwen3, 'sensevoice': lambda a: sherpa_token_engine(a, 'sensevoice'), 'paraformer': lambda a: sherpa_token_engine(a, 'paraformer'), 'qwen3-sherpa': qwen3_sherpa}
    engines[args.engine](args)

if __name__ == '__main__': main()
