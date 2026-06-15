import numpy as np

SAMPLE_RATE = 44100
CHUNK_SIZE  = 4096

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F',
              'F#', 'G', 'G#', 'A', 'A#', 'B']

def apply_fft(audio_chunk, sample_rate):
    window       = np.hanning(len(audio_chunk))
    windowed     = audio_chunk * window
    fft_result   = np.fft.rfft(windowed)
    fft_mag      = np.abs(fft_result)
    frequencies  = np.fft.rfftfreq(len(audio_chunk), d=1.0 / sample_rate)
    return frequencies, fft_mag


def parabolic_interpolation(magnitude, peak_idx):
    if peak_idx <= 0 or peak_idx >= len(magnitude) - 1:
        return peak_idx
    alpha = magnitude[peak_idx - 1]
    beta  = magnitude[peak_idx]
    gamma = magnitude[peak_idx + 1]
    denom = (alpha - 2 * beta + gamma)
    if denom == 0:
        return peak_idx
    offset = 0.5 * (alpha - gamma) / denom
    return peak_idx + offset


def get_dominant_frequency(audio_chunk, sample_rate):
    frequencies, fft_mag = apply_fft(audio_chunk, sample_rate)

    low_idx  = np.searchsorted(frequencies, 50)
    high_idx = np.searchsorted(frequencies, 2000)

    # Find peak in target range
    peak_idx_local = np.argmax(fft_mag[low_idx:high_idx])
    peak_idx       = peak_idx_local + low_idx

    # Sub-bin interpolation for better accuracy
    precise_idx    = parabolic_interpolation(fft_mag, peak_idx)
    bin_width      = frequencies[1] - frequencies[0]
    dominant_freq  = precise_idx * bin_width

    return dominant_freq, frequencies, fft_mag


def frequency_to_note(freq):
    if freq <= 0:
        return None, None, None

    note_number  = 12 * np.log2(freq / 440.0) + 69
    nearest_note = round(note_number)

    note_name  = NOTE_NAMES[nearest_note % 12]
    octave     = (nearest_note // 12) - 1
    ideal_freq = 440.0 * (2 ** ((nearest_note - 69) / 12.0))
    cents      = 1200 * np.log2(freq / ideal_freq)

    return note_name, octave, cents