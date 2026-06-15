============================================================
  🎵 REAL-TIME PITCH DETECTOR & CHROMATIC TUNER
  DSP Project | Python | FFT-Based Frequency Analysis
============================================================

PROJECT DESCRIPTION:
  This project uses DSP (Digital Signal Processing) to capture
  live audio from the microphone, analyze it using FFT (Fast
  Fourier Transform), detect the musical note being played or
  sung, and display whether you are IN TUNE, SHARP, or FLAT
  in real-time with a beautiful animated UI.

------------------------------------------------------------
HOW TO RUN (Step by step):
------------------------------------------------------------

  STEP 1: Install dependencies
    Open terminal / VS Code terminal and run:
      pip install -r requirements.txt

  STEP 2: Run the app
      python main.py

  STEP 3: Click "▶ START LISTENING" and play/sing any note!

------------------------------------------------------------
FILES:
------------------------------------------------------------
  main.py       →  UI and main application logic
  dsp_core.py   →  All DSP functions (FFT, note detection)
  requirements.txt → Libraries to install

------------------------------------------------------------
DSP CONCEPTS USED:
------------------------------------------------------------
  1. Sampling          – Audio captured at 44,100 samples/sec
  2. Hanning Window    – Reduces spectral leakage before FFT
  3. FFT               – Converts time-domain → frequency-domain
  4. Peak Detection    – Finds the strongest frequency in signal
  5. Note Mapping      – Maps frequency to musical note (A=440Hz)
  6. Cents Calculation – Measures how sharp/flat the note is

------------------------------------------------------------
WHAT MAKES THIS UNIQUE vs classmates' projects:
------------------------------------------------------------
  ✅ Not noise reduction
  ✅ Not an equalizer
  ✅ Not speech transformation
  ✅ Not heartbeat analysis
  ✅ Not audio security
  ✅ Real-time musical tuning – like a guitar tuner app!

============================================================
