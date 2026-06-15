
import tkinter as tk
from tkinter import font as tkfont
import numpy as np
import sounddevice as sd
import threading
import math
import colorsys
from collections import deque
from dsp_core import get_dominant_frequency, frequency_to_note, SAMPLE_RATE, CHUNK_SIZE

FREQ_HISTORY_SIZE   = 8     
CENTS_SMOOTH_ALPHA  = 0.18  
SILENCE_THRESHOLD   = 0.012 
STABILITY_FRAMES    = 4     


BG          = "#0a0a12"
PANEL       = "#12121f"
BORDER      = "#1e1e32"
ACCENT_MAIN = "#7c5cfc"   
ACCENT_WARM = "#fc5c7d"  
GREEN_TUNE  = "#2fffb4"   
ORANGE_WARN = "#ffa040"
TEXT_DIM    = "#3a3a5c"
TEXT_MID    = "#7878a8"
TEXT_BRIGHT = "#d8d8f0"
WHITE       = "#ffffff"


class PitchTunerApp:

    def __init__(self, root):
        self.root     = root
        self.running  = False

        # ── Smoothing state ──
        self.freq_history   = deque(maxlen=FREQ_HISTORY_SIZE)
        self.smooth_cents   = 0.0
        self.display_cents  = 0.0   # for needle animation
        self.stable_note    = None
        self.stable_octave  = None
        self.stable_count   = 0
        self.last_freq      = 0.0

        # ── Waveform ring buffer ──
        self.wave_buffer = deque(maxlen=200)

        self.root.title("Pitch Detector – Chromatic Tuner")
        self.root.geometry("860x680")
        self.root.resizable(False, False)
        self.root.configure(bg=BG)

        self._build_ui()
        self._animate()   # start render loop


    def _build_ui(self):

        # ── Header bar ──────────────────────────────────────
        hdr = tk.Frame(self.root, bg=PANEL, height=52)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        tk.Label(hdr, text="◈  CHROMATIC TUNER",
                 font=("Courier", 14, "bold"),
                 bg=PANEL, fg=ACCENT_MAIN).pack(side="left", padx=24, pady=14)

        tk.Label(hdr, text="FFT · 44.1 kHz · A4 = 440 Hz",
                 font=("Courier", 9),
                 bg=PANEL, fg=TEXT_DIM).pack(side="right", padx=24)

        # ── Main canvas (gauge) ──────────────────────────────
        self.canvas = tk.Canvas(self.root, width=860, height=310,
                                bg=BG, highlightthickness=0)
        self.canvas.pack()
        self._draw_gauge_base()

        # ── Note + Frequency display row ─────────────────────
        mid = tk.Frame(self.root, bg=BG)
        mid.pack(fill="x", padx=40, pady=(2, 0))

        # Left: note name + octave
        note_frame = tk.Frame(mid, bg=PANEL, padx=20, pady=10,
                               relief="flat", bd=0)
        note_frame.pack(side="left")

        tk.Label(note_frame, text="NOTE", font=("Courier", 8),
                 bg=PANEL, fg=TEXT_DIM).pack(anchor="w")

        self.note_label = tk.Label(note_frame, text="--",
                                   font=("Courier", 64, "bold"),
                                   bg=PANEL, fg=WHITE,
                                   width=4, anchor="w")
        self.note_label.pack()

        self.octave_label = tk.Label(note_frame, text="",
                                     font=("Courier", 14),
                                     bg=PANEL, fg=TEXT_MID)
        self.octave_label.pack(anchor="w")

        # Center: tuning status
        status_frame = tk.Frame(mid, bg=BG)
        status_frame.pack(side="left", expand=True)

        self.status_icon = tk.Label(status_frame, text="◌",
                                    font=("Courier", 42, "bold"),
                                    bg=BG, fg=TEXT_DIM)
        self.status_icon.pack(pady=(8, 0))

        self.status_label = tk.Label(status_frame,
                                     text="Press START",
                                     font=("Courier", 13, "bold"),
                                     bg=BG, fg=TEXT_MID)
        self.status_label.pack()

        self.cents_label = tk.Label(status_frame, text="",
                                    font=("Courier", 10),
                                    bg=BG, fg=TEXT_DIM)
        self.cents_label.pack()

        # Right: frequency + info
        info_frame = tk.Frame(mid, bg=PANEL, padx=20, pady=10)
        info_frame.pack(side="right")

        tk.Label(info_frame, text="FREQUENCY", font=("Courier", 8),
                 bg=PANEL, fg=TEXT_DIM).pack(anchor="e")

        self.freq_label = tk.Label(info_frame, text="---.- Hz",
                                   font=("Courier", 28, "bold"),
                                   bg=PANEL, fg=TEXT_BRIGHT)
        self.freq_label.pack(anchor="e")

        tk.Label(info_frame, text="IDEAL", font=("Courier", 8),
                 bg=PANEL, fg=TEXT_DIM).pack(anchor="e", pady=(8, 0))

        self.ideal_label = tk.Label(info_frame, text="---.- Hz",
                                    font=("Courier", 14),
                                    bg=PANEL, fg=TEXT_MID)
        self.ideal_label.pack(anchor="e")

        # ── Waveform canvas ───────────────────────────────────
        wave_frame = tk.Frame(self.root, bg=PANEL, pady=0)
        wave_frame.pack(fill="x", padx=40, pady=(10, 0))

        tk.Label(wave_frame, text="LIVE WAVEFORM",
                 font=("Courier", 8), bg=PANEL, fg=TEXT_DIM).pack(anchor="w", padx=10)

        self.wave_canvas = tk.Canvas(wave_frame, width=780, height=60,
                                     bg=PANEL, highlightthickness=0)
        self.wave_canvas.pack(padx=10, pady=(0, 6))

        # ── Cents bar ─────────────────────────────────────────
        bar_outer = tk.Frame(self.root, bg=BG)
        bar_outer.pack(fill="x", padx=40, pady=8)

        bar_row = tk.Frame(bar_outer, bg=BG)
        bar_row.pack()

        tk.Label(bar_row, text="FLAT", font=("Courier", 9, "bold"),
                 bg=BG, fg=ACCENT_WARM, width=5).pack(side="left")

        self.bar_canvas = tk.Canvas(bar_row, width=560, height=20,
                                    bg=PANEL, highlightthickness=1,
                                    highlightbackground=BORDER)
        self.bar_canvas.pack(side="left", padx=6)
        self._draw_cents_bar(0)

        tk.Label(bar_row, text="SHARP", font=("Courier", 9, "bold"),
                 bg=BG, fg=ACCENT_WARM, width=5).pack(side="left")

        # ── Bottom controls ───────────────────────────────────
        ctrl = tk.Frame(self.root, bg=BG)
        ctrl.pack(pady=12)

        self.btn = tk.Button(ctrl,
                             text="▶  START LISTENING",
                             font=("Courier", 12, "bold"),
                             bg=ACCENT_MAIN, fg=WHITE,
                             activebackground="#6040e8",
                             activeforeground=WHITE,
                             padx=32, pady=10,
                             relief="flat", cursor="hand2",
                             bd=0,
                             command=self._toggle)
        self.btn.pack(side="left", padx=8)

        self.reset_btn = tk.Button(ctrl,
                                   text="↺  RESET",
                                   font=("Courier", 11),
                                   bg=BORDER, fg=TEXT_MID,
                                   activebackground="#2a2a48",
                                   padx=20, pady=10,
                                   relief="flat", cursor="hand2",
                                   bd=0,
                                   command=self._reset)
        self.reset_btn.pack(side="left", padx=8)

    def _draw_gauge_base(self):
        self.canvas.delete("all")
        cx, cy = 430, 300   # center of semicircle (below screen)
        r_outer = 260
        r_inner = 180
        r_tick  = 250

        # ── Colored arc zones ──
        zones = [
            (-50, -20, "#2a0a10"),
            (-20, -8,  "#2a1808"),
            (-8,   8,  "#082a1a"),
            (8,   20,  "#2a1808"),
            (20,  50,  "#2a0a10"),
        ]
        for c1, c2, col in zones:
            a1 = 180 - (c1 + 50) * 1.8
            a2 = 180 - (c2 + 50) * 1.8
            self.canvas.create_arc(
                cx - r_outer + 4, cy - r_outer + 4,
                cx + r_outer - 4, cy + r_outer - 4,
                start=min(a1, a2), extent=abs(a2 - a1),
                style="arc", outline=col, width=30)

        # ── Tick marks & labels ──
        for cents_val in range(-50, 51, 5):
            angle_deg = 180 - (cents_val + 50) * 1.8
            angle     = math.radians(angle_deg)
            is_major  = (cents_val % 10 == 0)
            is_center = (cents_val == 0)

            tick_outer = r_tick
            tick_inner = r_tick - (22 if is_major else 11)

            x1 = cx + tick_outer * math.cos(angle)
            y1 = cy - tick_outer * math.sin(angle)
            x2 = cx + tick_inner * math.cos(angle)
            y2 = cy - tick_inner * math.sin(angle)

            color = GREEN_TUNE if is_center else (TEXT_MID if is_major else TEXT_DIM)
            width = 3 if is_center else (2 if is_major else 1)
            self.canvas.create_line(x1, y1, x2, y2, fill=color, width=width)

            if is_major:
                lx = cx + (r_tick + 20) * math.cos(angle)
                ly = cy - (r_tick + 20) * math.sin(angle)
                txt = f"+{cents_val}" if cents_val > 0 else str(cents_val)
                fg  = GREEN_TUNE if is_center else TEXT_DIM
                self.canvas.create_text(lx, ly, text=txt,
                                        fill=fg, font=("Courier", 8, "bold"))

        # ── Outer arcs (decorative rings) ──
        self.canvas.create_arc(cx - r_outer, cy - r_outer,
                               cx + r_outer, cy + r_outer,
                               start=0, extent=180,
                               style="arc", outline=BORDER, width=2)
        self.canvas.create_arc(cx - r_inner, cy - r_inner,
                               cx + r_inner, cy + r_inner,
                               start=0, extent=180,
                               style="arc", outline=BORDER, width=1)

        # ── Pivot dot ──
        self.canvas.create_oval(cx - 10, cy - 10, cx + 10, cy + 10,
                                fill=ACCENT_MAIN, outline=PANEL, width=3)

        # ── Needle (initial position = center) ──
        nx = cx + (r_outer - 18) * math.cos(math.radians(90))
        ny = cy - (r_outer - 18) * math.sin(math.radians(90))
        self.needle = self.canvas.create_line(cx, cy, nx, ny,
                                              fill=TEXT_DIM, width=3,
                                              capstyle="round")

        self._gauge_cx = cx
        self._gauge_cy = cy
        self._gauge_r  = r_outer - 18

    def _update_needle(self, cents):
        cx, cy = self._gauge_cx, self._gauge_cy
        r      = self._gauge_r
        cents  = max(-50, min(50, cents))
        angle  = math.radians(180 - (cents + 50) * 1.8)

        x2 = cx + r * math.cos(angle)
        y2 = cy - r * math.sin(angle)
        self.canvas.coords(self.needle, cx, cy, x2, y2)

        if abs(cents) < 5:
            color, width = GREEN_TUNE, 4
        elif abs(cents) < 15:
            color, width = ORANGE_WARN, 3
        else:
            color, width = ACCENT_WARM, 3
        self.canvas.itemconfig(self.needle, fill=color, width=width)

    def _draw_cents_bar(self, cents):
        self.bar_canvas.delete("all")
        w, h  = 560, 20
        mid   = w // 2

        self.bar_canvas.create_rectangle(0, 0, w, h, fill=PANEL, outline="")

        # center line
        self.bar_canvas.create_line(mid, 2, mid, h - 2,
                                    fill=GREEN_TUNE, width=2)

        fill_px = int((cents / 50) * mid)
        if abs(cents) < 5:
            color = GREEN_TUNE
        elif abs(cents) < 15:
            color = ORANGE_WARN
        else:
            color = ACCENT_WARM

        if fill_px > 0:
            self.bar_canvas.create_rectangle(mid, 3, mid + fill_px, h - 3,
                                             fill=color, outline="")
        elif fill_px < 0:
            self.bar_canvas.create_rectangle(mid + fill_px, 3, mid, h - 3,
                                             fill=color, outline="")

 
    def _draw_waveform(self):
        self.wave_canvas.delete("all")
        w, h = 780, 60
        mid  = h // 2
        buf  = list(self.wave_buffer)

        if len(buf) < 4:
            return

        # Draw horizontal center line
        self.wave_canvas.create_line(0, mid, w, mid,
                                     fill=BORDER, width=1)

        # Map buffer to canvas coords
        step   = w / (len(buf) - 1)
        points = []
        for i, v in enumerate(buf):
            x = int(i * step)
            y = int(mid - v * (mid - 4))
            points.append((x, y))

        # Choose color from tuning state
        if abs(self.display_cents) < 5:
            wcolor = GREEN_TUNE
        elif abs(self.display_cents) < 15:
            wcolor = ORANGE_WARN
        else:
            wcolor = ACCENT_WARM

        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            self.wave_canvas.create_line(x1, y1, x2, y2,
                                         fill=wcolor, width=2,
                                         smooth=True)


    def _animate(self):
        # Smooth the needle
        target = self.smooth_cents
        self.display_cents += (target - self.display_cents) * CENTS_SMOOTH_ALPHA

        self._update_needle(self.display_cents)
        self._draw_cents_bar(self.display_cents)
        self._draw_waveform()

        self.root.after(16, self._animate)   # ~62 fps


    def _toggle(self):
        if not self.running:
            self.running = True
            self.btn.config(text="⏹  STOP", bg=ACCENT_WARM)
            self.status_label.config(text="Listening…", fg=TEXT_BRIGHT)
            self.status_icon.config(text="◌", fg=TEXT_MID)
            t = threading.Thread(target=self._audio_loop, daemon=True)
            t.start()
        else:
            self._stop()

    def _stop(self):
        self.running = False
        self.btn.config(text="▶  START LISTENING", bg=ACCENT_MAIN)
        self._reset_display()

    def _reset(self):
        self.freq_history.clear()
        self.smooth_cents  = 0.0
        self.display_cents = 0.0
        self.stable_note   = None
        self.stable_count  = 0
        self.wave_buffer.clear()
        self._reset_display()

    def _reset_display(self):
        self.note_label.config(text="--", fg=WHITE)
        self.octave_label.config(text="")
        self.freq_label.config(text="---.- Hz")
        self.ideal_label.config(text="---.- Hz")
        self.status_label.config(text="Press START", fg=TEXT_MID)
        self.status_icon.config(text="◌", fg=TEXT_DIM)
        self.cents_label.config(text="")
        self.smooth_cents = 0.0

    def _audio_loop(self):

        def callback(indata, frames, time, status):
            if not self.running:
                return

            audio = indata[:, 0].astype(np.float32)

            # Store downsampled waveform for display (every 4th sample → 50pts)
            downsampled = audio[::20]
            for v in downsampled:
                self.wave_buffer.append(float(v))

            # Silence detection (RMS)
            rms = float(np.sqrt(np.mean(audio ** 2)))
            if rms < SILENCE_THRESHOLD:
                self.root.after(0, self._show_silence)
                return

            # DSP pipeline
            freq, _, _ = get_dominant_frequency(audio, SAMPLE_RATE)

            # Median smoothing on frequency
            self.freq_history.append(freq)
            median_freq = float(np.median(list(self.freq_history)))

            note, octave, cents = frequency_to_note(median_freq)

            if note is not None:
                # Stability gate: only commit once note is stable
                if note == self.stable_note and octave == self.stable_octave:
                    self.stable_count += 1
                else:
                    self.stable_note   = note
                    self.stable_octave = octave
                    self.stable_count  = 1

                if self.stable_count >= STABILITY_FRAMES:
                    # Update smooth cents target
                    self.smooth_cents = float(cents)
                    self.root.after(0, self._update_ui,
                                    median_freq, note, octave, cents)

        with sd.InputStream(samplerate=SAMPLE_RATE,
                            channels=1,
                            blocksize=CHUNK_SIZE,
                            dtype='float32',
                            callback=callback):
            while self.running:
                sd.sleep(50)

    def _show_silence(self):
        self.note_label.config(text="--", fg=TEXT_DIM)
        self.freq_label.config(text="---.- Hz")
        self.status_label.config(text="No signal", fg=TEXT_DIM)
        self.status_icon.config(text="◌", fg=TEXT_DIM)
        self.cents_label.config(text="")

    def _update_ui(self, freq, note, octave, cents):
        # Ideal frequency for the detected note
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F',
                      'F#', 'G', 'G#', 'A', 'A#', 'B']
        note_idx   = note_names.index(note)
        midi_num   = (octave + 1) * 12 + note_idx
        ideal_freq = 440.0 * (2 ** ((midi_num - 69) / 12.0))

        self.note_label.config(text=f"{note}", fg=WHITE)
        self.octave_label.config(text=f"octave {octave}")
        self.freq_label.config(text=f"{freq:.1f} Hz")
        self.ideal_label.config(text=f"{ideal_freq:.1f} Hz")

        if abs(cents) < 5:
            self.status_icon.config(text="●", fg=GREEN_TUNE)
            self.status_label.config(text="IN TUNE", fg=GREEN_TUNE)
            self.cents_label.config(text=f"{cents:+.1f} cents", fg=GREEN_TUNE)
            self.note_label.config(fg=GREEN_TUNE)
        elif abs(cents) < 15:
            direction = "▲ SHARP" if cents > 0 else "▼ FLAT"
            self.status_icon.config(text="◕", fg=ORANGE_WARN)
            self.status_label.config(text=f"{direction}", fg=ORANGE_WARN)
            self.cents_label.config(text=f"{cents:+.1f} cents", fg=ORANGE_WARN)
            self.note_label.config(fg=ORANGE_WARN)
        else:
            direction = "▲▲ SHARP" if cents > 0 else "▼▼ FLAT"
            self.status_icon.config(text="◔", fg=ACCENT_WARM)
            self.status_label.config(text=f"{direction}", fg=ACCENT_WARM)
            self.cents_label.config(text=f"{cents:+.1f} cents", fg=ACCENT_WARM)
            self.note_label.config(fg=ACCENT_WARM)

if __name__ == "__main__":
    root = tk.Tk()
    app  = PitchTunerApp(root)
    root.mainloop()