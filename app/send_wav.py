"""
Test sender: streams WAV files to the bark counter as if they came from the mic.

  python send_wav.py test_audio          # every .wav in the folder
  python send_wav.py some_file.wav       # one file
  python send_wav.py test_audio --host <server-ip>

Accepts 16-bit PCM WAV at any sample rate, mono or stereo.
"""

import argparse
import os
import socket
import wave

import numpy as np

SR = 16000


def load(path):
    with wave.open(path) as w:
        if w.getsampwidth() != 2:
            raise SystemExit(f"{path}: needs 16-bit PCM WAV")
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        t_new = np.arange(0, len(x) / sr, 1 / SR)
        x = np.interp(t_new, np.arange(len(x)) / sr, x)
    return x


def quiet(seconds):
    # faint background hiss rather than digital silence, like a real room
    return np.random.default_rng(0).normal(0, 10, int(seconds * SR))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", help="a .wav file or a folder of them")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5055)
    a = p.parse_args()

    if os.path.isdir(a.path):
        files = sorted(os.path.join(a.path, f) for f in os.listdir(a.path)
                       if f.lower().endswith(".wav"))
    else:
        files = [a.path]

    with socket.create_connection((a.host, a.port)) as s:
        s.sendall(quiet(2).astype("<i2").tobytes())
        for f in files:
            print(f"sending {os.path.basename(f)}", flush=True)
            audio = np.concatenate([load(f), quiet(3)])
            s.sendall(np.clip(audio, -32768, 32767).astype("<i2").tobytes())
    print("done - check the server log", flush=True)


if __name__ == "__main__":
    main()
