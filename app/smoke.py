"""
Smoke and carbon monoxide alarm detector.

US alarms sound a steady tone near 3 kHz in a fixed rhythm:
  smoke            three half-second beeps with half-second gaps, then 1.5 s of quiet (repeats every 4 s)
  carbon monoxide  four very short beeps in under a second, then about 5 s of quiet

This looks for one steady pitch switching on and off in one of those rhythms. Two rounds in a
row make an alarm; a single clean round, or two rounds with a few mistakes, is saved as a
"possible alarm" to listen to. Every pitch is checked on its own, because wired-together alarms
sound at once but at slightly different pitches and not in step.

It gets the mic's audio before the bark counter's gain, settings and pause, so none of those
affect it. This is a log, not a safety device: it can only hear what the mic hears.

Files in /data:
  smoke_events.json   alarms and possible alarms
  smoke_clips/*.wav   a clip of each one (alarms are kept; possible ones follow the clip setting)
  ha_webhook.txt      optional: a Home Assistant webhook address, told when an alarm starts and stops
"""

import json
import os
import re
import time
import wave
from datetime import datetime

import numpy as np

SR = 16000
STEP = 160                    # look at the sound every 10 ms...
WINDOW = 512                  # ...through a 32 ms window
RATE = SR / STEP              # steps per second
TONE_HZ = (2600, 3950)        # where an alarm's tone can be
NOISE_HZ = (1800, 5200)       # the sound around it, for comparison
TONE_DB = 11.0                # a tone stands at least this far above the sound around it
DROP_DB = 9.0                 # it has stopped once it's this far below its usual loudness (echo)
KEEP_S = 16.0                 # seconds of measurements looked back over
EVERY_S = 0.5                 # how often the rhythm is checked
RING_S = 40                   # seconds of audio held for clips
CLIP_S = 25                   # longest clip
CLIP_AFTER_S = 8              # keep recording this long after an alarm is confirmed
HOLD_S = {"smoke": 10.0, "co": 75.0}  # no beeps for this long = stopped (CO slows to one a minute)
MERGE_S = 120.0               # starts again within this = the same event
POSSIBLE_WAIT_S = 12.0        # a single round gets this long to become an alarm
KEEP_POSSIBLE = 200
TAGS = ("cooking", "test", "real", "unknown")
CLIP_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9]+\.wav$")

_FREQS = np.fft.rfftfreq(WINDOW, 1 / SR)
_TONE = np.where((_FREQS >= TONE_HZ[0]) & (_FREQS <= TONE_HZ[1]))[0]
_NOISE = np.where((_FREQS >= NOISE_HZ[0]) & (_FREQS <= NOISE_HZ[1]))[0]
_HANN = np.hanning(WINDOW).astype(np.float32)
_SMOKE = np.array([1, 0, 1, 0, 1, 0, 0, 0], dtype=bool)   # one round, in half seconds
_PERIODS = np.arange(3.70, 4.31, 0.05)                    # length of a round, in seconds


class ToneMeter:
    """Measures the tone and finds the rhythms. Works in seconds of audio, knows nothing of clocks."""

    def __init__(self):
        self.reset()

    def reset(self):
        n = int(KEEP_S * RATE)
        self.power = np.full((n, len(_TONE)), -200.0, dtype=np.float32)
        self.noise = np.full(n, -200.0, dtype=np.float32)
        self.filled = 0
        self.tail = np.zeros(0, dtype=np.float32)
        self.since = 0
        self.ring = np.zeros(0, dtype=np.float32)

    def feed(self, samples):
        """Add audio (at most a few seconds at a time). Returns True when it's time to check."""
        self.ring = np.concatenate([self.ring, samples])[-RING_S * SR:]
        x = np.concatenate([self.tail, samples])
        n = (len(x) - WINDOW) // STEP + 1
        if n <= 0:
            self.tail = x
            return False
        frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::STEP][:n]
        spec = np.abs(np.fft.rfft(frames * _HANN, axis=1)) ** 2 / (_HANN.sum() ** 2 / 4) + 1e-14
        self.tail = x[n * STEP:]
        power = 10 * np.log10(spec[:, _TONE])
        # typical level of the surrounding sound; the median ignores a tone or two
        noise = 10 * np.log10(np.median(spec[:, _NOISE], axis=1) * 1.44)
        keep = len(self.noise)
        self.power = np.concatenate([self.power, power])[-keep:].astype(np.float32)
        self.noise = np.concatenate([self.noise, noise])[-keep:].astype(np.float32)
        self.filled = min(keep, self.filled + n)
        self.since += n
        if self.since < EVERY_S * RATE:
            return False
        self.since = 0
        return True

    def check(self):
        """What the last few seconds sound like: a list of matches, best first.
        Each is {kind, rounds, sure, start, end, hz, level, snr}; start and end are in
        seconds before now. sure = good enough to call it an alarm."""
        if self.filled < 0.8 * RATE:
            return []
        power, noise = self.power[-self.filled:], self.noise[-self.filled:]
        recent = slice(-min(self.filled, int(9 * RATE)), None)
        tone = power - noise[:, None] >= TONE_DB
        counts = tone[recent].sum(axis=0)
        found = []
        for b in np.argsort(-counts)[:16]:
            if counts[b] < 0.25 * RATE:
                break
            usual = np.percentile(power[recent][tone[recent][:, b], b], 80)
            on = tone[:, b] & (power[:, b] >= usual - DROP_DB)
            # too much other noise at this moment to hear the tone even if it's there
            hidden = noise > usual - TONE_DB
            base = {"hz": float(_FREQS[_TONE[b]]), "level": float(usual),
                    "snr": float(usual - np.median(noise[recent]))}
            for m in (self._smoke(on, hidden), self._co(on, hidden)):
                if m:
                    found.append({**base, **m})
        found.sort(key=lambda m: (m["sure"], m["rounds"], m["score"], m["snr"]), reverse=True)
        return found

    # -- smoke: compare with the ideal pattern at every nearby position and speed
    @staticmethod
    def _grade(on, hidden, starts, period, rounds):
        """How well `rounds` rounds starting at each of `starts` fit the smoke pattern."""
        half = period * RATE / 8
        k = np.arange(rounds * 8)
        want = np.tile(_SMOKE, rounds)
        # the middle of each half second; later in the quiet ones, so an echo can fade
        a = np.where(want, 0.15, 0.40)
        z = np.where(want, 0.80, 0.90)
        lo = (starts[:, None] + (k + a) * half).astype(int)
        hi = (starts[:, None] + (k + z) * half).astype(int)
        c_on = np.concatenate([[0], np.cumsum(on)])
        c_hid = np.concatenate([[0], np.cumsum(hidden & ~on)])
        size = hi - lo
        seen = size - (c_hid[hi] - c_hid[lo])
        frac = (c_on[hi] - c_on[lo]) / np.maximum(seen, 1)
        known = seen >= 0.4 * size
        right = known & np.where(want, frac >= 0.7, frac <= 0.3)
        wrong = known & ~right
        # the middle of the long quiet part is what tells it from an endless beep-beep-beep
        rest = np.arange(rounds) * 8 + 6
        return {"beeps": (right & want).sum(1), "gaps": (right & ~want).sum(1), "wrong": wrong.sum(1),
                "rest_ok": right[:, rest].sum(1), "rest_bad": wrong[:, rest].sum(1)}

    def _smoke(self, on, hidden):
        best = None
        n = len(on)
        for rounds in (2, 1):
            for p in _PERIODS:
                last = n - int(np.ceil(rounds * p * RATE)) - 1
                if last < 0:
                    continue
                starts = np.arange(max(0, last - int((EVERY_S + 0.1) * RATE)), last + 1)
                g = self._grade(on, hidden, starts, p, rounds)
                score = g["beeps"] + g["gaps"] - 2 * g["wrong"]
                if rounds == 2:
                    sure = (g["beeps"] >= 4) & (g["gaps"] >= 6) & (g["wrong"] <= 1) & \
                           (g["rest_ok"] >= 1) & (g["rest_bad"] == 0)
                    maybe = (g["beeps"] >= 4) & (g["gaps"] >= 6) & (g["wrong"] <= 3) & (g["rest_bad"] == 0)
                else:
                    sure = np.zeros(len(starts), dtype=bool)
                    maybe = (g["beeps"] == 3) & (g["gaps"] >= 4) & (g["wrong"] == 0) & (g["rest_ok"] == 1)
                    # a beep a second earlier means a longer row of beeps (a truck backing up)
                    beat = p * RATE / 4
                    a, z = np.maximum(0, starts - 0.9 * beat).astype(int), np.maximum(0, starts - 0.6 * beat).astype(int)
                    c = np.concatenate([[0], np.cumsum(on)])
                    maybe &= c[z] - c[a] <= 0.5 * (z - a)
                ok = sure if sure.any() else maybe
                if not ok.any():
                    continue
                i = int(np.argmax(np.where(ok, score, -99)))
                cand = (bool(sure[i]), rounds, int(score[i]))
                if best is None or cand > best[0]:
                    s = int(starts[i])
                    back = p * RATE
                    # earlier rounds that fit too: the alarm started before this window
                    while s - back >= 0:
                        e = self._grade(on, hidden, np.array([int(s - back)]), p, 1)
                        if e["wrong"][0] > 1 or e["beeps"][0] < 2 or e["rest_bad"][0]:
                            break
                        s = int(s - back)
                    best = (cand, {"kind": "smoke", "sure": cand[0], "rounds": rounds, "score": cand[2],
                                   "start": (n - s) / RATE,
                                   "end": (n - starts[i]) / RATE - (rounds - 1 + 5 / 8) * p})
            if best is not None and best[0][0]:
                break
        return None if best is None else best[1]

    # -- carbon monoxide: bursts of four quick beeps
    @staticmethod
    def _co(on, hidden):
        d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
        ups, downs = np.where(d == 1)[0], np.where(d == -1)[0]
        # ignore dropouts and blips of 20 ms or less
        runs = []
        for u, v in zip(ups, downs):
            if runs and u - runs[-1][1] <= 2:
                runs[-1][1] = v
            else:
                runs.append([u, v])
        runs = [r for r in runs if r[1] - r[0] > 2]
        if len(runs) < 4:
            return None
        groups = [[runs[0]]]
        for r in runs[1:]:
            if r[0] - groups[-1][-1][1] <= 0.6 * RATE:
                groups[-1].append(r)
            else:
                groups.append([r])
        bursts = []
        for g in groups:
            if len(g) != 4:
                continue
            gaps = np.diff([r[0] for r in g]) / RATE
            if gaps.min() < 0.14 or gaps.max() > 0.28 or max(r[1] - r[0] for r in g) > 0.22 * RATE:
                continue
            before = on[max(0, g[0][0] - int(1.5 * RATE)):g[0][0]]
            after = on[g[-1][1]:g[-1][1] + int(1.5 * RATE)]
            if before.sum() <= 3 and after.sum() <= 3 and len(after) >= 1.4 * RATE:
                bursts.append(g)
        if not bursts:
            return None
        n = len(on)
        first = last = bursts[-1]
        rounds = 1
        for g in reversed(bursts[:-1]):
            if 4.5 <= (first[0][0] - g[0][0]) / RATE <= 7.0:
                first, rounds = g, rounds + 1
        return {"kind": "co", "sure": rounds >= 2, "rounds": min(rounds, 2), "score": 4 * rounds,
                "start": (n - first[0][0]) / RATE, "end": (n - last[-1][1]) / RATE}


class SmokeLog:
    """Turns matches into events, and keeps them on disk."""

    def __init__(self, data_dir, tz, log=print, notify=None):
        self.path = os.path.join(data_dir, "smoke_events.json")
        self.clip_dir = os.path.join(data_dir, "smoke_clips")
        self.tz, self.log = tz, log
        self.notify = notify or (lambda payload: None)
        self.meter = ToneMeter()
        self.events = []         # oldest first
        self.active = None       # the alarm event that's open (sounding, or stopped under 2 min ago)
        self.sounding = False
        self.pending = None      # a possible alarm waiting to see if it becomes a real one
        self.clip_at = None      # when to save the open event's clip
        self.version = 0
        self.test = False
        self.test_seen = None
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    self.events = json.load(f)
            except (OSError, ValueError) as e:
                # never overwrite a log that can't be read
                aside = f"{self.path}.unreadable-{int(time.time())}"
                os.replace(self.path, aside)
                log(f"WARNING: smoke alarm log unreadable ({e}) - moved to {aside}, starting a new one")

    # ---- audio in
    def connected(self, test=False):
        """New mic connection: old measurements don't join up with new audio. An open alarm stays open."""
        self.meter.reset()
        self.test, self.test_seen = test, None

    def feed(self, samples, now, classifier=None):
        # small pieces keep the checks regular however much arrives at once
        for i in range(0, len(samples), SR // 4):
            part = samples[i:i + SR // 4]
            at = now - (len(samples) - i - len(part)) / SR
            if self.meter.feed(part):
                self._matches(self.meter.check(), at, classifier)
        self.tick(now)

    def _matches(self, found, now, classifier):
        if self.test:
            for m in found:
                if m["sure"] and self.test_seen != m["kind"]:
                    self.test_seen = m["kind"]
                    self.log(f"SMOKE TEST  heard a {m['kind']} alarm pattern at {m['hz']:.0f} Hz (nothing saved)")
            return
        if self.active is not None and classifier is not None and self.sounding:
            if classifier > (self.active["classifier"] or 0):
                self.active["classifier"] = round(classifier, 2)
        if not found:
            return
        m = found[0]
        start, end = now - m["start"], now - m["end"]
        if self.active is not None:
            same = [x for x in found if x["kind"] == self.active["kind"]]
            if same:
                # one round is enough to keep an alarm going, two to restart one that had stopped
                if self.sounding or any(x["sure"] for x in same):
                    self.active["last"] = max(self.active["last"], now - min(x["end"] for x in same))
                    if not self.sounding:
                        self._sounding(True)
                return
            if not m["sure"]:
                return
            self._close(now)        # a different kind of alarm
        if m["sure"]:
            self._open(m, start, end, now, classifier)
        elif self.pending is None:
            last = self.events[-1] if self.events else None
            if last is None or start - last["last"] > MERGE_S:
                self.pending = {"match": m, "start": start, "end": end, "until": now + POSSIBLE_WAIT_S,
                                "classifier": classifier}
            elif last["status"] == "possible":
                last["last"] = max(last["last"], end)

    # ---- events
    def _event(self, m, start, end, status, classifier):
        ident = int(start * 1000)
        ids = {e["id"] for e in self.events}
        while str(ident) in ids:
            ident += 1
        e = {"id": str(ident), "kind": m["kind"], "status": status, "start": round(start, 1),
             "last": round(end, 1), "hz": round(m["hz"]), "level": round(m["level"], 1),
             "snr": round(m["snr"], 1), "classifier": None if classifier is None else round(classifier, 2),
             "tag": None, "clip": None}
        self.events.append(e)
        return e

    def _open(self, m, start, end, now, classifier):
        self.pending = None
        prev = next((e for e in reversed(self.events)
                     if e["kind"] == m["kind"] and start - e["last"] <= MERGE_S), None)
        if prev is not None:       # e.g. the container restarted, or it was logged as possible at first
            prev["status"] = "alarm"
            prev["last"] = round(max(prev["last"], end), 1)
            self.active = prev
        else:
            self.active = self._event(m, start, end, "alarm", classifier)
        if self.active["clip"] is None:
            self.clip_at = now + CLIP_AFTER_S
        self.log(f"ALARM  {'carbon monoxide' if m['kind'] == 'co' else 'smoke'} alarm sounding  "
                 f"({m['hz']:.0f} Hz, {m['snr']:.0f} dB above the noise)")
        self._sounding(True)

    def _sounding(self, on):
        self.sounding = on
        self._save()
        self.notify(self.live())

    def _close(self, now):
        """The open event is over."""
        if self.active is None:
            return
        if self.clip_at is not None:
            self._save_clip(self.active, now)
        if self.sounding:
            self._sounding(False)
        self.active = None
        self._save()

    def tick(self, now):
        """Call often: notices when an alarm has stopped, even with no audio coming in."""
        if self.active is not None:
            if self.clip_at is not None and now >= self.clip_at:
                self._save_clip(self.active, now)
            quiet = now - self.active["last"]
            if self.sounding and quiet > HOLD_S[self.active["kind"]]:
                self.log(f"alarm stopped after {self.active['last'] - self.active['start']:.0f} s")
                self._sounding(False)
            if not self.sounding and quiet > MERGE_S:
                self._close(now)
        p = self.pending
        if p is not None and now >= p["until"]:
            self.pending = None
            e = self._event(p["match"], p["start"], p["end"], "possible", p["classifier"])
            self._save_clip(e, now)
            extra = [x for x in self.events if x["status"] == "possible"][:-KEEP_POSSIBLE]
            for x in extra:
                self._drop_clip(x)
                self.events.remove(x)
            self.log(f"possible alarm logged ({e['kind']}, {e['hz']} Hz)")
            self._save()

    # ---- clips
    def _save_clip(self, e, now):
        self.clip_at = None
        audio = self.meter.ring
        want = min(int((now - e["start"] + 1.0) * SR), RING_S * SR)
        clip = audio[-want:][:CLIP_S * SR] if want > 0 else audio[:0]
        if len(clip) < SR:
            return               # the mic reconnected in the meantime
        name = datetime.fromtimestamp(e["start"], self.tz).strftime("%Y%m%d-%H%M%S") + f"-{e['id']}.wav"
        try:
            os.makedirs(self.clip_dir, exist_ok=True)
            with wave.open(os.path.join(self.clip_dir, name), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes((np.clip(clip, -1, 1) * 32767).astype("<i2").tobytes())
            e["clip"] = name
            self._save()
        except OSError as err:
            self.log(f"could not save the alarm clip: {err}")

    def _drop_clip(self, e):
        if e["clip"]:
            try:
                os.remove(os.path.join(self.clip_dir, e["clip"]))
            except OSError:
                pass
            e["clip"] = None

    def cleanup(self, days):
        """Old clips of possible alarms go; clips of alarms are kept."""
        cutoff = time.time() - days * 86400
        old = [e for e in self.events if e["status"] == "possible" and e["clip"] and e["start"] < cutoff]
        for e in old:
            self._drop_clip(e)
        if old:
            self._save()

    def _save(self):
        self.version += 1
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(self.events, f, indent=1)
            os.replace(tmp, self.path)
        except OSError as e:
            self.log(f"could not save the smoke alarm log: {e}")

    # ---- changes from the web page
    def update(self, ident, tag=None, status=None, set_tag=False):
        e = next((x for x in self.events if x["id"] == str(ident)), None)
        if e is None:
            raise KeyError(ident)
        if set_tag:
            if tag is not None and tag not in TAGS:
                raise ValueError("tag must be one of: " + ", ".join(TAGS))
            e["tag"] = tag
        if status is not None:
            if status not in ("alarm", "possible"):
                raise ValueError("status must be alarm or possible")
            if e is self.active and status == "possible":
                raise ValueError("this alarm is still open - try again two minutes after it stops")
            e["status"] = status
        self._save()
        return self._json(e)

    # ---- for the web page and Home Assistant
    def _iso(self, t):
        return datetime.fromtimestamp(t, self.tz).isoformat(timespec="seconds")

    def _json(self, e):
        return {**{k: e[k] for k in ("id", "kind", "status", "hz", "level", "snr", "classifier", "tag")},
                "start": self._iso(e["start"]), "end": self._iso(e["last"]),
                "seconds": max(1, round(e["last"] - e["start"])),
                "sounding": e is self.active and self.sounding,
                "clip": f"smoke_clips/{e['clip']}" if e["clip"] else None}

    def live(self):
        """Small summary. Tests you've tagged as "test" are left out of the counts."""
        alarms = [e for e in self.events if e["status"] == "alarm"]
        counted = [e for e in alarms if e["tag"] != "test"]
        now = datetime.now(self.tz)
        month = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
        last = max(alarms, key=lambda e: e["start"], default=None)
        return {"sounding": self.sounding,
                "kind": self.active["kind"] if self.sounding else None,
                "last_alarm": None if last is None else self._iso(last["start"]),
                "last_kind": None if last is None else last["kind"],
                "last_cause": None if last is None else last["tag"] or "untagged",
                "last_seconds": None if last is None else max(1, round(last["last"] - last["start"])),
                "this_month": sum(e["start"] >= month for e in counted),
                "total": len(counted)}

    def full(self):
        items = sorted(self.events, key=lambda e: e["start"], reverse=True)
        return {**self.live(),
                "events": [self._json(e) for e in items if e["status"] == "alarm"],
                "possible": [self._json(e) for e in items if e["status"] == "possible"]}
