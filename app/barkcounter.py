"""
Bark counter server.

Listens on a TCP port for a raw audio stream (16 kHz, 16-bit signed little-endian,
mono) - from the ESP32-S3, or from send_wav.py for testing.

Detection:
  1. YAMNet (pretrained sound classifier) scores every ~0.5 s of audio for
     barking (Bark / Yip / Bow-wow, optionally the generic Dog class) and howling.
     It also gives a 1024-number "fingerprint" (embedding) of the sound.
  2. Anything that scores at least the near-miss floor becomes a candidate.
     - Normal mode: a candidate that reaches the bark threshold is a bark event,
       otherwise it is logged as a near miss.
     - Personal-model mode: a model trained on YOUR labels looks at the
       candidate's fingerprint and decides bark or not.
  3. A loudness-onset detector counts the individual barks inside a bark event.
     It only measures loudness in the bark range (400-3000 Hz), so the laundry
     room's constant very low rumble can't hide the barks.
  Howls are counted one per howl.

Every event and near miss can be labelled Bark / Not a bark on the web page.
Labels correct the counts and are the training data for the personal model.

Smoke and carbon monoxide alarms are detected separately (smoke.py), from the same audio but
before the mic gain and the pause, so pausing the bark counter doesn't stop it. They show on
the internal page only.

Public page (optional): when the R2 settings are in r2.secret, a read-only copy
of the page (web/public.html) and a small data file are uploaded to a Cloudflare R2
bucket, which serves them to the internet. Nothing at home is reachable from outside.

Files in /data:
  counts.json          daily bark totals (after label corrections)
  events.csv           bark and howl events
  near_misses.csv      candidates that were not counted
  labels.json          your Bark / Not a bark labels
  settings.json        settings changed on the web page
  pauses.json          when recording was paused from the web page
  personal_model.npz   your trained model (+ personal_model.json: its stats)
  clips/<day>/*.wav    short audio clips of events and near misses (auto-deleted)
  embeddings/<day>/*.npy  sound fingerprints (kept while labelled)
  smoke_events.json, smoke_clips/, ha_webhook.txt: see smoke.py
"""

import asyncio
import csv
import hashlib
import hmac
import io
import json
import math
import os
import re
import shutil
import time
import traceback
from bisect import bisect_left, bisect_right
import wave
import warnings
import zipfile
from collections import deque
from datetime import date, datetime, timedelta, timezone
from urllib.parse import quote, urlsplit
from zoneinfo import ZoneInfo

import aiohttp
import numpy as np
from aiohttp import web
from ai_edge_litert.interpreter import Interpreter

import smoke

# ---------------------------------------------------------------- fixed config
PORT = int(os.getenv("PORT", "5055"))
WEB_PORT = int(os.getenv("WEB_PORT", "8080"))
DATA_DIR = os.getenv("DATA_DIR", "/data")
TZ = ZoneInfo(os.getenv("TZ", "America/New_York"))
STATUS_EVERY = float(os.getenv("STATUS_EVERY", "60"))

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "yamnet.tflite")
WEB_DIR = os.path.join(APP_DIR, "web")
SR = 16000
WIN = 15600            # YAMNet input: 0.975 s
HOP = 7680             # run YAMNet every 0.48 s
FRAME = 320            # onset detector frame: 20 ms
BAND_HZ = (400, 3000)  # the onset detector only measures loudness between these pitches
BARK_CLASSES = [70, 71, 73]   # Bark, Yip, Bow-wow
DOG_CLASS = 69                # generic "Dog" (optional - also fires on door creaks, crying)
HOWL_CLASS = 72
SMOKE_CLASS = 393             # "Smoke detector, smoke alarm": noted with each alarm, decides nothing
END_AFTER_NEG = 3      # a candidate ends after this many quiet windows in a row (~1.5 s)
# Counting the barks of a sound YAMNet flagged (tuned on 13 clips counted by ear, 2026-11-08).
# A series is the barks inside the flagged part plus those leading into it and carrying on after
# it (through-wall barks often score too low for YAMNet at either end), each at most CARRY_GAP
# from the next. "Loudest" is the loudest bark of that whole series.
EARLY_BARK = int(0.04 * SR)   # a bark starting up to 40 ms before the flagged part is inside it
INSIDE_DB = 10.0              # inside: count barks within 10 dB of the loudest
CARRY_DB = 6.0                # before or after: count barks within 6 dB of the loudest
CARRY_GAP = int(1.0 * SR)     # barks more than 1 s apart aren't the same series
CARRY_SETTLE = int(0.3 * SR)  # time for a new bark to reach full loudness before it's judged
CARRY_MAX = int(20 * SR)      # never carry on for more than 20 s past the flagged part
LEAD_KEEP = int(10 * SR)      # how far back to look for barks leading into a flagged part
AUDIO_RING = 30 * SR   # seconds of audio kept in memory for clips (multiple of FRAME)
CLIP_PAD = int(0.5 * SR)
MIN_PER_CLASS = 8      # labels of each kind needed before the personal model can train
AUDIO_TIMEOUT = 5.0    # the mic streams nonstop; this long with no audio = mic offline
MERGE_GAP = 60.0       # mic gaps shorter than this (Wi-Fi blips, restarts) don't end a quiet stretch
SILENT_DB = -100.0     # a working mic always hears something; at or below this a wire is off
PUBLIC_HTML = os.path.join(WEB_DIR, "public.html")
PUBLIC_HOW_HTML = os.path.join(WEB_DIR, "how.html")   # "How it works", served at /how-it-works
PUBLIC_MIN_GAP = 15.0     # public data file: upload at most this often when something changes...
PUBLIC_HEARTBEAT = 60.0   # ...and at least this often, so the page can tell the counter is up
PUBLIC_DATA_CACHE = "public, max-age=30"   # how long Cloudflare (and browsers) keep each copy
PUBLIC_PAGE_CACHE = "public, max-age=60"
# R2 credentials come from this mounted file (KEY=VALUE lines), not the environment,
# so they don't show up in `docker inspect` or to anything allowed to read container details
PUBLIC_SECRET_FILE = os.getenv("PUBLIC_SECRET_FILE", "/run/secrets/r2")


# ---------------------------------------------------------------- tunable settings
# Defaults come from compose.yaml (environment). Anything changed on the web page
# is saved to settings.json and takes priority until reset.
SETTING_SPECS = {
    # key: (env var, type, default, min, max)
    "mic_gain_db":        ("MIC_GAIN_DB", float, 0.0, -20.0, 40.0),
    "bark_threshold":     ("BARK_THRESHOLD", float, 0.25, 0.05, 0.95),
    "near_miss_min":      ("NEAR_MISS_MIN", float, 0.08, 0.01, 0.95),
    "include_dog_class":  ("INCLUDE_DOG_CLASS", bool, False, None, None),
    "howl_threshold":     ("HOWL_THRESHOLD", float, 0.35, 0.05, 0.95),
    "onset_db":           ("ONSET_DB", float, 10.0, 0.0, 40.0),
    "rise_db":            ("RISE_DB", float, 12.0, 3.0, 40.0),
    "min_dbfs":           ("MIN_DBFS", float, -55.0, -100.0, 0.0),
    "min_gap_ms":         ("MIN_GAP_MS", float, 150.0, 50.0, 1000.0),
    "save_clips":         ("SAVE_CLIPS", bool, True, None, None),
    "clip_days":          ("CLIP_DAYS", float, 14.0, 1.0, 365.0),
    "use_personal_model": ("USE_PERSONAL_MODEL", bool, False, None, None),
    "personal_threshold": ("PERSONAL_THRESHOLD", float, 0.5, 0.05, 0.95),
}


def parse_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def now_local():
    return datetime.now(TZ)


def today_str():
    return now_local().strftime("%Y-%m-%d")


def log(msg):
    print(f"{now_local():%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def db(power):
    return 10 * math.log10(power + 1e-12)


def _band_filter(taps=161):
    """Band-pass filter for BAND_HZ (windowed sinc, 10 ms long). Sound below 100 Hz,
    where the laundry room's rumble is, comes out more than 50 dB quieter."""
    n = np.arange(taps) - (taps - 1) / 2
    lo, hi = BAND_HZ[0] / SR, BAND_HZ[1] / SR
    h = 2 * hi * np.sinc(2 * hi * n) - 2 * lo * np.sinc(2 * lo * n)
    return (h * np.hamming(taps)).astype(np.float32)


BAND_FILTER = _band_filter()


def track_floor(floor, level):
    """Background level: drops fast, rises slowly (~10 s)."""
    if floor is None:
        return level
    a = 0.1 if level < floor else 0.002
    return max(-90.0, floor + a * (level - floor))


def safe_name(item_id):
    """Event id (an ISO timestamp) -> a filename-safe stem."""
    return item_id.replace(":", "-").replace("+", "p")


class Settings:
    def __init__(self, path):
        self.path = path
        self.defaults = {}
        for key, (env, typ, default, _, _) in SETTING_SPECS.items():
            raw = os.getenv(env)
            if raw is None:
                self.defaults[key] = default
            else:
                self.defaults[key] = parse_bool(raw) if typ is bool else typ(raw)
        self.overrides = {}
        if os.path.exists(path):
            try:
                with open(path) as f:
                    saved = json.load(f)
                self.overrides = {k: v for k, v in saved.items() if k in SETTING_SPECS}
            except (ValueError, OSError):
                self.overrides = {}

    def get(self, key):
        return self.overrides.get(key, self.defaults[key])

    def effective(self):
        return {k: self.get(k) for k in SETTING_SPECS}

    def validate(self, changes):
        clean = {}
        for key, value in changes.items():
            if key not in SETTING_SPECS:
                raise ValueError(f"unknown setting: {key}")
            _, typ, _, lo, hi = SETTING_SPECS[key]
            if typ is bool:
                clean[key] = parse_bool(value)
                continue
            try:
                v = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a number")
            if not math.isfinite(v) or v < lo or v > hi:
                raise ValueError(f"{key} must be between {lo:g} and {hi:g}")
            clean[key] = v
        merged = {**self.effective(), **clean}
        if merged["near_miss_min"] >= merged["bark_threshold"]:
            raise ValueError("near_miss_min must be lower than bark_threshold")
        return clean

    def update(self, changes):
        clean = self.validate(changes)
        for k, v in clean.items():
            if v == self.defaults[k]:
                self.overrides.pop(k, None)
            else:
                self.overrides[k] = v
        self._save()

    def reset(self):
        self.overrides = {}
        self._save()

    def _save(self):
        if self.overrides:
            write_json_atomic(self.path, self.overrides)
        elif os.path.exists(self.path):
            os.remove(self.path)


# ---------------------------------------------------------------- personal model
def _fit_logreg(X, y, l2=1.0, iters=600, lr=0.1):
    """Class-balanced, L2-regularised logistic regression on standardised features."""
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-3] = 1.0      # fingerprint parts that never change carry no information
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    pos = y.mean()
    cw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))
    n = len(y)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w + b, -30, 30)))
        g = (p - y) * cw
        w -= lr * (Z.T @ g / n + l2 * w / n)
        b -= lr * g.mean()
    return mu, sd, w, b


def _predict(params, X):
    mu, sd, w, b = params
    return 1 / (1 + np.exp(-np.clip(((X - mu) / sd) @ w + b, -30, 30)))


class PersonalModel:
    def __init__(self, data_dir):
        self.npz = os.path.join(data_dir, "personal_model.npz")
        self.meta_path = os.path.join(data_dir, "personal_model.json")
        self.params = None
        self.meta = None
        if os.path.exists(self.npz) and os.path.exists(self.meta_path):
            try:
                d = np.load(self.npz)
                self.params = (d["mu"], d["sd"], d["w"], float(d["b"]))
                with open(self.meta_path) as f:
                    self.meta = json.load(f)
            except (OSError, ValueError, KeyError):
                self.params, self.meta = None, None

    @property
    def trained(self):
        return self.params is not None

    def predict(self, emb):
        return float(_predict(self.params, emb[None, :])[0])

    @staticmethod
    def train(X, y):
        """Fit on all labels, and estimate accuracy by holding examples out."""
        n = len(y)
        folds = min(n, 10)
        order = np.random.default_rng(0).permutation(n)
        pred = np.zeros(n)
        for k in range(folds):
            te = order[k::folds]
            tr = np.setdiff1d(order, te)
            pred[te] = _predict(_fit_logreg(X[tr], y[tr]), X[te])
        hit = pred >= 0.5
        metrics = {
            "accuracy": float(np.mean(hit == (y == 1))),
            "barks_caught": float(np.mean(hit[y == 1])),
            "false_alarms": float(np.mean(hit[y == 0])),
        }
        return _fit_logreg(X, y), metrics

    def save(self, params, meta):
        mu, sd, w, b = params
        tmp = self.npz + ".tmp.npz"
        np.savez(tmp, mu=mu, sd=sd, w=w, b=b)
        os.replace(tmp, self.npz)
        write_json_atomic(self.meta_path, meta)
        self.params, self.meta = params, meta


# ---------------------------------------------------------------- storage
EVENT_FIELDS = ["timestamp", "type", "count", "onsets", "max_score", "level_db", "duration_s", "model_p",
                "bark_times"]
NEAR_FIELDS = ["timestamp", "max_score", "level_db", "duration_s", "onsets", "model_p", "bark_times"]
# bark_times: when each bark started, in seconds relative to the timestamp (negative = before).
# Rows from before this column existed have it empty; their bark times are estimated.


class Store:
    def __init__(self, data_dir):
        self.dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.counts_path = os.path.join(data_dir, "counts.json")
        self.events_path = os.path.join(data_dir, "events.csv")
        self.near_path = os.path.join(data_dir, "near_misses.csv")
        self.labels_path = os.path.join(data_dir, "labels.json")
        self.clip_dir = os.path.join(data_dir, "clips")
        self.emb_dir = os.path.join(data_dir, "embeddings")
        self.version = 0     # bumped on every change, so the page knows to refresh
        self.pauses = PauseLog(data_dir)

        self.counts = {}
        if os.path.exists(self.counts_path):
            with open(self.counts_path) as f:
                self.counts = json.load(f)

        self.labels = {}
        if os.path.exists(self.labels_path):
            with open(self.labels_path) as f:
                self.labels = json.load(f)
        flags_path = os.path.join(data_dir, "flags.json")
        if os.path.exists(flags_path):
            # older "Not a bark" flags become labels
            with open(flags_path) as f:
                for i in json.load(f):
                    self.labels.setdefault(i, "no")
            write_json_atomic(self.labels_path, self.labels)
            os.replace(flags_path, flags_path + ".migrated")
            log("flags.json converted to labels.json")

        self.events = self._load(self.events_path, EVENT_FIELDS, self._event_from_row, "events")
        self.near = self._load(self.near_path, NEAR_FIELDS, self._near_from_row, "near_misses")
        self._reindex()
        # bring daily totals in line with the labels (older versions ignored "Not a bark")
        for day in set(self.ev_day) | set(self.nm_day):
            self._recount(day, save=False)
        write_json_atomic(self.counts_path, self.counts)

    def _reindex(self):
        self.by_id = {}
        self.ev_day, self.nm_day = {}, {}
        for e in self.events:
            self._index(e)
        for n in self.near:
            self._index(n)

    def _index(self, item):
        self.by_id[item["id"]] = item
        bucket = self.nm_day if item["type"] == "near" else self.ev_day
        bucket.setdefault(self.day_of(item), []).append(item)

    # ---- loading (older file formats are converted in place)
    def _load(self, path, fields, parse, name):
        if not os.path.exists(path):
            self._rewrite(path, fields, [])
            return []
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames or []
            rows = list(reader)
        items = []
        for row in rows:
            try:
                items.append(parse(row))
            except (KeyError, ValueError):
                pass
        if header != fields:
            self._save_items(path, fields, items)
            log(f"{name} file converted to the new format ({len(items)} kept)")
        return items

    @staticmethod
    def _opt_float(v):
        return None if v in (None, "") else float(v)

    def _event_from_row(self, row):
        if "type" not in row:            # very first format
            row = {"timestamp": row["timestamp"], "type": "bark", "count": row["barks"],
                   "onsets": row["onsets"], "max_score": row["max_score"],
                   "duration_s": row["duration_s"]}
        return {
            "id": row["timestamp"],
            "ts": datetime.fromisoformat(row["timestamp"]).astimezone(TZ),
            "type": row["type"],
            "count": int(row["count"]),
            "onsets": int(row["onsets"]),
            "score": float(row["max_score"]),
            "level": self._opt_float(row.get("level_db")),
            "duration": float(row["duration_s"]),
            "model_p": self._opt_float(row.get("model_p")),
            "bark_times": self._times(row.get("bark_times")),
        }

    @staticmethod
    def _times(v):
        return [float(x) for x in v.split()] if v else None

    def _near_from_row(self, row):
        return {
            "id": row["timestamp"],
            "ts": datetime.fromisoformat(row["timestamp"]).astimezone(TZ),
            "type": "near",
            "score": float(row["max_score"]),
            "level": self._opt_float(row.get("level_db")),
            "duration": float(row["duration_s"]),
            "onsets": int(row.get("onsets") or 0),
            "model_p": self._opt_float(row.get("model_p")),
            "bark_times": self._times(row.get("bark_times")),
        }

    @staticmethod
    def _fmt(v, spec):
        return "" if v is None else format(v, spec)

    def _row(self, item):
        times = "" if item.get("bark_times") is None else " ".join(f"{t:.2f}" for t in item["bark_times"])
        if item["type"] == "near":
            return [item["id"], f"{item['score']:.2f}", self._fmt(item["level"], ".1f"),
                    f"{item['duration']:.1f}", item["onsets"], self._fmt(item["model_p"], ".3f"), times]
        return [item["id"], item["type"], item["count"], item["onsets"], f"{item['score']:.2f}",
                self._fmt(item["level"], ".1f"), f"{item['duration']:.1f}",
                self._fmt(item["model_p"], ".3f"), times]

    def _save_items(self, path, fields, items):
        self._rewrite(path, fields, [self._row(i) for i in items])

    @staticmethod
    def _rewrite(path, fields, rows):
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            w.writerows(rows)
        os.replace(tmp, path)

    # ---- clips and fingerprints
    def _path(self, root, item, ext):
        return os.path.join(root, item["ts"].strftime("%Y-%m-%d"), safe_name(item["id"]) + ext)

    def clip_path(self, item):
        return self._path(self.clip_dir, item, ".wav")

    def emb_path(self, item):
        return self._path(self.emb_dir, item, ".npy")

    def _save_extras(self, item, emb, clip):
        try:
            self._write_extras(item, emb, clip)
        except OSError as e:
            log(f"could not save the clip/fingerprint for {item['id']}: {e}")

    def _write_extras(self, item, emb, clip):
        if emb is not None:
            p = self.emb_path(item)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.save(p, emb.astype(np.float32))
        if clip is not None and len(clip):
            p = self.clip_path(item)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            pcm = (np.clip(clip, -1, 1) * 32767).astype("<i2")
            with wave.open(p, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes(pcm.tobytes())

    def has_clip(self, item):
        return os.path.exists(self.clip_path(item))

    # ---- adding
    def _new_ts(self):
        """Current time, nudged forward if needed so every event id is unique
        (a bark and a howl can finish in the same millisecond)."""
        ts = now_local()
        while ts.isoformat(timespec="milliseconds") in self.by_id:
            ts += timedelta(milliseconds=1)
        return ts

    def add_event(self, kind, count, onsets, max_score, level, dur, model_p, emb, clip, times=None):
        ts = self._new_ts()
        e = {"id": ts.isoformat(timespec="milliseconds"), "ts": ts, "type": kind,
             "count": count, "onsets": onsets, "score": round(max_score, 2),
             "level": round(level, 1), "duration": round(dur, 1),
             "model_p": None if model_p is None else round(model_p, 3),
             "bark_times": None if times is None else [round(t, 2) for t in times]}
        with open(self.events_path, "a", newline="") as f:
            csv.writer(f).writerow(self._row(e))
        self.events.append(e)
        self._index(e)
        self._save_extras(e, emb, clip)
        self._recount(e["ts"].strftime("%Y-%m-%d"))
        return e

    def add_near_miss(self, max_score, level, dur, onsets, model_p, emb, clip, times=None):
        ts = self._new_ts()
        n = {"id": ts.isoformat(timespec="milliseconds"), "ts": ts, "type": "near",
             "score": round(max_score, 2), "level": round(level, 1), "duration": round(dur, 1),
             "onsets": onsets, "model_p": None if model_p is None else round(model_p, 3),
             "bark_times": None if times is None else [round(t, 2) for t in times]}
        with open(self.near_path, "a", newline="") as f:
            csv.writer(f).writerow(self._row(n))
        self.near.append(n)
        self._index(n)
        self._save_extras(n, emb, clip)
        self.version += 1
        return n

    # ---- labels and totals
    def find(self, item_id):
        return self.by_id.get(item_id)

    @staticmethod
    def day_of(item):
        return item["ts"].strftime("%Y-%m-%d")

    def set_label(self, item_id, label):
        item = self.find(item_id)
        if item is None:
            raise KeyError(item_id)
        if label in ("yes", "no"):
            self.labels[item_id] = label
        else:
            self.labels.pop(item_id, None)
        write_json_atomic(self.labels_path, self.labels)
        self._recount(self.day_of(item))
        return item

    def confirm_day(self, day):
        n = 0
        for e in self.events_on(day, "bark"):
            if e["id"] not in self.labels:
                self.labels[e["id"]] = "yes"
                n += 1
        if n:
            write_json_atomic(self.labels_path, self.labels)
            self._recount(day)
        return n

    def counted(self, item):
        """How many barks this item adds to the day's total, after labels."""
        lab = self.labels.get(item["id"])
        if item["type"] == "bark":
            return 0 if lab == "no" else item["count"]
        if item["type"] == "near":
            return max(1, item["onsets"]) if lab == "yes" else 0
        return 0

    def totals(self, day):
        barks = sum(self.counted(i) for i in self.events_on(day) + self.near_on(day))
        howls = sum(e["count"] for e in self.events_on(day, "howl")
                    if self.labels.get(e["id"]) != "no")
        return barks, howls

    def _recount(self, day, save=True):
        barks, _ = self.totals(day)
        if barks or self.events_on(day) or self.near_on(day):
            self.counts[day] = barks
        else:
            self.counts.pop(day, None)
        if save:
            write_json_atomic(self.counts_path, self.counts)
        self.version += 1

    def clear_day(self, day):
        removed_e = self.events_on(day)
        removed_n = self.near_on(day)
        ids = {i["id"] for i in removed_e + removed_n}
        self.events = [e for e in self.events if e["id"] not in ids]
        self.near = [n for n in self.near if n["id"] not in ids]
        if any(i in self.labels for i in ids):
            self.labels = {k: v for k, v in self.labels.items() if k not in ids}
            write_json_atomic(self.labels_path, self.labels)
        self._save_items(self.events_path, EVENT_FIELDS, self.events)
        self._save_items(self.near_path, NEAR_FIELDS, self.near)
        self._reindex()
        for root in (self.clip_dir, self.emb_dir):
            shutil.rmtree(os.path.join(root, day), ignore_errors=True)
        self.counts.pop(day, None)
        write_json_atomic(self.counts_path, self.counts)
        self.version += 1
        return len(removed_e), len(removed_n)

    def cleanup(self, clip_days):
        """Delete clips older than clip_days, and fingerprints of unlabelled items that old."""
        cutoff = (now_local().date() - timedelta(days=int(clip_days))).isoformat()
        removed = 0
        if os.path.isdir(self.clip_dir):
            for d in os.listdir(self.clip_dir):
                if d < cutoff:
                    shutil.rmtree(os.path.join(self.clip_dir, d), ignore_errors=True)
                    removed += 1
        # fingerprints: keep the labelled ones (the personal model trains on them)
        keep = {safe_name(i) + ".npy" for i, lab in self.labels.items() if lab in ("yes", "no")}
        if os.path.isdir(self.emb_dir):
            for d in os.listdir(self.emb_dir):
                if d >= cutoff:
                    continue
                folder = os.path.join(self.emb_dir, d)
                for f in os.listdir(folder):
                    if f not in keep:
                        os.remove(os.path.join(folder, f))
                if not os.listdir(folder):
                    os.rmdir(folder)
        return removed

    def training_set(self):
        X, y = [], []
        for item in self.events + self.near:
            if item["type"] == "howl":
                continue
            lab = self.labels.get(item["id"])
            if lab not in ("yes", "no"):
                continue
            p = self.emb_path(item)
            if os.path.exists(p):
                X.append(np.load(p))
                y.append(1 if lab == "yes" else 0)
        return (np.array(X), np.array(y, dtype=float)) if X else (None, None)

    def label_counts(self):
        yes = no = 0
        for item in self.events + self.near:
            if item["type"] == "howl":
                continue
            lab = self.labels.get(item["id"])
            if lab in ("yes", "no") and os.path.exists(self.emb_path(item)):
                if lab == "yes":
                    yes += 1
                else:
                    no += 1
        return yes, no

    # ---- individual bark times (for the high scores)
    def bark_times_of(self, item):
        """Epoch seconds of each counted bark in this item, after labels."""
        n = self.counted(item)
        if n == 0:
            return []
        end = item["ts"].timestamp()
        times = item.get("bark_times")
        if times and len(times) == n:
            return [end + t for t in times]
        # no stored times (older data, or no clean onset): spread the barks evenly over the
        # sound, which ended about 1.4 s (three quiet YAMNet windows) before it was logged
        stop = end - END_AFTER_NEG * HOP / SR
        start = stop - item["duration"]
        return [start + (i + 0.5) * item["duration"] / n for i in range(n)]

    def all_bark_times(self):
        """Every counted bark, sorted. Cached until something changes."""
        if getattr(self, "_times_cache", (None,))[0] != self.version:
            times = []
            for item in self.events + self.near:
                times.extend(self.bark_times_of(item))
            times.sort()
            self._times_cache = (self.version, times)
        return self._times_cache[1]

    # ---- queries for the web page
    def last_bark(self):
        e = next((e for e in reversed(self.events) if e["type"] == "bark" and self.counted(e)), None)
        yes = [self.by_id[i] for i, lab in self.labels.items()
               if lab == "yes" and i in self.by_id and self.by_id[i]["type"] == "near"]
        n = max(yes, key=lambda i: i["ts"], default=None)
        if e is None or (n is not None and n["ts"] > e["ts"]):
            return n
        return e

    def today(self):
        return self.counts.get(today_str(), 0)

    def first_day(self):
        days = list(self.counts.keys())
        if self.events:
            days.append(self.day_of(self.events[0]))
        return min(days) if days else None

    def events_on(self, day, kind=None):
        return [e for e in self.ev_day.get(day, []) if kind is None or e["type"] == kind]

    def near_on(self, day):
        return list(self.nm_day.get(day, []))

    def days(self, n):
        end = now_local().date()
        out = []
        for i in range(n - 1, -1, -1):
            d = (end - timedelta(days=i)).isoformat()
            out.append({"date": d, "barks": self.counts.get(d, 0), "howls": self.totals(d)[1]})
        return out

    def left_out(self, day):
        """True when recording was paused for more than an hour of this day. Its count is too low
        to compare with other days, so it stays out of the averages."""
        return self.pauses.seconds(_midnight(day), _midnight(_next_day(day))) > PAUSE_SKIP

    def avg7(self):
        """Average barks over the (up to) 7 days before today, only days since tracking began.
        Days that were paused for more than an hour are left out."""
        first = self.first_day()
        if not first:
            return None, 0
        today = now_local().date()
        vals = []
        for i in range(1, 8):
            d = today - timedelta(days=i)
            if d.isoformat() < first:
                break
            if self.left_out(d.isoformat()):
                continue
            vals.append(self.counts.get(d.isoformat(), 0))
        if not vals:
            return None, 0
        return sum(vals) / len(vals), len(vals)

    def avg_all(self):
        """Average barks per day over every finished day since tracking began (same day rules as avg7)."""
        first = self.first_day()
        if not first:
            return None, 0
        today = now_local().date()
        d, n, total = datetime.fromisoformat(first).date(), 0, 0
        while d < today:
            if not self.left_out(d.isoformat()):
                total += self.counts.get(d.isoformat(), 0)
                n += 1
            d += timedelta(days=1)
        if not n:
            return None, 0
        return total / n, n

    def hourly(self, day):
        hours = [0] * 24
        for i in self.events_on(day) + self.near_on(day):
            hours[i["ts"].hour] += self.counted(i)
        return hours

    def heatmap(self, n_days):
        end = now_local().date()
        start = end - timedelta(days=n_days - 1)
        days = [(start + timedelta(days=i)).isoformat() for i in range(n_days)]
        return [{"date": d, "hours": self.hourly(d)} for d in days]

    def item_json(self, i):
        out = {"id": i["id"], "time": i["ts"].isoformat(timespec="seconds"), "type": i["type"],
               "score": i["score"], "level": i["level"], "duration": i["duration"],
               "onsets": i["onsets"], "model_p": i["model_p"],
               "label": self.labels.get(i["id"]), "counted": self.counted(i),
               "clip": None}
        if i["type"] != "near":
            out["count"] = i["count"]
        if self.has_clip(i):
            out["clip"] = f"clips/{self.day_of(i)}/{safe_name(i['id'])}.wav"
        return out


# ---------------------------------------------------------------- pauses
PAUSE_SKIP = 3600      # a day paused for longer than this is left out of the averages


class PauseLog:
    """When recording was paused from the web page. While paused, the bark counter throws the audio away
    as it arrives: nothing is detected, counted or saved. To the statistics it's the same as the
    mic being off. The last span has no end while a pause is running, and that's kept on disk,
    so a restart doesn't quietly start recording again."""

    def __init__(self, data_dir):
        self.path = os.path.join(data_dir, "pauses.json")
        self.spans = []          # [start, end] in epoch seconds; end is None while paused
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    self.spans = [[float(a), None if b is None else float(b)] for a, b in json.load(f)]
            except (OSError, ValueError, TypeError) as e:
                log(f"WARNING: can't read {self.path} ({e}) - starting unpaused")
                self.spans = []

    @property
    def since(self):
        """Start of the pause that's running now, or None."""
        return self.spans[-1][0] if self.spans and self.spans[-1][1] is None else None

    def start(self, now):
        if self.since is None:
            self._save(self.spans + [[now, None]])

    def stop(self, now):
        if self.since is not None:
            self._save(self.spans[:-1] + [[self.spans[-1][0], max(self.spans[-1][0], now)]])

    def _save(self, spans):
        # written first: if the disk write fails, the pause state doesn't change
        write_json_atomic(self.path, [[round(a, 1), None if b is None else round(b, 1)] for a, b in spans])
        self.spans = spans

    def seconds(self, a, b):
        """Seconds paused between a and b."""
        now = time.time()
        return sum(max(0.0, min(b, now if e is None else e) - max(a, s)) for s, e in self.spans)


# ---------------------------------------------------------------- listening log
class ListenLog:
    """When the mic was actually listening (connected and hearing sound).

    Quiet stretches only count while the mic was listening, so unplugging it,
    a Wi-Fi outage or a loose wire can't set a quiet record."""

    def __init__(self, data_dir):
        self.path = os.path.join(data_dir, "listening.json")
        self.spans = []          # [start, end] in epoch seconds
        self.open = False        # True while the mic is listening right now
        self.version = 0
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    self.spans = [[float(a), float(b)] for a, b in json.load(f)]
            except (OSError, ValueError, TypeError):
                self.spans = []

    def _save(self):
        write_json_atomic(self.path, [[round(a, 1), round(b, 1)] for a, b in self.spans])

    def start(self, now):
        if not self.open:
            self.spans.append([now, now])
            self.open = True
            self.version += 1
            self._save()

    def touch(self, now):
        if self.open:
            self.spans[-1][1] = now
            self._save()

    def stop(self, when):
        if self.open:
            self.spans[-1][1] = max(self.spans[-1][0], when)
            self.open = False
            self.version += 1
            self._save()

    def first(self):
        return self.spans[0][0] if self.spans else None

    def merged(self, now):
        """Listening spans with short gaps joined. An open span runs to now."""
        out = []
        for i, (a, b) in enumerate(self.spans):
            if self.open and i == len(self.spans) - 1:
                b = now
            if out and a - out[-1][1] < MERGE_GAP:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    def cut(self, a, b, now):
        """Forget listening between a and b (a cleared day must not count as quiet)."""
        closed = self.spans[:-1] if self.open else self.spans
        out = []
        for s, e in closed:
            if s < a:
                out.append([s, min(e, a)])
            if e > b:
                out.append([max(s, b), e])
        if self.open:
            s = self.spans[-1][0]
            if s < a:
                out.append([s, a])
            if s < b:
                s = b if now >= b else now
            out.append([s, max(s, now)])
        self.spans = out
        self.version += 1
        self._save()


def busiest(times, width):
    """Most barks inside any window of `width` seconds. times must be sorted."""
    best, bi, bj, i = 0, 0, 0, 0
    for j, t in enumerate(times):
        while t - times[i] >= width:
            i += 1
        if j - i + 1 > best:
            best, bi, bj = j - i + 1, i, j
    return {"value": best, "start": times[bi], "end": times[bj]} if best else None


def first_over(times, width, target):
    """When a window of `width` seconds first held more than `target` barks (the time of the
    bark that tipped it over), or None. times must be sorted."""
    i = 0
    for j, t in enumerate(times):
        while t - times[i] >= width:
            i += 1
        if j - i + 1 > target:
            return t
    return None


def current_hour_window(times, now):
    """The barking hour going on right now, for the hourly high score's countdown.
    An hour starts at a bark when no hour is already running and lasts 60 minutes; the next
    bark after it ends starts the next one. Returns (start, count so far) or None."""
    i1 = bisect_right(times, now)
    if not i1:
        return None
    # a gap of an hour or more always ends an hour, so start counting from the last such gap
    k = i1 - 1
    while k > 0 and times[k] - times[k - 1] < 3600:
        k -= 1
    start = times[k]
    while True:
        j = bisect_left(times, start + 3600, k, i1)
        if j >= i1:
            break
        start, k = times[j], j
    if now >= start + 3600:
        return None
    return start, i1 - bisect_left(times, start, 0, i1)


def quiet_in_span(times, s, e):
    """Gaps with no barks inside one listening span: [(start, end, start_kind, end_kind)]."""
    gaps = []
    prev, kind = s, "mic_on"
    for t in times[bisect_left(times, s):bisect_right(times, e)]:
        gaps.append((prev, t, kind, "bark"))
        prev, kind = t, "bark"
    gaps.append((prev, e, kind, "mic_off"))
    return gaps


# ---------------------------------------------------------------- history (public page)
QUIET_DAY_UNDER = 50        # a "quiet day" for the quiet streak: fewer barks than this
BUSY_AVG_DAYS = 30          # a "busy day" beats his average over this many days before it
STREAK_SKIP_OUTAGE = 3600   # a day with more mic outage than this is skipped by the streaks
SCHEDULE_RECENT_DAYS = 30   # the second line on the schedule chart


def _midnight(day):
    """Epoch seconds at local midnight starting this day (YYYY-MM-DD)."""
    return datetime.combine(date.fromisoformat(day), datetime.min.time(), TZ).timestamp()


def _next_day(day):
    return (date.fromisoformat(day) + timedelta(days=1)).isoformat()


def _day_range(first, last):
    out, d = [], date.fromisoformat(first)
    end = date.fromisoformat(last)
    while d <= end:
        out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def record_log(store, listen, now):
    """Every time one of the four records fell, rebuilt by replaying all stored barks
    (with today's labels) and the mic's listening log. Newest first."""
    times = [t for t in store.all_bark_times() if t <= now]
    today = today_str()
    raw = []

    # minute and hour: the busiest window grows bark by bark, so a run of increases
    # within one window's length of each other is one record falling, not several
    for kind, width in (("minute", 60), ("hour", 3600)):
        best, best_at, i, cur = 0, None, 0, None
        for j, t in enumerate(times):
            while t - times[i] >= width:
                i += 1
            c = j - i + 1
            if c > best:
                if cur is not None and t - cur["_last"] < width:
                    cur["value"], cur["_last"] = c, t
                else:
                    cur = {"record": kind, "_at": t, "_last": t, "value": c,
                           "old": best or None, "_old_at": best_at, "ongoing": False}
                    raw.append(cur)
                    best_at = t
                best = c

    # day: the record falls at the bark that takes the day past the old record
    best, best_at = 0, None
    for d in sorted(store.counts):
        v = store.counts[d]
        if d > today or v <= best:
            continue
        s, e = _midnight(d), _midnight(_next_day(d))
        day_times = times[bisect_left(times, s):bisect_left(times, e)]
        at = day_times[best] if best < len(day_times) else (day_times[-1] if day_times else s)
        raw.append({"record": "day", "_at": at, "value": v, "old": best or None,
                    "_old_at": best_at, "ongoing": d == today})
        best, best_at = v, at

    # quiet: only time the mic was listening counts (same rule as the HI-SCORES board)
    best, best_at = 0, None
    spans = listen.merged(now)
    for k, (a, b) in enumerate(spans):
        is_open = listen.open and k == len(spans) - 1
        gaps = quiet_in_span(times, a, now if is_open else b)
        for g_i, g in enumerate(gaps):
            length = g[1] - g[0]
            if length <= best:
                continue
            at = g[0] + best if best else g[1]   # the moment it passed the old record
            raw.append({"record": "quiet", "_at": at, "value": round(length),
                        "old": round(best) if best else None, "_old_at": best_at,
                        "ongoing": is_open and g_i == len(gaps) - 1})
            best, best_at = length, at

    iso = lambda t: datetime.fromtimestamp(t, TZ).isoformat(timespec="seconds")
    raw.sort(key=lambda r: r["_at"], reverse=True)
    out = []
    for r in raw:
        out.append({
            "record": r["record"],
            "at": iso(r["_at"]),
            "value": r["value"],
            "old": r["old"],
            "margin": None if r["old"] is None else r["value"] - r["old"],
            "stood": None if r["_old_at"] is None else round(r["_at"] - r["_old_at"]),
            "ongoing": r["ongoing"],
        })
    return out


def monthly_totals(store):
    first = store.first_day()
    if not first:
        return []
    today = today_str()
    months = {}
    for d in _day_range(first, today):
        m = months.setdefault(d[:7], {"month": d[:7], "total": 0, "done_total": 0, "done_days": 0,
                                       "best": None, "current": d[:7] == today[:7]})
        v = store.counts.get(d, 0)
        m["total"] += v
        if d < today and not store.left_out(d):   # the average only uses full days that are over
            m["done_total"] += v
            m["done_days"] += 1
        if v > 0 and (m["best"] is None or v > m["best"]["barks"]):
            m["best"] = {"date": d, "barks": v}
    out = []
    for m in sorted(months.values(), key=lambda m: m["month"], reverse=True):
        out.append({"month": m["month"], "total": m["total"], "current": m["current"],
                    "avg": round(m["done_total"] / m["done_days"], 1) if m["done_days"] else None,
                    "avg_days": m["done_days"], "best": m["best"]})
    return out


def hours_or_paused(store, day):
    """Barks for each hour of the day, with None for hours that were mostly paused."""
    hours = store.hourly(day)
    start = _midnight(day)
    if store.pauses.seconds(start, _midnight(_next_day(day))) <= 0:
        return hours
    base = datetime.combine(date.fromisoformat(day), datetime.min.time(), TZ)
    for h in range(24):
        a = base.replace(hour=h).timestamp()
        if store.pauses.seconds(a, a + 3600) > 1800:
            hours[h] = None
    return hours


def schedule(store):
    """Average barks for each hour of the day, over finished days: all of them, and the last 30."""
    first = store.first_day()
    yesterday = (now_local().date() - timedelta(days=1)).isoformat()
    if not first or first > yesterday:
        return None
    days = _day_range(first, yesterday)
    hours = {d: hours_or_paused(store, d) for d in days}

    def avg(ds):
        out = []
        for h in range(24):
            vals = [hours[d][h] for d in ds if hours[d][h] is not None]
            out.append(round(sum(vals) / len(vals), 1) if vals else 0)
        return out
    recent = days[-SCHEDULE_RECENT_DAYS:]
    return {"all": avg(days), "all_days": len(days), "recent": avg(recent), "recent_days": len(recent)}


def streaks(store, listen, now):
    """Busy streak: days in a row above his average for the 30 days before.
    Quiet streak: days in a row under QUIET_DAY_UNDER barks. Only finished days count;
    a day with more than an hour of mic outage is skipped (it neither counts nor breaks a streak)."""
    first = store.first_day()
    yesterday = (now_local().date() - timedelta(days=1)).isoformat()
    if not first or first > yesterday:
        return None
    spans = listen.merged(now)
    tracked_from = listen.first()

    def outage(d):
        if tracked_from is None:
            return 0
        s, e = max(_midnight(d), tracked_from), _midnight(_next_day(d))
        if s >= e:
            return 0       # before the listening log existed: nothing to judge by
        heard = sum(max(0.0, min(b, e) - max(a, s)) for a, b in spans)
        return (e - s) - heard

    days = _day_range(first, yesterday)
    kept = []              # (day, barks) for days that aren't skipped
    skipped = 0
    skipped_list = []
    for d in days:
        if outage(d) > STREAK_SKIP_OUTAGE:
            skipped += 1
            skipped_list.append(d)
        else:
            kept.append((d, store.counts.get(d, 0)))

    def first_reach(flags, n):
        run_len = 0
        for d, ok in flags:
            if ok is None:
                continue
            run_len = run_len + 1 if ok else 0
            if run_len >= n:
                return d
        return None

    def run(flags):
        best = cur = None
        for d, ok in flags:
            if ok is None:          # can't be judged: leave the streak as it is
                continue
            if ok:
                cur = {"days": 1, "start": d, "end": d} if cur is None else {**cur, "days": cur["days"] + 1, "end": d}
                if best is None or cur["days"] > best["days"]:
                    best = dict(cur)
            else:
                cur = None
        return {"best": best, "current": cur}

    busy_flags = []
    for i, (d, v) in enumerate(kept):
        floor = (date.fromisoformat(d) - timedelta(days=BUSY_AVG_DAYS)).isoformat()
        before = [x for dd, x in kept[:i] if dd >= floor]
        busy_flags.append((d, None if not before else v > sum(before) / len(before)))
    quiet_flags = [(d, v < QUIET_DAY_UNDER) for d, v in kept]
    return {"busy": run(busy_flags), "quiet": run(quiet_flags), "quiet_under": QUIET_DAY_UNDER,
            "skipped_days": skipped, "skipped_list": skipped_list,
            "busy_7_day": first_reach(busy_flags, 7)}


def spell_records(store):
    """A spell is one bark event (what the counter's own page calls an event)."""
    longest, per_day = None, {}
    for e in store.events:
        if e["type"] != "bark":
            continue
        n = store.counted(e)
        if n == 0:
            continue
        bt = store.bark_times_of(e)
        secs = max(e["duration"], bt[-1] - bt[0] if len(bt) > 1 else 0.0)
        day = store.day_of(e)
        per_day[day] = per_day.get(day, 0) + 1
        if longest is None or secs > longest["seconds"]:
            longest = {"seconds": round(secs, 1), "date": day, "barks": n,
                       "at": e["ts"].isoformat(timespec="seconds")}
    most = None
    for d in sorted(per_day):
        if most is None or per_day[d] > most["count"]:
            most = {"count": per_day[d], "date": d}
    return {"longest": longest, "most_in_day": most}


# ---------------------------------------------------------------- achievements (public page)
CHAIN_GAP = 0.6       # multi-bark medals: each bark within this many seconds of the one before.
                      # Tuned on his real barks (Nov 2026): his barks are about 0.4 s apart inside a volley,
                      # so at 0.6 s each medal is roughly half as common as the one below it.
SPREE_GAP = 60.0      # spree medals: a full minute of quiet ends the spree
RECENT_MEDALS = 900   # medals from the last 15 minutes go to the page's live medal feed
MULTI_NAMES = {2: "Double Bark", 3: "Triple Bark", 4: "Overbark", 5: "Barktacular", 6: "Barktrocity",
               7: "Barkimanjaro", 8: "Barktastrophe", 9: "Barkpocalypse", 10: "Barkionaire"}
# barks in a spree (no full minute of quiet); thresholds tuned on his real barks the same way
SPREE_NAMES = {10: "Barking Spree", 25: "Barking Frenzy", 50: "Running Riot", 75: "Rampage",
               100: "Untouchable", 150: "Invincible", 250: "Inconceivable", 400: "Unfrigginbarkable"}
TIERS = [("normal", "Normal", 250), ("heroic", "Heroic", 500), ("legendary", "Legendary", 1000),
         ("mythic", "Mythic", 1500)]
MILESTONES = [("m10k", "10K", 10000), ("m25k", "25K", 25000), ("m50k", "50K", 50000),
              ("finish", "Finish the Fight", 100000)]


def _runs(times, gap):
    """Split sorted bark times into runs where each bark is within `gap` s of the one before."""
    runs, cur = [], []
    for t in times:
        if cur and t - cur[-1] > gap:
            runs.append(cur)
            cur = []
        cur.append(t)
    if cur:
        runs.append(cur)
    return runs


def _covered(spans, a, b):
    """True when the mic was listening for the whole of a..b (one merged listening span)."""
    return any(s <= a and e >= b for s, e in spans)


def achievements(store, listen, now, log_entries, streak_info):
    times = [t for t in store.all_bark_times() if t <= now]
    today = today_str()
    iso = lambda t: datetime.fromtimestamp(t, TZ).isoformat(timespec="seconds")
    day_of = lambda t: datetime.fromtimestamp(t, TZ).strftime("%Y-%m-%d")

    # ---- counted medals: each chain or spree counts once, at the highest medal it reached
    multi = {lv: {"today": 0, "all": 0} for lv in MULTI_NAMES}
    spree = {lv: {"today": 0, "all": 0} for lv in SPREE_NAMES}
    recent = []
    for group, gap, table in (("multi", CHAIN_GAP, multi), ("spree", SPREE_GAP, spree)):
        for run in _runs(times, gap):
            n = len(run)
            if group == "multi":
                if n < 2:
                    continue
                lv = min(n, 10)
                name = MULTI_NAMES[lv]
            else:
                if n < min(SPREE_NAMES):
                    continue
                lv = max(k for k in SPREE_NAMES if k <= n)
                name = SPREE_NAMES[lv]
            table[lv]["all"] += 1
            if day_of(run[-1]) == today:
                table[lv]["today"] += 1
            if now - run[-1] <= RECENT_MEDALS:
                recent.append({"group": group, "level": lv, "name": name,
                               "id": f"{group}-{run[0]:.2f}", "at": iso(run[-1])})
    recent.sort(key=lambda r: r["at"])
    medals = {
        "multi": [{"level": lv, "name": MULTI_NAMES[lv], **multi[lv]} for lv in MULTI_NAMES],
        "spree": [{"level": lv, "name": SPREE_NAMES[lv], **spree[lv]} for lv in SPREE_NAMES],
    }

    # ---- one-time badges: the moment each was first earned (epoch seconds) or None
    earned = {}
    spans = listen.merged(now)
    first_day = store.first_day()
    finished = []
    if first_day:
        yesterday = (now_local().date() - timedelta(days=1)).isoformat()
        if first_day <= yesterday:
            finished = _day_range(first_day, yesterday)

    def nth_on_day(d, k):
        """Time of the k-th bark (1-based) on day d."""
        s, e = _midnight(d), _midnight(_next_day(d))
        dt = times[bisect_left(times, s):bisect_left(times, e)]
        return dt[k - 1] if 0 < k <= len(dt) else s

    for key, _, need in TIERS:
        for d in sorted(store.counts):
            if store.counts[d] >= need:
                earned[key] = nth_on_day(d, need)
                break

    t = first_over(times, 3600, 99)
    earned["century"] = t

    earned["night_owl"] = next((t for t in times if 2 <= datetime.fromtimestamp(t, TZ).hour < 4), None)
    # up early: a bark between 4 and 5 AM after at least 3 hours of quiet (not a late-night bark)
    earned["wake_me"] = next((t for i, t in enumerate(times)
                              if datetime.fromtimestamp(t, TZ).hour == 4 and (i == 0 or t - times[i - 1] >= 3 * 3600)),
                             None)

    # quiet badges only count time the mic was listening
    for d in _day_range(first_day, today) if first_day else []:
        s = _midnight(d)
        e = s + 6 * 3600
        if "active_camo" not in earned and e <= now and _covered(spans, s, e) \
                and bisect_left(times, e) == bisect_left(times, s):
            earned["active_camo"] = e
    # whole-day quiet badges only judge days the listening log covered from midnight,
    # so a day the mic (or the log) wasn't running can't pass as a quiet day
    tracked_from = listen.first()
    judged = [d for d in finished if tracked_from is not None and _midnight(d) >= tracked_from]
    for d in judged:
        s, e = _midnight(d), _midnight(_next_day(d))
        if store.counts.get(d, 0) == 0 and _covered(spans, s, e) \
                and bisect_left(times, e) == bisect_left(times, s):
            earned["perfection"] = e - 1
            break
    skipped = set(streak_info.get("skipped_list", [])) if streak_info else set()
    for d in judged:
        if d not in skipped and store.counts.get(d, 0) < QUIET_DAY_UNDER:
            earned["monk_mode"] = _midnight(_next_day(d)) - 1
            break
    for k, (a, b) in enumerate(spans):
        if "cryo_sleep" in earned:
            break
        end = now if (listen.open and k == len(spans) - 1) else b
        for g in quiet_in_span(times, a, end):
            if g[1] - g[0] >= 6 * 3600:
                earned["cryo_sleep"] = g[0] + 6 * 3600
                break

    # headshot: one bark, nothing for 30 minutes either side, mic listening the whole hour
    for i, t in enumerate(times):
        before = times[i - 1] if i else None
        after = times[i + 1] if i + 1 < len(times) else None
        if (before is None or t - before >= 1800) and (after is None or after - t >= 1800) \
                and t + 1800 <= now and _covered(spans, t - 1800, t + 1800):
            earned["headshot"] = t + 1800
            break

    for d in _day_range(first_day, today) if first_day else []:
        if all(v > 0 for v in store.hourly(d)):
            earned["extermination"] = nth_on_day(d, store.counts.get(d, 0))
            break

    howls = [e for e in store.events if e["type"] == "howl" and store.labels.get(e["id"]) != "no"]
    if howls:
        earned["the_flood"] = min(h["ts"].timestamp() for h in howls)

    for key, _, n in MILESTONES:
        earned[key] = times[n - 1] if len(times) >= n else None

    # early on every record falls within minutes, so only a record that had stood a full day counts
    beaten = sorted((r for r in log_entries if r["old"] is not None and (r["stood"] or 0) >= 86400),
                    key=lambda r: r["at"])
    if beaten:
        earned["record_breaker"] = datetime.fromisoformat(beaten[0]["at"]).timestamp()
    by_day = {}
    for r in beaten:
        if r["record"] in ("minute", "hour", "day"):
            by_day.setdefault(r["at"][:10], {})[r["record"]] = datetime.fromisoformat(r["at"]).timestamp()
    for d in sorted(by_day):
        if len(by_day[d]) == 3:
            earned["triple_crown"] = max(by_day[d].values())
            break
    hot = streak_info.get("busy_7_day") if streak_info else None
    if hot:
        earned["hot_streak"] = _midnight(_next_day(hot)) - 1

    others = [k for k, *_ in BADGES if k != "vidmaster"]
    if all(earned.get(k) for k in others):
        earned["vidmaster"] = max(earned[k] for k in others)

    badges = []
    for key, name, group, rule in BADGES:
        t = earned.get(key)
        badges.append({"id": key, "name": name, "group": group, "rule": rule,
                       "earned": None if t is None else iso(t)})
    return {"medals": medals, "badges": badges, "recent": recent,
            "unlocked": sum(1 for b in badges if b["earned"]) +
                        sum(1 for g in medals.values() for m in g if m["all"]),
            "total": len(badges) + len(MULTI_NAMES) + len(SPREE_NAMES)}


BADGES = [
    # id, name, group, rule
    ("normal", "Normal", "tier", "250 barks in a day"),
    ("heroic", "Heroic", "tier", "500 barks in a day"),
    ("legendary", "Legendary", "tier", "1,000 barks in a day"),
    ("mythic", "Mythic", "tier", "1,500 barks in a day"),
    ("cryo_sleep", "Cryo Sleep", "quiet", "6 hours of quiet while the mic was listening"),
    ("monk_mode", "Monk Mode", "quiet", "A full day under 50 barks"),
    ("perfection", "Perfection", "quiet", "A full day with zero barks, mic listening the whole time"),
    ("night_owl", "Night Owl", "night", "A bark between 2 and 4 AM"),
    ("wake_me", "Wake Me When You Need Me", "night", "Up early: a bark between 4 and 5 AM after 3 hours of quiet"),
    ("active_camo", "Active Camo", "night", "No barks from midnight to 6 AM, mic listening"),
    ("century", "Century", "record", "100 barks in one hour"),
    ("extermination", "Extermination", "record", "At least one bark in all 24 hours of a day"),
    ("headshot", "Headshot", "record", "One lone bark with 30 minutes of silence on both sides"),
    ("record_breaker", "Record Breaker", "record", "Break a record that stood a day or more"),
    ("triple_crown", "Triple Crown", "record", "Minute, hour and day records all fall on one day, each after standing a day or more"),
    ("hot_streak", "Hot Streak", "record", "A 7-day busy streak"),
    ("the_flood", "The Flood", "record", "His first howl"),
    ("m10k", "10K", "lifetime", "10,000 barks all time"),
    ("m25k", "25K", "lifetime", "25,000 barks all time"),
    ("m50k", "50K", "lifetime", "50,000 barks all time"),
    ("finish", "Finish the Fight", "lifetime", "100,000 barks all time"),
    ("vidmaster", "Vidmaster", "lifetime", "Earn every other badge"),
]


def history(store, listen, now):
    log_ = record_log(store, listen, now)
    marks = {}
    for r in log_:
        marks.setdefault(r["at"][:10], []).append(r["record"])
    first = store.first_day()
    today = today_str()
    calendar = [] if not first else [
        {"date": d, "barks": store.counts.get(d, 0), "records": sorted(set(marks.get(d, [])))}
        for d in _day_range(first, today)]
    days_since = None
    if log_:
        days_since = (date.fromisoformat(today) - date.fromisoformat(log_[0]["at"][:10])).days
    streak_info = streaks(store, listen, now)
    return {
        "achievements": achievements(store, listen, now, log_, streak_info),
        "records": log_,
        "days_since_record": days_since,
        "months": monthly_totals(store),
        "calendar": calendar,
        "schedule": schedule(store),
        "streaks": streak_info,
        "spells": spell_records(store),
    }


# ---------------------------------------------------------------- statistics (internal page)
SESSION_GAP = 300.0         # a session is barks with less than 5 minutes between one and the next
TYPICAL_DAYS = 30           # "a typical day" is the average of this many days before today
TOP_N = 10
SPELL_SIZES = [(1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, None)]           # barks
SESSION_MINS = [(0, 1), (1, 5), (5, 10), (10, 20), (20, 40), (40, 60), (60, None)]       # minutes
QUIET_MINS = [(5, 10), (10, 20), (20, 30), (30, 60), (60, 120), (120, 240), (240, None)]  # minutes
DAY_SIZES = [(0, 49), (50, 99), (100, 199), (200, 299), (300, 499), (500, 749), (750, 999), (1000, None)]


def _median(vals):
    v = sorted(vals)
    n = len(v)
    return None if not n else v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _bins(values, edges, whole):
    """How many values land in each (low, high) group. whole=True: high is included."""
    out = [0] * len(edges)
    for v in values:
        for i, (lo, hi) in enumerate(edges):
            if v >= lo and (hi is None or (v <= hi if whole else v < hi)):
                out[i] += 1
                break
    return [{"lo": lo, "hi": hi, "count": c} for (lo, hi), c in zip(edges, out)]


def _split_by_hour(spans):
    """Seconds covered by spans in each clock hour: {epoch hour: seconds}."""
    out = {}
    for a, b in spans:
        h = int(a // 3600)
        while h * 3600 < b:
            out[h] = out.get(h, 0.0) + min(b, (h + 1) * 3600) - max(a, h * 3600)
            h += 1
    return out


def full_stats(store, listen, now, hist, recs):
    """Everything on the internal page's Stats tab. Same counts as the rest of the page:
    labels apply, and a bark belongs to the day and hour its event was logged in."""
    first = store.first_day()
    if not first:
        return {"empty": True}
    iso = lambda t: datetime.fromtimestamp(t, TZ).isoformat(timespec="seconds")
    today = today_str()
    days = _day_range(first, today)
    done = days[:-1]
    counts = {d: store.counts.get(d, 0) for d in days}
    midnight = {d: _midnight(d) for d in days}
    midnight[_next_day(today)] = _midnight(_next_day(today))
    span_of = lambda d: (midnight[d], midnight[_next_day(d)])
    left_out = {d for d in done if store.left_out(d)}
    usable = [d for d in done if d not in left_out]      # days the averages use
    typical = usable[-TYPICAL_DAYS:]

    times = [t for t in store.all_bark_times() if t <= now]
    t0 = bisect_left(times, midnight[today])
    today_times = times[t0:]
    between = lambda a, b: bisect_left(times, b) - bisect_left(times, a)

    # ---- hour by hour, and which hours the mic was off (offline or paused)
    spans = listen.merged(now)
    tracked = listen.first()
    heard = _split_by_hour(spans)
    grid, off, outage = {}, {}, {}
    for d in days:
        grid[d] = store.hourly(d)
        base = datetime.combine(date.fromisoformat(d), datetime.min.time(), TZ)
        flags = []
        for h in range(24):
            a = base.replace(hour=h).timestamp()
            length = min(now, a + 3600) - a
            flags.append(bool(tracked is not None and a >= tracked and length > 0
                              and heard.get(int(a // 3600), 0.0) < length / 2))
        off[d] = flags
        a, b = span_of(d)
        b = min(b, now)
        if tracked is None or b <= tracked:
            outage[d] = None        # before the listening log existed
        else:
            a = max(a, tracked)
            got = sum(v for k, v in heard.items() if a // 3600 <= k < b / 3600)
            outage[d] = max(0.0, b - a - got)
    usual = {d: hours_or_paused(store, d) if d in left_out or store.pauses.seconds(*span_of(d)) else grid[d]
             for d in done}

    # ---- spells (one bark event each) and sessions
    spells = []
    for e in store.events:
        n = store.counted(e) if e["type"] == "bark" else 0
        if n:
            bt = store.bark_times_of(e)
            spells.append({"day": store.day_of(e), "at": e["ts"].timestamp(), "barks": n,
                           "secs": max(e["duration"], bt[-1] - bt[0] if len(bt) > 1 else 0.0)})
    sessions = []
    for r in _runs(times, SESSION_GAP):
        sessions.append({"start": r[0], "end": r[-1], "secs": r[-1] - r[0], "barks": len(r),
                         "day": datetime.fromtimestamp(r[0], TZ).strftime("%Y-%m-%d")})
    quiet = []           # finished quiet stretches while the mic was listening
    for k, (a, b) in enumerate(spans):
        gaps = quiet_in_span(times, a, b)
        if listen.open and k == len(spans) - 1:
            gaps = gaps[:-1]
        quiet += [(g[0], g[1]) for g in gaps]

    def per_day(items, key=lambda i: 1):
        out = {}
        for i in items:
            out[i["day"]] = out.get(i["day"], 0) + key(i)
        return out
    spells_day, sessions_day = per_day(spells), per_day(sessions)
    secs_day = per_day(spells, lambda i: i["secs"])
    hours_day = {d: sum(1 for v in grid[d] if v) for d in days}
    howls_day = {}
    for e in store.events:
        if e["type"] == "howl" and store.labels.get(e["id"]) != "no":
            howls_day[store.day_of(e)] = howls_day.get(store.day_of(e), 0) + e["count"]
    mean = lambda by, ds: sum(by.get(d, 0) for d in ds) / len(ds) if ds else None
    rnd = lambda v, n=1: None if v is None else round(v, n)

    # ---- today against a typical day
    into = now - midnight[today]
    by_now = [between(midnight[d], midnight[d] + into) for d in typical]
    typical_now = sum(by_now) / len(by_now) if by_now else None
    typical_all = mean(counts, typical)
    curve = None
    if typical:
        run, curve = 0.0, []
        for h in range(24):
            vals = [grid[d][h] for d in typical]
            run += sum(vals) / len(vals)
            curve.append(round(run, 1))
    run, today_curve = 0, []
    for h in range(datetime.fromtimestamp(now, TZ).hour + 1):
        run += grid[today][h]
        today_curve.append(run)

    # ---- records: value, when, and today's number to set against it
    records = []

    def record(rid, label, kind, value, day=None, start=None, end=None, now_value=None, note=None):
        if value:
            records.append({"id": rid, "label": label, "kind": kind, "value": value, "day": day,
                            "start": None if start is None else iso(start),
                            "end": None if end is None else iso(end), "today": now_value, "note": note})
    day_at = lambda t: datetime.fromtimestamp(t, TZ).strftime("%Y-%m-%d")
    for rid, label, width in (("s10", "Most in 10 seconds", 10), ("minute", "Most in a minute", 60),
                              ("m10", "Most in 10 minutes", 600), ("hour", "Most in any 60 minutes", 3600)):
        b, tb = busiest(times, width), busiest(today_times, width)
        if b:
            record(rid, label, "count", b["value"], day_at(b["start"]), b["start"], b["end"],
                   tb["value"] if tb else 0)

    def best_of(by):
        """(day, value) of the highest day; the earliest wins a tie."""
        d = max(sorted(by), key=lambda k: by[k], default=None)
        return (None, 0) if d is None else (d, by[d])
    cells = [(grid[d][h], d, h) for d in days for h in range(24) if grid[d][h]]
    if cells:
        v, d, h = max(cells, key=lambda c: c[0])
        record("clock", "Most in a clock hour", "count", v, d, now_value=max(grid[today]), note=f"hour:{h}")
    d, v = best_of(counts)
    record("day", "Most in a day", "count", v, d, now_value=counts[today])
    weeks = {}
    for d in days:
        monday = (date.fromisoformat(d) - timedelta(days=date.fromisoformat(d).weekday())).isoformat()
        weeks[monday] = weeks.get(monday, 0) + counts[d]
    this_monday = (date.fromisoformat(today) - timedelta(days=date.fromisoformat(today).weekday())).isoformat()
    d, v = best_of(weeks)
    record("week", "Most in a week", "count", v, None if d is None else max(d, first),
           now_value=weeks.get(this_monday, 0), note="week")

    def top(items, key):
        return max(items, key=lambda i: i[key], default=None)
    ses_today = [i for i in sessions if i["day"] == today]
    sp_today = [i for i in spells if i["day"] == today]
    if sessions:
        b = top(sessions, "secs")
        record("ses_long", "Longest session", "dur", round(b["secs"]), b["day"], b["start"], b["end"],
               round(max((i["secs"] for i in ses_today), default=0)), f"barks:{b['barks']}")
        b = top(sessions, "barks")
        record("ses_big", "Most barks in a session", "count", b["barks"], b["day"], b["start"], b["end"],
               max((i["barks"] for i in ses_today), default=0))
    if spells:
        b = top(spells, "secs")
        record("sp_long", "Longest spell", "dur", round(b["secs"], 1), b["day"], b["at"] - b["secs"], None,
               round(max((i["secs"] for i in sp_today), default=0), 1), f"barks:{b['barks']}")
        b = top(spells, "barks")
        record("sp_big", "Most barks in a spell", "count", b["barks"], b["day"], b["at"], None,
               max((i["barks"] for i in sp_today), default=0))
    d, v = best_of(spells_day)
    record("sp_day", "Most spells in a day", "count", v, d, now_value=spells_day.get(today, 0))
    d, v = best_of(secs_day)
    record("time_day", "Most time barking in a day", "dur", round(v), d, now_value=round(secs_day.get(today, 0)))
    d, v = best_of(hours_day)
    record("hours_day", "Most hours of the day with a bark", "of24", v, d, now_value=hours_day[today])
    d, v = best_of(howls_day)
    record("howls", "Most howls in a day", "count", v, d, now_value=howls_day.get(today, 0))
    q, cur = recs["quiet"], recs["current_quiet"]
    if q:
        records.append({"id": "quiet", "label": "Longest quiet stretch", "kind": "dur", "value": q["seconds"],
                        "day": q["start"][:10], "start": q["start"], "end": q["end"],
                        "today": cur["seconds"] if cur else None, "note": "ongoing" if q["ongoing"] else "now"})
    st = hist["streaks"]
    for rid, label in (("busy", "Longest busy streak"), ("quiet", "Longest quiet-day streak")):
        if st and st[rid]["best"]:
            b, c = st[rid]["best"], st[rid]["current"]
            records.append({"id": "streak_" + rid, "label": label, "kind": "days", "value": b["days"],
                            "day": b["start"], "start": None, "end": None, "today": c["days"] if c else 0,
                            "note": "streak:" + b["end"]})
    # the quietest day needs a day the mic heard nearly all of
    full = [d for d in done if outage[d] is not None and outage[d] <= STREAK_SKIP_OUTAGE
            and tracked <= midnight[d]]
    if full:
        d = min(full, key=lambda k: counts[k])
        records.append({"id": "quietest", "label": "Quietest full day", "kind": "count", "value": counts[d],
                        "day": d, "start": None, "end": None, "today": None, "note": None})

    # ---- by weekday, and weekday by hour
    by_wd = [[d for d in usable if date.fromisoformat(d).weekday() == w] for w in range(7)]
    weekday = [{"avg": rnd(mean(counts, ds)), "days": len(ds)} for ds in by_wd]
    week_hours = []
    for w in range(7):
        ds = [d for d in done if date.fromisoformat(d).weekday() == w]
        row = []
        for h in range(24):
            vals = [usual[d][h] for d in ds if usual[d][h] is not None]
            row.append(round(sum(vals) / len(vals), 1) if vals else None)
        week_hours.append(row)

    # ---- the usual first and last bark of a day (5 AM starts the day, so late nights don't count as early)
    firsts, lasts = [], []
    for d in usable:
        a, b = span_of(d)
        i, j = bisect_left(times, a + 5 * 3600), bisect_left(times, b)
        if i < j:
            firsts.append(times[i] - a)
            lasts.append(times[j - 1] - a)
    clock = lambda secs: None if secs is None else f"{int(secs // 3600) % 24:02d}:{int(secs % 3600 // 60):02d}"

    # ---- the counter itself
    listened = sum(b - a for a, b in spans)
    since = None if tracked is None else now - tracked
    paused = 0.0 if tracked is None else store.pauses.seconds(tracked, now)
    since_tracked = 0 if tracked is None else len(times) - bisect_left(times, tracked)
    judged = [i for i in store.events + store.near if i["type"] != "howl" and store.labels.get(i["id"])]
    wrong = sum(1 for i in judged if (i["type"] == "bark") != (store.labels[i["id"]] == "yes"))

    day7, day14 = now - 7 * 86400, now - 14 * 86400
    prev7 = between(day14, day7) if days[0] <= day_at(day14) else None
    ranked = sorted(counts.values(), reverse=True)
    rec_marks = {c["date"]: c["records"] for c in hist["calendar"]}
    top_items = lambda items, key: sorted(items, key=lambda i: i[key], reverse=True)[:TOP_N]
    current_quiet = None if not cur else (datetime.fromisoformat(cur["since"]).timestamp(), now)
    return {
        "today": {
            "date": today, "barks": counts[today], "typical_now": rnd(typical_now), "typical_day": rnd(typical_all),
            "typical_days": len(typical),
            "projected": None if typical_all is None else round(counts[today] + max(0.0, typical_all - typical_now)),
            "rank": ranked.index(counts[today]) + 1, "of": len(days),
            "spells": spells_day.get(today, 0), "sessions": sessions_day.get(today, 0),
            "barking_secs": round(secs_day.get(today, 0)), "howls": howls_day.get(today, 0),
            "first": iso(today_times[0]) if today_times else None,
            "peak_hour": grid[today].index(max(grid[today])) if max(grid[today]) else None,
            "peak_hour_barks": max(grid[today]),
        },
        "week": {"last7": len(times) - bisect_left(times, day7), "prev7": prev7,
                 "paused7": round(store.pauses.seconds(day7, now)),
                 "paused14": round(store.pauses.seconds(day14, day7))},
        "all": {
            "barks": sum(counts.values()), "since": first, "days": len(days), "avg": rnd(store.avg_all()[0]),
            "median": rnd(_median([counts[d] for d in usable])), "howls": sum(howls_day.values()),
            "spells": len(spells), "sessions": len(sessions),
            "spells_day": rnd(mean(spells_day, usable)), "sessions_day": rnd(mean(sessions_day, usable)),
            "barks_spell": rnd(sum(i["barks"] for i in spells) / len(spells)) if spells else None,
            "barks_session": rnd(sum(i["barks"] for i in sessions) / len(sessions)) if sessions else None,
            "session_secs": round(_median([i["secs"] for i in sessions])) if sessions else None,
            "barking_secs": round(sum(secs_day.values())), "barking_secs_day": rnd(mean(secs_day, usable)),
            "per_hour": rnd(since_tracked / (listened / 3600)) if listened >= 3600 else None,
            "hours_day": rnd(mean(hours_day, usable)),
            "quiet_hours": rnd(100 * (1 - sum(hours_day[d] for d in usable) / (24 * len(usable)))) if usable else None,
            "first_bark": clock(_median(firsts)), "last_bark": clock(_median(lasts)),
            "days_since_record": hist["days_since_record"],
        },
        "mic": {
            "tracked_since": None if tracked is None else iso(tracked),
            "listening_pct": None if not since else round(100 * min(1.0, listened / since), 1),
            "listened_secs": round(listened), "paused_secs": round(paused), "pauses": len(store.pauses.spans),
            "offline_secs": None if since is None else round(max(0.0, since - listened - paused)),
            "near_misses": len(store.near), "events": sum(1 for e in store.events if e["type"] == "bark"),
            "labelled": len(judged), "labelled_wrong": wrong,
        },
        "curve": {"typical": curve, "today": today_curve, "now": round(into / 3600, 2), "days": len(typical)},
        "records": records,
        "streaks": st,
        "days": [{"date": d, "barks": counts[d], "howls": howls_day.get(d, 0), "sessions": sessions_day.get(d, 0),
                  "paused": round(store.pauses.seconds(*span_of(d))),
                  "off": None if outage[d] is None else round(outage[d]),
                  "records": rec_marks.get(d, [])} for d in days],
        "recent_hours": [{"date": d, "hours": grid[d], "off": off[d]} for d in days[-28:]],
        "schedule": hist["schedule"], "weekday": weekday, "week_hours": week_hours,
        "spell_sizes": _bins([i["barks"] for i in spells], SPELL_SIZES, True),
        "session_lengths": _bins([i["secs"] / 60 for i in sessions], SESSION_MINS, False),
        "quiet_lengths": _bins([(b - a) / 60 for a, b in quiet], QUIET_MINS, False),
        "day_sizes": _bins([counts[d] for d in usable], DAY_SIZES, True),
        "top": {
            "days": [{"day": d, "barks": counts[d]} for d in sorted(days, key=lambda k: (-counts[k], k))[:TOP_N]
                     if counts[d]],
            "hours": [{"day": d, "hour": h, "barks": v}
                      for v, d, h in sorted(cells, key=lambda c: (-c[0], c[1], c[2]))[:TOP_N]],
            "sessions": [{"start": iso(i["start"]), "end": iso(i["end"]), "secs": round(i["secs"]),
                          "barks": i["barks"]} for i in top_items(sessions, "secs")],
            "quiet": [{"start": iso(a), "end": iso(b), "secs": round(b - a), "ongoing": (a, b) == current_quiet}
                      for a, b in sorted(quiet + ([current_quiet] if current_quiet else []),
                                         key=lambda g: g[0] - g[1])[:TOP_N]],
        },
        "months": hist["months"], "record_log": hist["records"],
    }


# ---------------------------------------------------------------- public page
class R2Uploader:
    """Uploads files to one Cloudflare R2 bucket over its S3 API (AWS signature v4)."""

    REGION = "auto"

    def __init__(self, endpoint, bucket, key_id, secret):
        if "://" not in endpoint:
            endpoint = "https://" + endpoint
        u = urlsplit(endpoint)
        if u.scheme != "https" or not u.hostname:
            raise ValueError("PUBLIC_R2_ENDPOINT should look like https://<account id>.r2.cloudflarestorage.com")
        # the endpoint is sometimes copied with the bucket on the end; only the host matters
        self.host = u.hostname if u.port in (None, 443) else f"{u.hostname}:{u.port}"
        self.bucket = bucket
        self.key_id = key_id
        self.secret = secret

    @staticmethod
    def _hmac(key, msg):
        return hmac.new(key, msg.encode(), hashlib.sha256).digest()

    def signed_headers(self, method, path, body, when=None):
        """Headers that authorise one request. path must already be URL-encoded."""
        when = when or datetime.now(timezone.utc)
        amz_date = when.strftime("%Y%m%dT%H%M%SZ")
        day = amz_date[:8]
        payload = hashlib.sha256(body).hexdigest()
        signed = "host;x-amz-content-sha256;x-amz-date"
        canonical = "\n".join([
            method, path, "",
            f"host:{self.host}\nx-amz-content-sha256:{payload}\nx-amz-date:{amz_date}\n",
            signed, payload,
        ])
        scope = f"{day}/{self.REGION}/s3/aws4_request"
        to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope,
                             hashlib.sha256(canonical.encode()).hexdigest()])
        k = self._hmac(("AWS4" + self.secret).encode(), day)
        for part in (self.REGION, "s3", "aws4_request"):
            k = self._hmac(k, part)
        sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
        return {
            "x-amz-date": amz_date,
            "x-amz-content-sha256": payload,
            "Authorization": f"AWS4-HMAC-SHA256 Credential={self.key_id}/{scope}, "
                             f"SignedHeaders={signed}, Signature={sig}",
        }

    async def put(self, session, key, body, content_type, cache_control):
        path = "/" + quote(self.bucket, safe="") + "/" + quote(key, safe="/~")
        headers = self.signed_headers("PUT", path, body)
        headers["Content-Type"] = content_type
        headers["Cache-Control"] = cache_control
        async with session.put(f"https://{self.host}{path}", data=body, headers=headers) as r:
            if r.status != 200:
                text = (await r.text())[:300].replace("\n", " ")
                raise RuntimeError(f"R2 answered {r.status}: {text}")


class PublicPage:
    """Keeps the public copy of the page up to date in the R2 bucket.

    Upload problems are logged and retried; they never affect counting."""

    SETTINGS = ("PUBLIC_R2_ENDPOINT", "PUBLIC_R2_BUCKET", "PUBLIC_R2_ACCESS_KEY_ID",
                "PUBLIC_R2_SECRET_ACCESS_KEY")

    def __init__(self, server):
        self.server = server
        self.r2 = None
        self.off_reason = None
        self.source = None
        self.page_sent = False
        self.last_push = None        # monotonic time of the last data upload
        self.last_key = None
        self.fails = 0
        self.retry_at = 0.0
        self.last_fail_log = 0.0
        self.ever_ok = False
        cfg = {k: os.getenv(k, "").strip() for k in self.SETTINGS}
        if any(cfg.values()):
            self.source = "environment"
        if os.path.exists(PUBLIC_SECRET_FILE):
            try:
                found = self._read_secret_file(PUBLIC_SECRET_FILE)
                cfg.update({k: found[k] for k in self.SETTINGS if found.get(k)})
                self.source = PUBLIC_SECRET_FILE
            except OSError as e:
                self.off_reason = f"can't read {PUBLIC_SECRET_FILE}: {e.strerror or e}"
                return
        missing = [k for k, v in cfg.items() if not v]
        if len(missing) == len(cfg):
            self.off_reason = f"no R2 settings ({PUBLIC_SECRET_FILE} not found)"
        elif missing:
            self.off_reason = "missing " + ", ".join(missing)
        else:
            try:
                self.r2 = R2Uploader(*cfg.values())
            except ValueError as e:
                self.off_reason = str(e)

    @staticmethod
    def _read_secret_file(path):
        out = {}
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("\"'")
        return out

    def describe(self):
        if self.r2 is None:
            return f"public page: off ({self.off_reason})"
        return f"public page: on, uploading to R2 bucket {self.r2.bucket} (credentials from {self.source})"

    async def run(self):
        if self.r2 is None:
            return
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as session:
            while True:
                now = time.monotonic()
                if now >= self.retry_at:
                    try:
                        await self._tick(session, now)
                    except Exception as e:      # network, R2 or anything else: log and retry
                        self._failed(e, now)
                await asyncio.sleep(5)

    async def _tick(self, session, now):
        if not self.page_sent:
            with open(PUBLIC_HTML, "rb") as f:
                html = f.read()
            await self.r2.put(session, "index.html", html, "text/html; charset=utf-8", PUBLIC_PAGE_CACHE)
            with open(PUBLIC_HOW_HTML, "rb") as f:
                how = f.read()
            await self.r2.put(session, "how-it-works", how, "text/html; charset=utf-8", PUBLIC_PAGE_CACHE)
            self.page_sent = True
        key = self.server.public_key()
        since = None if self.last_push is None else now - self.last_push
        due = since is None or since >= PUBLIC_HEARTBEAT or (key != self.last_key and since >= PUBLIC_MIN_GAP)
        if not due:
            return
        body = json.dumps(self.server.public_snapshot(), separators=(",", ":")).encode()
        await self.r2.put(session, "data.json", body, "application/json", PUBLIC_DATA_CACHE)
        self.last_push, self.last_key = now, key
        if self.fails:
            log(f"public page: uploads working again (after {self.fails} failed tries)")
        elif not self.ever_ok:
            log("public page: first upload done")
        self.fails, self.ever_ok = 0, True

    def _failed(self, err, now):
        self.fails += 1
        # back off: 15 s, 30 s, 1 min, 2 min, then every 5 min
        self.retry_at = now + min(300, 15 * 2 ** (self.fails - 1))
        msg = f"{type(err).__name__}: {err}" if str(err) else type(err).__name__
        if self.fails == 1:
            log(f"public page: upload failed ({msg}). Counting is unaffected; will keep retrying.")
            self.last_fail_log = now
        elif now - self.last_fail_log >= 1800:
            log(f"public page: uploads still failing ({self.fails} tries): {msg}")
            self.last_fail_log = now


# ---------------------------------------------------------------- detector
class BarkDetector:
    def __init__(self, store, settings, model):
        self.store = store
        self.s = settings
        self.model = model
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.interp = Interpreter(model_path=MODEL_PATH, experimental_preserve_all_tensors=True)
        self.interp.allocate_tensors()
        self.in_idx = self.interp.get_input_details()[0]["index"]
        self.out_idx = self.interp.get_output_details()[0]["index"]
        # the 1024-number fingerprint just before YAMNet's final layer
        self.emb_idx, self.emb_q = None, (1.0, 0)
        for d in self.interp.get_tensor_details():
            if d["name"].endswith("layer28/reduce_mean"):
                self.emb_idx, self.emb_q = d["index"], d["quantization"]
        if self.emb_idx is None:
            log("WARNING: fingerprint layer not found - the personal model will not work")
        self.reset()

    def personal_active(self):
        return bool(self.s.get("use_personal_model")) and self.model.trained and self.emb_idx is not None

    def reset(self, test=False):
        """Start fresh for a new connection."""
        self.test = test             # self-test from inside the container: don't save
        self.test_totals = {"bark": 0, "howl": 0, "near": 0}
        self.buf = np.zeros(0, dtype=np.float32)   # audio not yet framed
        self.ring = np.zeros(WIN, dtype=np.float32)  # last 0.975 s for YAMNet
        self.audio = np.zeros(AUDIO_RING, dtype=np.float32)  # last 30 s, for clips
        self.total = 0               # samples received this connection
        self.since_infer = 0
        self.floor_db = None         # room background, all pitches (the level meter's line)
        self.band_floor_db = None    # background in the bark range (the onset detector's)
        self.band_tail = np.zeros(len(BAND_FILTER) - 1, dtype=np.float32)  # filter carry-over
        self.trough = deque(maxlen=25)     # levels since the last bark faded (max 0.5 s)
        self.armed = True
        self.peak_db = -200.0
        self.last_onset = -10**9
        self.onsets = deque()        # bark onsets: [sample index, peak level in the bark range]
        self.cand = None             # bark candidate in progress
        self.howl = None             # howl in progress
        self.level_sum = 0.0
        self.level_n = 0
        self.recent_ms = deque(maxlen=50)  # last 1 s of frame power, for the live meter
        self.bark_now = 0.0          # latest YAMNet scores, for the live display
        self.howl_now = 0.0
        self.smoke_scores = deque(maxlen=20)  # last ~10 s of YAMNet's smoke alarm score

    # -- loudness onset detection, one 20 ms frame at a time
    def _frame(self, frame, frame_end):
        # the level meter, the logged levels and the room background use all pitches, as before
        ms = float(np.mean(frame * frame))
        self.recent_ms.append(ms)
        full = db(ms)
        self.level_sum += full
        self.level_n += 1
        self.floor_db = track_floor(self.floor_db, full)
        # Bark splitting only listens in the bark range. The laundry room has a constant rumble
        # far below it (mostly under 40 Hz) that is louder than the barks; measured over all
        # pitches, fast barks blurred into it and a series of 4 counted as 2.
        buf = np.concatenate([self.band_tail, frame])
        self.band_tail = buf[-len(self.band_tail):]
        band = np.convolve(buf, BAND_FILTER, mode="valid")
        level = db(float(np.mean(band * band)))
        self.band_floor_db = track_floor(self.band_floor_db, level)

        start = frame_end - FRAME
        # after an onset, wait for the level to fall 6 dB off its peak before
        # allowing the next one (stops one bark counting twice)
        self.peak_db = max(self.peak_db, level)
        if self.onsets:
            self.onsets[-1][1] = self.peak_db   # how loud the latest bark has got
        if not self.armed and level <= self.peak_db - 6:
            self.armed = True
            self.trough.clear()
        if not self.armed:
            return

        trough = min(self.trough) if self.trough else level
        self.trough.append(level)
        loud_enough = level >= max(self.band_floor_db + self.s.get("onset_db"), self.s.get("min_dbfs"))
        sharp_rise = level - trough >= self.s.get("rise_db")
        gap_ok = start - self.last_onset >= self.s.get("min_gap_ms") * SR / 1000
        if loud_enough and sharp_rise and gap_ok:
            self.onsets.append([start, level])   # [sample index, peak level in the bark range]
            self.last_onset = start
            self.armed = False
            self.peak_db = level

    @staticmethod
    def _new(w_start, w_end, score, level, emb):
        return {"start": w_start, "end": w_end, "max": score, "level": level, "neg": 0,
                "strong": None, "emb_sum": None if emb is None else emb.copy(),
                "emb_n": 0 if emb is None else 1}

    @staticmethod
    def _extend(c, w_end, score, level, emb):
        c.update(end=w_end, max=max(c["max"], score), level=max(c["level"], level), neg=0)
        if emb is not None:
            c["emb_sum"] = emb.copy() if c["emb_sum"] is None else c["emb_sum"] + emb
            c["emb_n"] += 1

    # -- YAMNet on the most recent 0.975 s
    def _infer(self):
        self.interp.set_tensor(self.in_idx, self.ring)
        self.interp.invoke()
        scores = self.interp.get_tensor(self.out_idx)[0]
        emb = None
        if self.emb_idx is not None:
            scale, zero = self.emb_q
            emb = (self.interp.get_tensor(self.emb_idx).reshape(-1).astype(np.float32) - zero) * scale
        bark = float(max(scores[c] for c in BARK_CLASSES))
        if self.s.get("include_dog_class"):
            bark = max(bark, float(scores[DOG_CLASS]))
        howl = float(scores[HOWL_CLASS])
        self.bark_now, self.howl_now = bark, howl
        self.smoke_scores.append(float(scores[SMOKE_CLASS]))
        level = db(float(np.mean(self.ring * self.ring)))
        w_end = self.total
        w_start = w_end - WIN

        # ---- bark candidates: anything at or above the near-miss floor
        if bark >= self.s.get("near_miss_min"):
            if self.cand is None:
                self.cand = self._new(w_start, w_end, bark, level, emb)
            else:
                self._extend(self.cand, w_end, bark, level, emb)
            if bark >= self.s.get("bark_threshold"):
                st = self.cand["strong"]
                self.cand["strong"] = [w_start, w_end] if st is None else [st[0], w_end]
        elif self.cand is not None:
            self.cand["neg"] += 1
            if self.cand["neg"] >= END_AFTER_NEG and not self._carrying_on():
                self._finish_cand()

        # ---- howls (counted one per howl)
        if howl >= self.s.get("howl_threshold"):
            if self.howl is None:
                self.howl = self._new(w_start, w_end, howl, level, emb)
            else:
                self._extend(self.howl, w_end, howl, level, emb)
        elif self.howl is not None:
            self.howl["neg"] += 1
            if self.howl["neg"] >= END_AFTER_NEG:
                self._finish_howl()

        # drop onsets that can no longer be part of anything (keeping enough to find barks
        # that led into a sound YAMNet flags later)
        keep_after = (w_start if self.cand is None else min(w_start, self.cand["start"])) - LEAD_KEEP
        while self.onsets and self.onsets[0][0] < keep_after:
            self.onsets.popleft()

    @staticmethod
    def _chain(onsets, edge, direction, min_level=None):
        """Onsets that continue a series away from edge (direction +1 later, -1 earlier; onsets in
        that order), each at most CARRY_GAP from the last one taken. With min_level, only those
        at least that loud are taken. Returned in time order."""
        out = []
        for o in onsets:
            if (o[0] - edge) * direction > CARRY_GAP:
                break
            if min_level is None or o[1] >= min_level:
                out.append(o)
                edge = o[0]
        return out if direction > 0 else out[::-1]

    def _count(self, span):
        """The barks to count for a sound YAMNet flagged over span (see INSIDE_DB and CARRY_DB)."""
        inside = [o for o in self.onsets if span[0] - EARLY_BARK <= o[0] < span[1]]
        if not inside:
            return inside
        earlier = [o for o in self.onsets if o[0] < span[0] - EARLY_BARK][::-1]
        later = [o for o in self.onsets if o[0] >= span[1]]
        before = self._chain(earlier, inside[0][0], -1)
        after = self._chain(later, inside[-1][0], +1)
        loudest = max(o[1] for o in before + inside + after)
        hits = [o for o in inside if o[1] >= loudest - INSIDE_DB]
        if not hits:
            return hits
        lead = self._chain(before[::-1], hits[0][0], -1, loudest - CARRY_DB)
        tail = self._chain(after, hits[-1][0], +1, loudest - CARRY_DB)
        return lead + hits + tail

    def _carrying_on(self):
        """True while the bark series may still be going after YAMNet stopped flagging it."""
        c = self.cand
        if self.total - c["end"] >= CARRY_MAX:
            return False
        hits = self._count((c["start"], c["end"]))
        return bool(hits) and self.total - hits[-1][0] < CARRY_GAP + CARRY_SETTLE

    def _clip(self, start, end):
        a = max(start - CLIP_PAD, self.total - AUDIO_RING + FRAME, 0)
        b = min(end + CLIP_PAD, self.total)
        if b <= a:
            return None
        return self.audio[np.arange(a, b) % AUDIO_RING]

    def _finish_cand(self):
        c = self.cand
        self.cand = None
        emb = None if c["emb_sum"] is None else c["emb_sum"] / c["emb_n"]
        p = self.model.predict(emb) if (self.personal_active() and emb is not None) else None
        if p is not None:
            is_bark = p >= self.s.get("personal_threshold")
            span = (c["start"], c["end"])
        else:
            is_bark = c["strong"] is not None
            span = tuple(c["strong"]) if is_bark else (c["start"], c["end"])
        hits = self._count(span)
        n = len(hits)
        # when each bark started, in seconds before now (the moment it gets logged)
        times = [(o[0] - self.total) / SR for o in hits]
        # the sound runs from the flagged part or the first bark leading into it, whichever is
        # earlier, to the end of the flagged part or half a second past the last bark counted
        # after it, whichever is later (the clip covers it all)
        start = min(c["start"], hits[0][0]) if hits else c["start"]
        end = max(c["end"], hits[-1][0] + SR // 2) if hits else c["end"]
        self.onsets = deque(o for o in self.onsets if o[0] >= c["end"] and (not hits or o[0] > hits[-1][0]))
        dur = (end - start) / SR
        mp = "" if p is None else f", your model {p:.2f}"
        detail = f"(score {c['max']:.2f}{mp}, {c['level']:.0f} dBFS, {dur:.1f}s)"
        if self.test:
            key = "bark" if is_bark else "near"
            self.test_totals[key] += max(1, n) if is_bark else 1
            label = f"BARK x{max(1, n)}" if is_bark else "near miss"
            log(f"TEST {label}  {detail}  (not saved)")
            return
        clip = self._clip(start, end) if self.s.get("save_clips") else None
        if is_bark:
            self.store.add_event("bark", max(1, n), n, c["max"], c["level"], dur, p, emb, clip, times)
            log(f"BARK x{max(1, n)}  {detail}   today: {self.store.today()}")
        else:
            self.store.add_near_miss(c["max"], c["level"], dur, n, p, emb, clip, times)
            log(f"near miss  {detail}")

    def _finish_howl(self):
        h = self.howl
        self.howl = None
        dur = (h["end"] - h["start"]) / SR
        detail = f"(score {h['max']:.2f}, {h['level']:.0f} dBFS, {dur:.1f}s)"
        if self.test:
            self.test_totals["howl"] += 1
            log(f"TEST HOWL  {detail}  (not saved)")
            return
        emb = None if h["emb_sum"] is None else h["emb_sum"] / h["emb_n"]
        clip = self._clip(h["start"], h["end"]) if self.s.get("save_clips") else None
        self.store.add_event("howl", 1, 0, h["max"], h["level"], dur, None, emb, clip)
        log(f"HOWL  {detail}   howls today: {self.store.totals(today_str())[1]}")

    # -- public: feed any amount of audio
    def feed(self, samples):
        self.buf = np.concatenate([self.buf, samples])
        n_frames = len(self.buf) // FRAME
        for i in range(n_frames):
            frame = self.buf[i * FRAME:(i + 1) * FRAME]
            self.ring = np.roll(self.ring, -FRAME)
            self.ring[-FRAME:] = frame
            pos = self.total % AUDIO_RING
            self.audio[pos:pos + FRAME] = frame
            self.total += FRAME
            self.since_infer += FRAME
            self._frame(frame, self.total)
            if self.total >= WIN and self.since_infer >= HOP:
                self.since_infer = 0
                self._infer()
        self.buf = self.buf[n_frames * FRAME:]

    def flush(self):
        """Connection closed: close out anything in progress."""
        if self.cand is not None:
            self._finish_cand()
        if self.howl is not None:
            self._finish_howl()

    def live_level(self):
        if not self.recent_ms:
            return None
        return db(sum(self.recent_ms) / len(self.recent_ms))

    def status(self):
        avg = self.level_sum / self.level_n if self.level_n else float("nan")
        self.level_sum, self.level_n = 0.0, 0
        floor = self.floor_db if self.floor_db is not None else float("nan")
        return f"level avg {avg:.0f} dBFS, background {floor:.0f} dBFS"


# ---------------------------------------------------------------- server
CLIP_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CLIP_NAME_RE = re.compile(r"^[0-9T.p-]+\.wav$")


class Server:
    def __init__(self):
        self.store = Store(DATA_DIR)
        self.settings = Settings(os.path.join(DATA_DIR, "settings.json"))
        self.model = PersonalModel(DATA_DIR)
        self.det = BarkDetector(self.store, self.settings, self.model)
        self.listen = ListenLog(DATA_DIR)
        self._quiet_cache = (None, None)
        self._prev_cache = (None, None)
        self._history_cache = (None, None)
        self._stats_cache = (None, None)
        self.current = None   # writer of the active connection
        self.peer = None
        self.connected_since = None
        self.last_audio = None
        self.training = False
        self.preview = {}     # personal-model guesses for items it didn't decide live
        self.public = PublicPage(self)
        self.smoke = smoke.SmokeLog(DATA_DIR, TZ, log, self._tell_ha)
        self.ha_news = None   # the latest alarm news not yet delivered to Home Assistant
        self.ha_task = None
        self.tasks = []       # background tasks (kept so they can't be garbage-collected)

    def _item(self, item):
        """item_json plus, when a personal model exists, its guess for this sound."""
        out = self.store.item_json(item)
        out["model_preview"] = False
        if out["model_p"] is None and self.model.trained and item["type"] != "howl":
            if item["id"] not in self.preview:
                p = self.store.emb_path(item)
                self.preview[item["id"]] = round(self.model.predict(np.load(p)), 3) \
                    if os.path.exists(p) else None
            if self.preview[item["id"]] is not None:
                out["model_p"] = self.preview[item["id"]]
                out["model_preview"] = True
        return out

    async def handle(self, reader, writer):
        peer = writer.get_extra_info("peername")
        if self.current is not None:
            log("new connection - dropping the old one")
            old, self.current = self.current, None
            self.det.flush()          # save anything the old stream was in the middle of
            self.listen.stop(self.last_audio or time.time())
            old.close()
        self.current = writer
        test = peer[0] in ("127.0.0.1", "::1")
        self.det.reset(test=test)
        self.smoke.connected(test=test)
        self.peer = peer[0]
        self.connected_since = now_local()
        log(f"connected: {peer[0]}" + ("  (self-test, nothing saved)" if test else ""))
        leftover = b""
        last_status = asyncio.get_running_loop().time()
        last_listen_check = 0.0
        try:
            while True:
                try:
                    # if the ESP loses power or Wi-Fi, the connection never closes
                    # properly - silence is the only sign it's gone
                    data = await asyncio.wait_for(reader.read(8192), timeout=AUDIO_TIMEOUT)
                except TimeoutError:
                    log(f"no audio from {peer[0]} for {AUDIO_TIMEOUT:.0f}s - mic offline")
                    break
                if not data or self.current is not writer:
                    break
                self.last_audio = time.time()
                data = leftover + data
                usable = len(data) - (len(data) % 2)
                leftover = data[usable:]
                if usable:
                    s = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32) / 32768.0
                    try:
                        # before the gain and the pause: neither affects the smoke alarm log
                        paused = self.store.pauses.since is not None
                        scores = self.det.smoke_scores
                        self.smoke.feed(s, self.last_audio, max(scores) if scores and not paused else None)
                    except Exception:
                        log("ERROR in the smoke alarm detector (barks are still counted):\n"
                            + traceback.format_exc())
                    gain_db = self.settings.get("mic_gain_db")
                    if not test and gain_db != 0:
                        s = np.clip(s * (10 ** (gain_db / 20)), -1.0, 1.0)
                    try:
                        if test or self.store.pauses.since is None:
                            self.det.feed(s)      # paused: the audio stops here, unused
                    except Exception:
                        log("ERROR while processing audio (mic stays connected):\n"
                            + traceback.format_exc())
                t = asyncio.get_running_loop().time()
                if not test and t - last_listen_check >= 10:
                    last_listen_check = t
                    self._update_listening()
                if t - last_status >= STATUS_EVERY:
                    last_status = t
                    if self.store.pauses.since is not None and not test:
                        log(f"paused - listening only for smoke alarms   today: {self.store.today()}")
                    else:
                        log(f"listening - {self.det.status()}   today: {self.store.today()}")
        except (ConnectionResetError, OSError):
            pass
        finally:
            if self.current is writer:
                self.det.flush()
                self.listen.stop(self.last_audio or time.time())
                self.current = None
                self.peer = None
                self.connected_since = None
            writer.close()
            log(f"disconnected: {peer[0]}")

    def _update_listening(self):
        """Log whether the mic is really hearing sound (not just connected)."""
        if self.store.pauses.since is not None:
            return
        level = self.det.live_level()
        now = time.time()
        if level is not None and level > SILENT_DB:
            if not self.listen.open:
                self.listen.start(now)
            elif now - self.listen.spans[-1][1] >= 30:
                self.listen.touch(now)
        else:
            self.listen.stop(now)

    def set_paused(self, paused):
        """Pause or resume recording. Barks from before the pause are kept."""
        now = time.time()
        pauses = self.store.pauses
        if paused == (pauses.since is not None):
            return
        if paused:
            pauses.start(now)
            if not self.det.test:
                self.det.flush()        # save a bark that was still in progress
                self.det.reset()        # and forget the audio held in memory
            self.listen.stop(now)       # paused time is not quiet time
            log("recording PAUSED from the web page")
        else:
            was = pauses.since
            pauses.stop(now)
            if not self.det.test:
                self.det.reset()
            log(f"recording resumed from the web page (paused for {(now - was) / 60:.0f} min)")
        self.store.version += 1         # the averages can change, so everything refreshes

    def quiet_since(self):
        """Start of the current quiet stretch, or None if the mic isn't listening."""
        if not self.listen.open:
            return None
        now = time.time()
        start = self.listen.merged(now)[-1][0]
        times = self.store.all_bark_times()
        i = bisect_right(times, now)
        if i and times[i - 1] >= start:
            start = times[i - 1]
        return datetime.fromtimestamp(start, TZ).isoformat(timespec="seconds")

    def records(self):
        """High scores: busiest minute/hour/day and the longest quiet stretch."""
        st = self.store
        now = time.time()
        times = st.all_bark_times()
        key = (st.version, self.listen.version)
        if self._quiet_cache[0] != key:
            spans = self.listen.merged(now)
            closed = spans[:-1] if self.listen.open else spans
            best = None
            for a, b in closed:
                for g in quiet_in_span(times, a, b):
                    if best is None or g[1] - g[0] > best[1] - best[0]:
                        best = g
            minute = busiest(times, 60)
            hour = busiest(times, 3600)
            self._quiet_cache = (key, (best, minute, hour))
        best, minute, hour = self._quiet_cache[1]

        # the stretch going on right now (only while the mic is listening)
        current = None
        if self.listen.open:
            spans = self.listen.merged(now)
            gaps = quiet_in_span(times, spans[-1][0], now)
            # earlier gaps in the open span are finished stretches
            for g in gaps[:-1]:
                if best is None or g[1] - g[0] > best[1] - best[0]:
                    best = g
            g = gaps[-1]
            current = (g[0], now, g[2], "now")
        finished_best = best     # longest stretch that has ended (what "now" has to beat)
        if current is not None and (best is None or current[1] - current[0] > best[1] - best[0]):
            best = current

        iso = lambda t: datetime.fromtimestamp(t, TZ).isoformat(timespec="seconds")
        day = None
        if st.counts:
            d, v = max(sorted(st.counts.items()), key=lambda kv: kv[1])   # earliest wins a tie
            if v > 0:
                day = {"value": v, "date": d}
        win = lambda r: None if r is None else {"value": r["value"], "start": iso(r["start"]),
                                                "end": iso(r["end"])}
        quiet = None
        if best is not None:
            quiet = {"seconds": round(best[1] - best[0]), "start": iso(best[0]), "end": iso(best[1]),
                     "start_kind": best[2], "end_kind": best[3], "ongoing": best is current}
        first = self.listen.first()
        return {
            "minute": win(minute),
            "hour": win(hour),
            "day": day,
            "quiet": quiet,
            "current_quiet": None if current is None else {
                "since": iso(current[0]), "since_kind": current[2],
                "seconds": round(now - current[0])},
            "quiet_tracking_since": None if first is None else iso(first),
            "quiet_previous": None if finished_best is None
            else round(finished_best[1] - finished_best[0]),
        }

    # ------------------------------------------------------------ public page data
    def _public_extras(self, now):
        """Today's busiest minute/hour, the records as they stood before today,
        and how many barks there were in the last minute or two."""
        st = self.store
        times = st.all_bark_times()
        today = today_str()
        midnight = datetime.combine(date.fromisoformat(today), datetime.min.time(), TZ).timestamp()
        i0 = bisect_left(times, midnight)
        i1 = bisect_right(times, now)
        today_times = times[i0:i1]
        key = (st.version, today)
        if self._prev_cache[0] != key:
            before = times[:i0]
            m, h = busiest(before, 60), busiest(before, 3600)
            days = [v for d, v in st.counts.items() if d < today and v > 0]
            self._prev_cache = (key, {
                "minute": None if m is None else m["value"],
                "hour": None if h is None else h["value"],
                "day": max(days) if days else None,
            })
        bm, bh = busiest(today_times, 60), busiest(today_times, 3600)
        iso = lambda t: datetime.fromtimestamp(t, TZ).isoformat(timespec="seconds")

        # all three count records (minute, hour, day) beaten today: when the last of them fell
        prev = self._prev_cache[1]
        triple = None
        if None not in (prev["minute"], prev["hour"], prev["day"]) and len(today_times) > prev["day"]:
            t_min = first_over(today_times, 60, prev["minute"])
            t_hour = first_over(today_times, 3600, prev["hour"])
            t_day = today_times[prev["day"]]   # the bark that beat the old day record
            if t_min is not None and t_hour is not None:
                triple = {"at": iso(max(t_min, t_hour, t_day)),
                          "minute": bm["value"], "hour": bh["value"], "day": len(today_times),
                          "was": dict(prev)}

        win = current_hour_window(times, now)
        hour_window = None if win is None else {
            "start": iso(win[0]), "end": iso(win[0] + 3600), "count": win[1]}
        return {
            "triple": triple,
            "hour_window": hour_window,
            "today_best": {"minute": 0 if bm is None else bm["value"],
                           "hour": 0 if bh is None else bh["value"]},
            "previous": self._prev_cache[1],
            "recent": {"minute": i1 - bisect_right(times, now - 60),
                       "two_min": i1 - bisect_right(times, now - 120)},
            "latest_bark": iso(times[i1 - 1]) if i1 else None,
        }
    def _public_mic(self):
        """Mic state for the public page: listening, silent or offline. No addresses or levels."""
        if self.current is None or self.det.test:
            last = None if self.last_audio is None else \
                datetime.fromtimestamp(self.last_audio, TZ).isoformat(timespec="seconds")
            return {"state": "offline", "since": None, "last_heard": last}
        if self.store.pauses.since is not None:
            return {"state": "paused", "last_heard": None,
                    "since": datetime.fromtimestamp(self.store.pauses.since, TZ).isoformat(timespec="seconds")}
        level = self.det.live_level()
        state = "silent" if level is not None and level <= SILENT_DB else "listening"
        return {"state": state, "since": self.connected_since.isoformat(timespec="seconds"),
                "last_heard": None}

    def public_key(self):
        """Changes whenever the public data would change."""
        return (self.store.version, self.listen.version, self._public_mic()["state"], today_str())

    def public_snapshot(self):
        """Everything the public page shows. Nothing here can change anything."""
        st = self.store
        today = today_str()
        barks, howls = st.totals(today)
        avg, avg_days = st.avg7()
        avg_all, avg_all_days = st.avg_all()
        last = st.last_bark()
        return {
            "generated": now_local().isoformat(timespec="seconds"),
            "tz": TZ.key,
            "today_date": today,
            "today": barks,
            "howls_today": howls,
            "last_bark": None if last is None else last["ts"].isoformat(timespec="seconds"),
            "avg7": None if avg is None else round(avg, 1),
            "avg7_days": avg_days,
            "avg_all": None if avg_all is None else round(avg_all, 1),
            "avg_all_days": avg_all_days,
            "all_time": {"barks": sum(st.counts.values()), "since": st.first_day()},
            "quiet_since": self.quiet_since(),
            "mic": self._public_mic(),
            "days": st.days(30),
            "heatmap": st.heatmap(28),
            "records": self.records(),
            "history": self.history(),
            **self._public_extras(time.time()),
        }

    def history(self):
        """The public page's History section. Rebuilt at most once a minute, or when data changes."""
        now = time.time()
        key = (self.store.version, self.listen.version, today_str(), int(now // 60))
        if self._history_cache[0] != key:
            self._history_cache = (key, history(self.store, self.listen, now))
        return self._history_cache[1]

    async def housekeeping(self):
        while True:
            try:
                self.smoke.cleanup(self.settings.get("clip_days"))
                n = self.store.cleanup(self.settings.get("clip_days"))
                if n:
                    log(f"deleted clips from {n} day(s) older than {int(self.settings.get('clip_days'))} days")
            except OSError as e:
                log(f"cleanup problem: {e}")
            await asyncio.sleep(3600)

    # ------------------------------------------------------------ smoke alarms
    async def smoke_clock(self):
        """Notices when an alarm has stopped, even if the mic went offline during it."""
        while True:
            await asyncio.sleep(2)
            try:
                self.smoke.tick(time.time())
            except Exception:
                log("ERROR in the smoke alarm clock:\n" + traceback.format_exc())

    def _tell_ha(self, payload):
        """Tell Home Assistant the moment an alarm starts or stops (if data/ha_webhook.txt exists)."""
        self.ha_news = payload
        if self.ha_task is None or self.ha_task.done():
            self.ha_task = asyncio.get_running_loop().create_task(self._send_ha())

    async def _send_ha(self):
        try:
            with open(os.path.join(DATA_DIR, "ha_webhook.txt")) as f:
                url = f.read().strip()
        except OSError:
            return
        if not url:
            return
        fails = 0
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
            while self.ha_news is not None:
                news = self.ha_news
                try:
                    async with session.post(url, json=news) as r:
                        r.raise_for_status()
                    fails = 0
                    if self.ha_news is news:      # nothing newer arrived while sending
                        self.ha_news = None
                except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                    fails += 1
                    # the address is a password of sorts, so it stays out of the log
                    log(f"couldn't tell Home Assistant about the alarm (try {fails}): {type(e).__name__}")
                    if fails >= 20:
                        self.ha_news = None
                        return
                    await asyncio.sleep(min(30, 2 ** fails))

    async def api_smoke(self, request):
        return web.json_response(self.smoke.full())

    async def api_smoke_update(self, request):
        body = await self._json_body(request)
        try:
            return web.json_response(self.smoke.update(
                body.get("id"), tag=body.get("tag"), status=body.get("status"), set_tag="tag" in body))
        except KeyError:
            raise web.HTTPNotFound(text="no such alarm")
        except ValueError as e:
            raise web.HTTPBadRequest(text=str(e))

    async def smoke_clip(self, request):
        name = request.match_info["name"]
        path = os.path.join(self.smoke.clip_dir, name)
        if not smoke.CLIP_RE.match(name) or not os.path.exists(path):
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Content-Type": "audio/wav"})

    # ------------------------------------------------------------ web page + API
    def web_app(self):
        app = web.Application()
        app.add_routes([
            web.get("/", self.page),
            web.get("/api/status", self.api_status),
            web.get("/api/days", self.api_days),
            web.get("/api/day", self.api_day),
            web.get("/api/heatmap", self.api_heatmap),
            web.get("/api/settings", self.api_settings),
            web.post("/api/settings", self.api_settings_update),
            web.post("/api/settings/reset", self.api_settings_reset),
            web.post("/api/label", self.api_label),
            web.post("/api/flag", self.api_flag),
            web.post("/api/confirm_day", self.api_confirm_day),
            web.post("/api/clear_day", self.api_clear_day),
            web.get("/api/model", self.api_model),
            web.get("/api/records", self.api_records),
            web.get("/api/stats", self.api_stats),
            web.post("/api/pause", self.api_pause),
            web.post("/api/model/train", self.api_model_train),
            web.get("/api/smoke", self.api_smoke),
            web.post("/api/smoke", self.api_smoke_update),
            web.get("/smoke_clips/{name}", self.smoke_clip),
            web.get("/clips/{day}/{name}", self.clip),
            web.get("/export/events.csv", self.export_events),
            web.get("/export/daily.csv", self.export_daily),
            web.get("/export/near_misses.csv", self.export_near),
            web.get("/export/clips.zip", self.export_clips),
        ])
        return app

    @staticmethod
    async def _json_body(request):
        # JSON body required: browsers won't send this cross-site without a CORS
        # preflight, which this server never approves
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        try:
            body = await request.json()
        except ValueError:
            raise web.HTTPBadRequest(text="invalid JSON")
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text="expected a JSON object")
        return body

    @staticmethod
    def _int(request, key, default):
        try:
            return int(request.query.get(key, default))
        except ValueError:
            raise web.HTTPBadRequest(text=f"{key} must be a whole number")

    @staticmethod
    def _date(value):
        day = str(value or "")
        try:
            date.fromisoformat(day)
        except ValueError:
            raise web.HTTPBadRequest(text="date must be YYYY-MM-DD")
        return day

    async def page(self, request):
        resp = web.FileResponse(os.path.join(WEB_DIR, "index.html"))
        resp.headers["Cache-Control"] = "no-cache"
        return resp

    async def clip(self, request):
        day, name = request.match_info["day"], request.match_info["name"]
        if not CLIP_DAY_RE.match(day) or not CLIP_NAME_RE.match(name):
            raise web.HTTPNotFound()
        path = os.path.join(self.store.clip_dir, day, name)
        if not os.path.exists(path):
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Content-Type": "audio/wav"})

    async def api_status(self, request):
        st = self.store
        connected = self.current is not None
        avg, avg_days = st.avg7()
        today = today_str()
        barks, howls = st.totals(today)
        day_items = st.events_on(today) + st.near_on(today)
        last_bark = st.last_bark()
        audio_age = None if self.last_audio is None else round(time.time() - self.last_audio, 1)
        live = self.det.live_level() if connected else None
        return web.json_response({
            "now": now_local().isoformat(timespec="seconds"),
            "tz": TZ.key,
            "today_date": today,
            "today": barks,
            "today_events": sum(1 for e in st.events_on(today, "bark") if st.labels.get(e["id"]) != "no"),
            "howls_today": howls,
            "near_misses_today": len(st.near_on(today)),
            "unreviewed_today": sum(1 for i in day_items if i["type"] != "howl" and i["id"] not in st.labels),
            "avg7": None if avg is None else round(avg, 1),
            "avg7_days": avg_days,
            "last_bark": None if last_bark is None else last_bark["ts"].isoformat(timespec="seconds"),
            "change_key": str(st.version),
            "smoke_key": self.smoke.version,
            "smoke": self.smoke.live(),
            "personal_model_active": self.det.personal_active(),
            "quiet_since": self.quiet_since(),
            "paused_since": self._paused_since(),
            "mic": {
                "connected": connected,
                "peer": self.peer,
                "test": connected and self.det.test,
                "since": None if self.connected_since is None
                else self.connected_since.isoformat(timespec="seconds"),
                "last_audio_age_s": audio_age,
                "level_db": None if live is None else round(live, 1),
                "background_db": round(self.det.floor_db, 1)
                if connected and self.det.floor_db is not None else None,
                "bark_score": round(self.det.bark_now, 2) if connected else None,
                "howl_score": round(self.det.howl_now, 2) if connected else None,
            },
        })

    async def api_days(self, request):
        n = max(1, min(366, self._int(request, "n", 30)))
        return web.json_response(self.store.days(n))

    async def api_day(self, request):
        day = request.query.get("date") or today_str()
        self._date(day)
        st = self.store
        barks, howls = st.totals(day)
        return web.json_response({
            "date": day,
            "total": barks,
            "howls": howls,
            "hours": st.hourly(day),
            "events": [self._item(e) for e in reversed(st.events_on(day))],
            "near_misses": [self._item(n) for n in reversed(st.near_on(day))],
        })

    async def api_heatmap(self, request):
        n = max(1, min(90, self._int(request, "days", 28)))
        return web.json_response(self.store.heatmap(n))

    def _settings_json(self):
        s = self.settings
        return {
            "effective": s.effective(),
            "defaults": s.defaults,
            "changed": sorted(s.overrides),
            "limits": {k: {"min": spec[3], "max": spec[4]} for k, spec in SETTING_SPECS.items()},
        }

    async def api_settings(self, request):
        return web.json_response(self._settings_json())

    async def api_settings_update(self, request):
        body = await self._json_body(request)
        try:
            self.settings.update(body)
        except ValueError as e:
            raise web.HTTPBadRequest(text=str(e))
        log(f"settings changed from the web page: {self.settings.overrides or 'all defaults'}")
        return web.json_response(self._settings_json())

    async def api_settings_reset(self, request):
        await self._json_body(request)
        self.settings.reset()
        log("settings reset to compose.yaml defaults from the web page")
        return web.json_response(self._settings_json())

    async def api_label(self, request):
        body = await self._json_body(request)
        label = body.get("label")
        if label not in ("yes", "no", None):
            raise web.HTTPBadRequest(text="label must be yes, no or null")
        try:
            item = self.store.set_label(body.get("id"), label)
        except KeyError:
            raise web.HTTPNotFound(text="no such event")
        return web.json_response(self._item(item))

    async def api_flag(self, request):
        """Older "Not a bark" toggle, kept for compatibility."""
        body = await self._json_body(request)
        try:
            item = self.store.set_label(body.get("id"), "no" if body.get("flagged") else None)
        except KeyError:
            raise web.HTTPNotFound(text="no such event")
        return web.json_response(self._item(item))

    async def api_confirm_day(self, request):
        body = await self._json_body(request)
        day = self._date(body.get("date"))
        n = self.store.confirm_day(day)
        return web.json_response({"date": day, "confirmed": n})

    async def api_clear_day(self, request):
        body = await self._json_body(request)
        day = self._date(body.get("date"))
        n_events, n_near = self.store.clear_day(day)
        start = datetime.combine(date.fromisoformat(day), datetime.min.time(), TZ)
        self.listen.cut(start.timestamp(), (start + timedelta(days=1)).timestamp(), time.time())
        log(f"cleared {day} from the web page ({n_events} events, {n_near} near misses removed)")
        return web.json_response({"date": day, "events_removed": n_events, "near_misses_removed": n_near})

    async def api_pause(self, request):
        body = await self._json_body(request)
        if not isinstance(body.get("paused"), bool):
            raise web.HTTPBadRequest(text="paused must be true or false")
        try:
            self.set_paused(body["paused"])
        except OSError as e:
            log(f"could not save the pause: {e}")
            raise web.HTTPInternalServerError(text="couldn't save the pause, so nothing changed")
        return web.json_response({"paused_since": self._paused_since()})

    def _paused_since(self):
        since = self.store.pauses.since
        return None if since is None else datetime.fromtimestamp(since, TZ).isoformat(timespec="seconds")

    async def api_stats(self, request):
        now = time.time()
        key = (self.store.version, self.listen.version, today_str(), int(now // 60))
        if self._stats_cache[0] != key:
            self._stats_cache = (key, json.dumps(full_stats(
                self.store, self.listen, now, self.history(), self.records())))
        return web.Response(text=self._stats_cache[1], content_type="application/json")

    async def api_records(self, request):
        return web.json_response(self.records())

    def _model_json(self):
        yes, no = self.store.label_counts()
        meta = self.model.meta or {}
        return {
            "trained": self.model.trained,
            "in_use": self.det.personal_active(),
            "training": self.training,
            "labels": {"bark": yes, "not_bark": no},
            "min_per_class": MIN_PER_CLASS,
            "can_train": yes >= MIN_PER_CLASS and no >= MIN_PER_CLASS,
            "meta": meta,
            "new_labels_since_training": max(0, yes + no - meta.get("n_bark", 0) - meta.get("n_not_bark", 0)),
        }

    async def api_model(self, request):
        return web.json_response(self._model_json())

    async def api_model_train(self, request):
        await self._json_body(request)
        if self.training:
            raise web.HTTPConflict(text="already training")
        X, y = self.store.training_set()
        yes = 0 if y is None else int(y.sum())
        no = 0 if y is None else int(len(y) - y.sum())
        if yes < MIN_PER_CLASS or no < MIN_PER_CLASS:
            raise web.HTTPBadRequest(
                text=f"need at least {MIN_PER_CLASS} of each label (have {yes} bark, {no} not a bark)")
        self.training = True
        try:
            params, metrics = await asyncio.get_running_loop().run_in_executor(
                None, PersonalModel.train, X, y)
            meta = {"trained_at": now_local().isoformat(timespec="seconds"),
                    "n_bark": yes, "n_not_bark": no, **{k: round(v, 3) for k, v in metrics.items()}}
            self.model.save(params, meta)
            self.preview = {}
        finally:
            self.training = False
        log(f"personal model trained on {yes} barks / {no} not-barks: "
            f"accuracy {metrics['accuracy']:.0%}, barks caught {metrics['barks_caught']:.0%}, "
            f"false alarms {metrics['false_alarms']:.0%}")
        self.store.version += 1
        return web.json_response(self._model_json())

    def _csv_response(self, rows, header, name):
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(header)
        w.writerows(rows)
        return web.Response(text=out.getvalue(), content_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="{name}-{today_str()}.csv"'})

    async def export_events(self, request):
        st = self.store
        rows = [st._row(e) + [st.labels.get(e["id"], "")] for e in st.events]
        return self._csv_response(rows, EVENT_FIELDS + ["label"], "bark-events")

    async def export_daily(self, request):
        first = self.store.first_day()
        rows = [[d["date"], d["barks"], d["howls"]] for d in self.store.days(366)
                if first and d["date"] >= first]
        return self._csv_response(rows, ["date", "barks", "howls"], "bark-daily")

    async def export_near(self, request):
        st = self.store
        rows = [st._row(n) + [st.labels.get(n["id"], "")] for n in st.near]
        return self._csv_response(rows, NEAR_FIELDS + ["label"], "bark-near-misses")

    async def export_clips(self, request):
        """Every clip for one day (?date=YYYY-MM-DD, default today) as a zip, plus clips.csv
        saying how each one was counted, so the detection can be replayed and compared."""
        day = self._date(request.query.get("date") or today_str())
        st = self.store
        items = sorted(st.events_on(day) + st.near_on(day), key=lambda i: i["ts"])
        rows, files = [], []
        for i in items:
            name = safe_name(i["id"]) + ".wav"
            has = st.has_clip(i)
            if has:
                files.append((st.clip_path(i), name))
            times = "" if i.get("bark_times") is None else " ".join(f"{t:.2f}" for t in i["bark_times"])
            rows.append([name if has else "", i["id"], i["type"], i.get("count", ""), i["onsets"],
                         i["score"], "" if i["model_p"] is None else i["model_p"], i["level"],
                         i["duration"], st.labels.get(i["id"], ""), st.counted(i), times])
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["file", "id", "type", "count", "onsets", "score", "model_p", "level_db",
                    "duration_s", "label", "counted", "bark_times"])
        w.writerows(rows)

        def build():   # reading the clips happens off the audio loop
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
                z.writestr("clips.csv", out.getvalue())
                for path, name in files:
                    try:
                        z.write(path, name)
                    except OSError:
                        pass   # deleted by cleanup in the meantime
            return buf.getvalue()

        body = await asyncio.to_thread(build)
        return web.Response(body=body, content_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="bark-clips-{day}.zip"'})

    async def run(self):
        srv = await asyncio.start_server(self.handle, "0.0.0.0", PORT)
        runner = web.AppRunner(self.web_app(), access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", WEB_PORT).start()
        self.tasks.append(asyncio.create_task(self.housekeeping()))
        self.tasks.append(asyncio.create_task(self.public.run()))
        self.tasks.append(asyncio.create_task(self.smoke_clock()))
        eff = self.settings.effective()
        changed = f"  (changed on the web page: {', '.join(sorted(self.settings.overrides))})" \
            if self.settings.overrides else ""
        log(f"bark counter listening on port {PORT}, web page on port {WEB_PORT}  "
            f"today so far: {self.store.today()}")
        log("settings: " + ", ".join(f"{k}={v}" for k, v in eff.items()) + changed)
        log(self.public.describe())
        log(f"smoke alarm detector on: {self.smoke.live()['total']} alarm(s) logged so far")
        if self.store.pauses.since is not None:
            log(f"recording is still PAUSED (since {self._paused_since()}) - press Resume on the web page")
        if self.model.trained:
            m = self.model.meta
            log(f"personal model loaded (trained {m.get('trained_at')}, accuracy {m.get('accuracy')}), "
                f"{'IN USE' if self.det.personal_active() else 'not in use'}")
        async with srv:
            await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(Server().run())
