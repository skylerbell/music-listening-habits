"""Step 1: raw Spotify extended streaming history -> one clean row per music play (data/plays.parquet).
No labels or features here, just cleaned facts about each play."""
import glob, json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "Spotify Extended Streaming History")
OUT = os.path.join(ROOT, "data")

# Spotify logs times in UTC. I live on Eastern time; these are the stretches I wasn't, from my flight history and
# Spotify's country field. Only the modeling year matters (hour and day are features only from Oct 30 2025 on).
# Each trip covers [arrival day, departure day); travel days count as Eastern.
TRIPS = [
    ("2025-12-20", "2026-01-05", "America/Chicago"),        # winter break at home (back east for Draper ~Jan 5)
    ("2026-03-19", "2026-03-23", "America/Chicago"),
    ("2026-05-21", "2026-05-26", "America/Chicago"),
    ("2026-06-18", "2026-06-23", "America/Chicago"),
    ("2026-07-08", "2026-07-12", "America/Chicago"),
    ("2026-07-30", "2026-08-02", "America/Chicago"),
    ("2026-08-08", "2026-08-11", "America/Denver"),
    ("2026-08-11", "2026-08-17", "America/Santo_Domingo"),  # UTC-4: same clock as Eastern in August
]   # Mexico, Jan 16-19 2026: left on Eastern time (UTC-5)

rows = []
for f in sorted(glob.glob(os.path.join(SRC, "Streaming_History_Audio_*.json"))):
    rows += json.load(open(f))
df = pd.DataFrame(rows)
n_raw = len(df)

# music only; drop private fields (IP address, country) and podcast/audiobook columns; remove exact duplicates
df = df[df.spotify_track_uri.notna()].copy()
n_music = len(df)
df = df.drop(columns=["ip_addr", "conn_country", "offline_timestamp", "episode_name", "episode_show_name",
                      "spotify_episode_uri", "audiobook_title", "audiobook_uri", "audiobook_chapter_uri",
                      "audiobook_chapter_title"])
df = df.drop_duplicates(subset=["ts", "spotify_track_uri", "ms_played"])
n_dedup = len(df)
df = df[df.ms_played > 0]                       # zero-length rows are logging artifacts, not plays
df = df.rename(columns={"spotify_track_uri": "track", "master_metadata_track_name": "track_name",
                        "master_metadata_album_artist_name": "artist", "master_metadata_album_album_name": "album"})

# timing: ts is when the play ENDED (UTC); start = end - ms_played
df["end_utc"] = pd.to_datetime(df.ts, utc=True)
df["start_utc"] = df.end_utc - pd.to_timedelta(df.ms_played, unit="ms")
df = df.sort_values("start_utc").reset_index(drop=True)
east = df.start_utc.dt.tz_convert("America/New_York")
day = east.dt.strftime("%Y-%m-%d")
local = east.dt.tz_localize(None).copy()
shifted = 0
for first, left, tz in TRIPS:
    m = (day >= first) & (day < left)
    local[m] = df.start_utc[m].dt.tz_convert(tz).dt.tz_localize(None)
    shifted += int(m.sum())
df["start_local"] = local
df["hour"] = df.start_local.dt.hour + df.start_local.dt.minute / 60
df["dow"] = df.start_local.dt.dayofweek                                          # 0 = Monday
df["gap_prev_s"] = (df.start_utc - df.end_utc.shift()).dt.total_seconds()      # time since the previous play ended

# track length T (ms): Spotify API value if fetched, else median of this track's finished plays (>30 s)
api = os.path.join(OUT, "api", "track_durations.json")
api_T = json.load(open(api)) if os.path.exists(api) else {}
fin = df[(df.reason_end == "trackdone") & (df.ms_played > 30000)].groupby("track").ms_played.median()
df["T_ms"] = df.track.map(lambda u: api_T.get(u)).astype(float)
df["T_source"] = np.where(df.T_ms.notna(), "api", "none")
miss = df.T_ms.isna()
df.loc[miss, "T_ms"] = df.loc[miss, "track"].map(fin)
df.loc[miss & df.T_ms.notna(), "T_source"] = "median_finished"

keep = ["start_utc", "start_local", "hour", "dow", "track", "track_name", "artist", "album", "ms_played", "T_ms",
        "T_source", "reason_start", "reason_end", "shuffle", "skipped", "gap_prev_s"]
df[keep].to_parquet(os.path.join(OUT, "plays.parquet"), index=False)

log = {"raw_audio_rows": n_raw, "music_rows": n_music, "after_dedup": n_dedup,
       "duplicates_removed": n_music - n_dedup, "zero_length_removed": n_dedup - len(df), "plays": len(df),
       "plays_moved_off_eastern": shifted, "T_source": df.T_source.value_counts().to_dict(),
       "first_play": str(df.start_local.min()), "last_play": str(df.start_local.max())}
json.dump(log, open(os.path.join(OUT, "build_log.json"), "w"), indent=1)
print(json.dumps(log, indent=1))
