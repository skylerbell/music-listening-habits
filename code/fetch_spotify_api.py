"""Fetch (1) liked-song dates from GET /me/tracks and (2) track lengths from GET /tracks/{id}.
Writes data/api/saved_tracks.json and data/api/track_durations.json (resumable)."""
import json, glob, os, sys, time, urllib.request, urllib.parse, urllib.error
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "api")
TOK = os.path.expanduser("~/.cache/skipproj/token.json")   # from spotify_auth.py; kept outside the project folder
PK = os.path.expanduser("~/.cache/skipproj/pkce.json")

def token():
    t = json.load(open(TOK))
    if time.time() - t["obtained"] > t["expires_in"] - 120:
        cid = json.load(open(PK))["cid"]
        data = urllib.parse.urlencode({"grant_type": "refresh_token", "refresh_token": t["refresh_token"], "client_id": cid}).encode()
        n = json.load(urllib.request.urlopen(urllib.request.Request("https://accounts.spotify.com/api/token", data=data,
              headers={"Content-Type": "application/x-www-form-urlencoded"})))
        t.update(n); t["obtained"] = time.time(); json.dump(t, open(TOK, "w"))
    return t["access_token"]

def get(url):
    while True:
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token()})
            return json.load(urllib.request.urlopen(req, timeout=30))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = int(e.headers.get("Retry-After", "30")) + 1; print("429, sleeping", wait, flush=True); time.sleep(wait)
            elif e.code == 404: return None
            elif e.code >= 500: time.sleep(5)
            else: raise
        except Exception as e:
            print("net error", e, flush=True); time.sleep(5)

# 1) liked songs with dates
sp = os.path.join(OUT, "saved_tracks.json")
if not os.path.exists(sp):
    saved, url = [], "https://api.spotify.com/v1/me/tracks?limit=50"
    while url:
        d = get(url)
        saved += [{"uri": i["track"]["uri"], "added_at": i["added_at"], "name": i["track"]["name"],
                   "duration_ms": i["track"]["duration_ms"]} for i in d["items"]]
        url = d["next"]; time.sleep(0.2)
    json.dump(saved, open(sp, "w")); print("saved tracks:", len(saved), flush=True)
saved = json.load(open(sp))

# 2) track lengths for every track in the extended history (tracks with no finished play first)
dp = os.path.join(OUT, "track_durations.json")
dur = json.load(open(dp)) if os.path.exists(dp) else {}
for s in saved: dur.setdefault(s["uri"], s["duration_ms"])
plays = []
for f in glob.glob(os.path.join(ROOT, "Spotify Extended Streaming History", "Streaming_History_Audio_*.json")):
    plays += [r for r in json.load(open(f)) if r.get("spotify_track_uri")]
finished = {r["spotify_track_uri"] for r in plays if r["reason_end"] == "trackdone"}
uris = sorted({r["spotify_track_uri"] for r in plays}, key=lambda u: u in finished)
pp = os.path.join(OUT, "priority_uris.json")   # tracks whose length actually affects labels
if os.path.exists(pp): uris = json.load(open(pp))
todo = [u for u in uris if u not in dur]
print("tracks to look up:", len(todo), flush=True)
# runs in time-boxed chunks (BUDGET seconds per run); rerun until "done"
from concurrent.futures import ThreadPoolExecutor
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
t0 = time.time()
def one(u):
    time.sleep(0.3); d = get("https://api.spotify.com/v1/tracks/" + u.split(":")[-1]); return u, (d["duration_ms"] if d else None)
with ThreadPoolExecutor(1) as ex:
    for i in range(0, len(todo), 40):
        if time.time() - t0 > BUDGET: break
        for u, v in ex.map(one, todo[i:i+40]): dur[u] = v
        json.dump(dur, open(dp, "w"))
json.dump(dur, open(dp, "w")); print("have", len(dur), "remaining", len([u for u in uris if u not in dur]), flush=True)
