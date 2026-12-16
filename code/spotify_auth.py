"""One-time Spotify login (PKCE, no client secret). Token is stored OUTSIDE the project folder.
  python3 spotify_auth.py link              -> prints a login URL; open it, click Agree
  python3 spotify_auth.py exchange '<URL>'  -> paste the http://127.0.0.1:8888/callback?code=... address
Codes are single-use and expire within minutes: exchange immediately."""
import base64, hashlib, json, os, re, secrets, sys, time, urllib.parse, urllib.request, urllib.error
CLIENT_ID = "38599a33a39e408da4570fd511f314dc"     # public client ID (not a secret under PKCE)
REDIRECT = "http://127.0.0.1:8888/callback"
DIR = os.path.expanduser("~/.cache/skipproj"); os.makedirs(DIR, exist_ok=True)
PK, TOK = os.path.join(DIR, "pkce.json"), os.path.join(DIR, "token.json")
if sys.argv[1] == "link":
    v = base64.urlsafe_b64encode(secrets.token_bytes(64)).rstrip(b"=").decode()
    c = base64.urlsafe_b64encode(hashlib.sha256(v.encode()).digest()).rstrip(b"=").decode()
    json.dump({"cid": CLIENT_ID, "verifier": v}, open(PK, "w"))
    print("https://accounts.spotify.com/authorize?" + urllib.parse.urlencode({"client_id": CLIENT_ID,
          "response_type": "code", "redirect_uri": REDIRECT, "code_challenge_method": "S256",
          "code_challenge": c, "scope": "user-library-read", "state": secrets.token_urlsafe(8)}))
else:
    code = re.search(r"code=([^&]+)", sys.argv[2]).group(1); p = json.load(open(PK))
    data = urllib.parse.urlencode({"grant_type": "authorization_code", "code": code, "redirect_uri": REDIRECT,
                                   "client_id": CLIENT_ID, "code_verifier": p["verifier"]}).encode()
    try:
        t = json.load(urllib.request.urlopen(urllib.request.Request("https://accounts.spotify.com/api/token",
                      data=data, headers={"Content-Type": "application/x-www-form-urlencoded"})))
    except urllib.error.HTTPError as e: sys.exit(e.read())
    t["obtained"] = time.time(); json.dump(t, open(TOK, "w")); print("logged in:", t["scope"])
