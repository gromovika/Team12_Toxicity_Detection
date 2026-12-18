"""Keep audio within the configured loopback server and forbid redirects."""
from urllib.parse import urlparse
import httpx

def send_audio(path,url):
    u = urlparse(url)
    if (u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost','::1')
        or u.username or u.password or u.path not in ('','/') or u.query or u.fragment or u.params):
        raise ValueError('Use local API URL only')
    mime = 'audio/ogg' if path.suffix.lower()=='.ogg' else 'audio/wav'
    with httpx.Client(timeout=120,trust_env=False,follow_redirects=False) as client, path.open('rb') as f:
        r = client.post(url.rstrip('/')+'/voice',files={'file':('sample'+path.suffix,f,mime)})
        r.raise_for_status()
        return r.json()
