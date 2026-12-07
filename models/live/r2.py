"""Upload the live surge page and its data to a Cloudflare R2 bucket (S3 API, signed by curl: nothing to install).

Settings in ~/.config/relampago/ (written by `bash models/live/live.sh setup-r2`, readable by you only):
  r2.env   R2_ACCOUNT_ID, R2_BUCKET, R2_PUBLIC_URL (the bucket's public r2.dev address)
  r2.curl  curl options with the API token's access key and secret (passed to curl with -K, so the secret never
           appears on a command line, where other users of the machine could see it)
Testing without Cloudflare: R2_DRYRUN=<folder> writes the files there instead.
Run: python -E -P models/live/r2.py test | page
"""
import os
import subprocess
import sys
from pathlib import Path

CONF = Path(os.environ.get('RELAMPAGO_R2_CONF', '~/.config/relampago')).expanduser()
ENV, CURL = CONF / 'r2.env', CONF / 'r2.curl'
PAGE = Path(__file__).resolve().parents[2] / 'storm_viewer' / 'live_site' / 'index.html'


def settings():
    """dict of r2.env, or None when not set up"""
    if os.environ.get('R2_DRYRUN'):
        return {'R2_PUBLIC_URL': 'file://' + os.environ['R2_DRYRUN']}
    if not (ENV.exists() and CURL.exists()):
        return None
    s = {}
    for line in ENV.read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            k, v = line.split('=', 1); s[k.strip()] = v.strip().strip('"\'')
    return s if all(s.get(k) for k in ('R2_ACCOUNT_ID', 'R2_BUCKET', 'R2_PUBLIC_URL')) else None


def put(key, data, ctype, cache='no-cache, max-age=0'):
    if os.environ.get('R2_DRYRUN'):
        p = Path(os.environ['R2_DRYRUN']) / key; p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + '.tmp'); tmp.write_bytes(data); os.replace(tmp, p); return
    s = settings()
    if s is None:
        raise RuntimeError(f'R2 is not set up ({ENV} / {CURL} missing): run bash models/live/live.sh setup-r2')
    url = f"https://{s['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com/{s['R2_BUCKET']}/{key}"
    r = subprocess.run(['curl', '-sS', '--fail-with-body', '--max-time', '40', '-K', str(CURL), '-X', 'PUT',
                        '-H', f'Content-Type: {ctype}', '-H', f'Cache-Control: {cache}', '--data-binary', '@-', url],
                       input=data, capture_output=True, timeout=60)
    if r.returncode:
        raise RuntimeError(f'upload of {key} failed (curl {r.returncode}): '
                           + (r.stdout.decode(errors='replace') + r.stderr.decode(errors='replace'))[:300])


def put_page():
    put('index.html', PAGE.read_bytes(), 'text/html; charset=utf-8', cache='no-cache, max-age=0')


def public_url():
    s = settings()
    return None if s is None else s['R2_PUBLIC_URL'].rstrip('/') + '/'


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'test'
    if settings() is None:
        sys.exit(f'R2 is not set up: run bash models/live/live.sh setup-r2')
    if cmd == 'page':
        put_page(); print('page uploaded:', public_url() + 'index.html')
    elif cmd == 'test':
        try:
            put('connection-test.txt', b'ok\n', 'text/plain'); print('upload ok')
        except RuntimeError as e:
            sys.exit(f'{e}\nCheck the account ID, the bucket name and the API token (Object Read & Write on this bucket); '
                     f're-enter them with: bash ~/models/live/live.sh setup-r2')
        url = public_url() + 'connection-test.txt'
        # read back with curl: Cloudflare answers 403 to Python's default client, not to browsers or curl
        r = subprocess.run(['curl', '-s', '-o', '/dev/null', '-w', '%{http_code}', '--max-time', '20', url], capture_output=True, text=True)
        if r.stdout.strip() == '200':
            print('public read ok:', url)
        else:
            print(f'upload worked but the public address answered {r.stdout.strip() or r.stderr.strip()[:200]}. Check that the '
                  f'bucket\'s r2.dev public access is on and that R2_PUBLIC_URL is its address: {url}')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
