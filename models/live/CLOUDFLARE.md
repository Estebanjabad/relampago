# Live surge page on Cloudflare R2

The runner (`live.sh start`) computes on the cluster. Every minute it uploads `live.json` to an R2 bucket, which also
holds the page (`index.html`). The page reloads the data every 30 s. One bucket with public access serves both, so the
page and its data share one address. Free tier: 10 GB stored and 1 million uploads a month; this uses about 1 MB and
45,000 uploads a month of storms.

## One-time setup (about 5 minutes)

1. **Cloudflare dashboard → R2 Object Storage.** The first time, Cloudflare asks you to turn R2 on and add a payment
   method, even for the free tier. Usage here stays inside it.
2. **Create bucket.** Name it, for example, `relampago-live`, with location Automatic.
3. **Bucket → Settings → Public access → R2.dev subdomain → Allow.** Copy the public bucket URL
   (`https://pub-….r2.dev`).
4. **R2 overview → Manage API tokens → Create API token:**
   - Permissions: **Object Read & Write**;
   - **Apply to specific buckets only**: the bucket from step 2;
   - Create it, then copy the **Access Key ID** and **Secret Access Key** (the secret is shown once).

   The **Account ID** is on the R2 overview page. It is also the first part of the S3 endpoint
   `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`.
5. **On the cluster:** `bash ~/models/live/live.sh setup-r2`, then paste the values. The secret is hidden as you type.
   The command:
   - saves the values in `~/.config/relampago/` (readable by you only, never in the repository);
   - uploads a test file and reads it back through the public URL;
   - uploads the page.

## Use

- `bash ~/models/live/live.sh start` runs the runner. Once it is warmed up (about 5 min), the page updates every
  minute. `status` prints the page address.
- `bash ~/models/live/live.sh stop` makes a last upload that marks the page as stopped. The page keeps showing the last
  run.
- `LIVE_NO_PUBLISH=1 bash ~/models/live/live.sh start` runs without updating the page.
- `bash ~/models/live/live.sh page` uploads the page again after changing it (`storm_viewer/parts/live.js` or
  `build_live_site.py`). `start` also uploads it.

## Notes

- The page's address ends in `/index.html`: r2.dev does not serve it at the bare address (that gives 404).
- Anyone with the address can see the page. Only the two files are public; the bucket cannot be listed.
- Cloudflare limits the speed of r2.dev addresses, which is fine for a handful of viewers. For more, connect a custom
  domain to the bucket (Bucket → Settings → Custom domains).
- To revoke access, delete the API token in Cloudflare, then run `setup-r2` again with a new one.
- Uploads use curl with `-K ~/.config/relampago/r2.curl`, so the secret never appears on a command line, where other
  users of the cluster could see it.
