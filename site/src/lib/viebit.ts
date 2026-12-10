// The Council's own video player (VieBit). The site never hosts or proxies
// video: it frames this player and links to it.
const VIEBIT_ORIGIN = "https://councilnyc.viebit.com";

// The address the player's own Embed button hands out. s = autoplay,
// d = download button, t = start second.
export function embedUrl(hash: string, startSec = 0, autoplay = false): string {
  const params = new URLSearchParams({ v: hash, s: String(autoplay), d: "false" });
  const start = Math.floor(startSec);
  if (start > 0) {
    params.set("t", String(start));
  }
  return `${VIEBIT_ORIGIN}/vod/?${params}`;
}

// The player's full page on the Council's site, opened at the same second.
export function watchUrl(hash: string, startSec = 0): string {
  const params = new URLSearchParams({ hash });
  const start = Math.floor(startSec);
  if (start > 0) {
    params.set("t", String(start));
  }
  return `${VIEBIT_ORIGIN}/watch?${params}`;
}
