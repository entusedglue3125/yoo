/** Helpers for attaching Electron's ephemeral per-launch client token to Brain HTTP/WS calls. */

export function getClientToken(): string {
  if (typeof window === "undefined") return "";
  return window.yooNotch?.clientToken || "";
}

export function authHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  const token = getClientToken();
  if (token && !headers.has("X-Yoo-Token")) {
    headers.set("X-Yoo-Token", token);
  }
  return headers;
}

export function authFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const headers = authHeaders(init?.headers);
  return fetch(input, { ...init, headers });
}

export function authWsUrl(url: string): string {
  const token = getClientToken();
  if (!token) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(token)}`;
}
