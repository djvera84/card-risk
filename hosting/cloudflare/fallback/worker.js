// Fallback page for simulator.danieljvera.com. It is NOT deployed in normal operation: the address
// goes to the server on AWS (see ../README.md). Deploy this only if that server is down for a while.
//
// The page shows the copy of the dashboard on Streamlit Community Cloud in a full-page frame, so
// visitors stay on this address. Streamlit's free hosting has no custom domains. Its outer page
// collapses when it is framed, so this page frames the app itself, which Streamlit serves under
// /~/+/. That path is not documented, so every visit first asks the app's health endpoint whether
// it is up. If it is not (the app is asleep, or the path has changed), the visitor is redirected
// to the supported embed address instead, which always works.
//
//   cd hosting/cloudflare/fallback && wrangler deploy     # take the address over
//   cd hosting/cloudflare/fallback && wrangler delete     # give it back to the server

const APP = "https://credit-policy-simulator.streamlit.app";
const FRAME_URL = `${APP}/~/+/?embed=true`;
const HEALTH_URL = `${APP}/~/+/_stcore/health`;
const FALLBACK_URL = `${APP}/?embed=true`;

const PAGE = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Credit policy simulator | Daniel Joseph Vera</title>
<meta name="description" content="Set a credit policy and see its NPV across simulated economies. A demo by Daniel Joseph Vera.">
<style>
  html, body { margin: 0; height: 100%; background: #ffffff; }
  iframe { display: block; width: 100%; height: 100%; border: 0; }
</style>
</head>
<body>
<iframe src="${FRAME_URL}" title="Credit policy simulator" allow="fullscreen"></iframe>
</body>
</html>
`;

const HEADERS = {
  "content-type": "text/html; charset=utf-8",
  "cache-control": "no-store",
  // This page may only frame the dashboard, and loads nothing else.
  "content-security-policy": `default-src 'none'; style-src 'unsafe-inline'; frame-src ${APP}`,
  "x-content-type-options": "nosniff",
  "referrer-policy": "strict-origin-when-cross-origin",
};

async function appIsUp() {
  try {
    const response = await fetch(HEALTH_URL, { redirect: "manual", signal: AbortSignal.timeout(4000) });
    return response.status === 200 && (await response.text()).trim() === "ok";
  } catch {
    return false;
  }
}

export default {
  async fetch(request) {
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method not allowed", { status: 405, headers: { allow: "GET, HEAD" } });
    }
    if (!(await appIsUp())) {
      return Response.redirect(FALLBACK_URL, 302);
    }
    return new Response(request.method === "HEAD" ? null : PAGE, { headers: HEADERS });
  },
};
