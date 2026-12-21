// Chromium renders only the document fetched by the public HTTPS policy.
// No executable page code, service workers, third-party resources or other requests.
import fs from "node:fs";
export default async ({ page }) => {
  await page.context().route("**/*", async route => {
    const req = route.request();
    const {url, html} = JSON.parse(fs.readFileSync(process.env.PUBLIC_DOCUMENT, "utf8"));
    if (req.resourceType() !== "document" || req.url() !== url || req.frame() !== page.mainFrame()) {
      return route.abort();
    }
    return route.fulfill({
      contentType: "text/html; charset=utf-8", body: html,
      headers: {"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'"}
    });
  });
};
