import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import cloudflare from "@astrojs/cloudflare";
import { defineConfig } from "astro/config";
import sitemap from "@astrojs/sitemap";

const site = "https://discourse.qqlab.io";
const projectDir = fileURLToPath(new URL(".", import.meta.url));
const meetingDataDir = path.join(projectDir, "src", "data", "meetings");
const r2DataPrefix = "data/meetings";
const redirectedBodyList = new URL("/meetings/new-york-city-council/", site).href;
// Match getRecentChapterRoutes() in src/lib/data.ts: newest meetings within a
// day window, bounded by a chapter budget so dist stays well under the asset
// ceiling.
const RECENT_WINDOW_DAYS = 90;
const RECENT_CHAPTER_BUDGET = 6000;
const DAY_MS = 24 * 60 * 60 * 1000;

// Newest meetings whose chapter pages + OG images are prerendered statically
// (mirrors getRecentChapterRoutes() in src/lib/data.ts).
const recentMeetings = readRecentMeetings();
const chapterManifest = readChapterManifest(new Set(recentMeetings.map((m) => m.meetingSlug)));
const chapterSitemapPages = chapterManifest.routes.map((route) =>
  new URL(route.pathname, site).href,
);

export default defineConfig({
  output: "static",
  adapter: cloudflare({
    imageService: "passthrough",
  }),
  site,
  integrations: [
    sitemap({
      customPages: chapterSitemapPages,
      filter(page) {
        const normalized = page.endsWith("/") ? page : `${page}/`;
        if (normalized === redirectedBodyList) {
          return false;
        }
        // Internal staging routes for the static-recent window; the canonical
        // chapter URLs are supplied via customPages instead.
        return !normalized.includes("/staging/");
      },
    }),
    staticRecentWindowIntegration(recentMeetings),
  ],
  vite: {
    plugins: [chapterManifestPlugin(chapterManifest), binaryBytesPlugin()],
  },
});

function readRecentMeetings() {
  if (!fs.existsSync(meetingDataDir)) {
    return [];
  }

  const meetings = fs
    .readdirSync(meetingDataDir)
    .filter((name) => name.endsWith(".json"))
    .map((name) => JSON.parse(fs.readFileSync(path.join(meetingDataDir, name), "utf8")))
    .sort((a, b) => b.date.localeCompare(a.date) || timeToMinutes(b.time) - timeToMinutes(a.time));

  const newest = meetings[0];
  if (!newest) {
    return [];
  }

  const cutoff = new Date(`${newest.date}T12:00:00`).getTime() - RECENT_WINDOW_DAYS * DAY_MS;
  const recent = [];
  let budget = RECENT_CHAPTER_BUDGET;

  for (const meeting of meetings) {
    const meetingTime = new Date(`${meeting.date}T12:00:00`).getTime();
    const chapterCount = (meeting.chapters ?? []).length;
    if (meetingTime < cutoff || chapterCount > budget) {
      break;
    }
    budget -= chapterCount;
    recent.push({ bodySlug: slugify(meeting.body), meetingSlug: meeting.slug });
  }

  return recent;
}

// Mirrors timeToMinutes() in src/lib/format.ts: minutes after midnight for a
// 12-hour time string ("1:00 PM"); unparseable times sort first.
function timeToMinutes(time) {
  const match = /^\s*(\d{1,2}):(\d{2})\s*([AP])\.?M\.?\s*$/i.exec(time ?? "");
  if (!match) {
    return -1;
  }
  const hours = (Number(match[1]) % 12) + (match[3].toUpperCase() === "P" ? 12 : 0);
  return hours * 60 + Number(match[2]);
}

// Cloudflare Pages caps _routes.json rules at 100 characters each and 100
// entries total, so long meeting slugs cannot appear in include/exclude rules.
const ROUTES_RULE_MAX_CHARS = 100;
const ROUTES_RULE_MAX_COUNT = 100;

// Relocates the /staging/* output for recent chapters to the canonical
// /meetings/.../chapter/... and /og/chapter/... URLs. No per-meeting
// _routes.json rules are written (they exceed Cloudflare's rule limits);
// instead the SSR middleware serves a prerendered asset via env.ASSETS when
// one exists, and only older chapters fall through to the SSR render. The
// hook also drops any Astro-generated exclude rule over the 100-character
// limit — the worker's own asset fallback still serves those prerendered
// pages — and caps the total rule count.
function staticRecentWindowIntegration(recent) {
  return {
    name: "static-recent-window",
    hooks: {
      "astro:build:done": async ({ dir, logger }) => {
        const distDir = fileURLToPath(dir);
        const prerenderDir = path.join(distDir, "staging");
        if (!fs.existsSync(prerenderDir)) {
          logger.warn("no staging output found; static-recent-window skipped");
          return;
        }

        let movedPages = 0;
        let movedImages = 0;
        for (const { bodySlug, meetingSlug } of recent) {
          movedPages += relocateDir(
            path.join(prerenderDir, "chapter", bodySlug, meetingSlug),
            path.join(distDir, "meetings", bodySlug, meetingSlug, "chapter"),
          );
          movedImages += relocateDir(
            path.join(prerenderDir, "og", "chapter", bodySlug, meetingSlug),
            path.join(distDir, "og", "chapter", bodySlug, meetingSlug),
          );
        }

        fs.rmSync(prerenderDir, { recursive: true, force: true });

        const routesPath = path.join(distDir, "_routes.json");
        if (fs.existsSync(routesPath)) {
          const routes = JSON.parse(fs.readFileSync(routesPath, "utf8"));
          const include = routes.include ?? [];
          // Keep Astro's "/staging/*" exclude: the relocated output no longer
          // exists there, so those internal URLs resolve to a static-asset 404
          // instead of ever reaching the SSR worker. Rules over the length
          // limit are dropped — the worker's asset fallback serves those
          // prerendered pages — and the combined rule count is capped.
          const exclude = (routes.exclude ?? []).filter(
            (rule) => rule.length <= ROUTES_RULE_MAX_CHARS,
          );
          const dropped = (routes.exclude ?? []).length - exclude.length;
          if (dropped > 0) {
            logger.info(`static-recent-window: dropped ${dropped} over-length exclude rules`);
          }
          routes.exclude = exclude.slice(0, Math.max(0, ROUTES_RULE_MAX_COUNT - include.length));
          fs.writeFileSync(routesPath, `${JSON.stringify(routes, null, 2)}\n`);
        }

        logger.info(
          `static-recent-window: ${recent.length} meetings, ${movedPages} chapter pages, ${movedImages} OG images prerendered`,
        );
      },
    },
  };
}

// Moves every file/dir under `from` into `to`, then removes the empty source.
function relocateDir(from, to) {
  if (!fs.existsSync(from)) {
    return 0;
  }
  fs.mkdirSync(to, { recursive: true });
  let count = 0;
  for (const entry of fs.readdirSync(from, { withFileTypes: true })) {
    const src = path.join(from, entry.name);
    const dest = path.join(to, entry.name);
    fs.rmSync(dest, { recursive: true, force: true });
    fs.renameSync(src, dest);
    count += entry.isDirectory() ? 1 : entry.name.endsWith(".png") || entry.name.endsWith(".html") ? 1 : 0;
  }
  fs.rmSync(from, { recursive: true, force: true });
  return count;
}

function readChapterManifest(prerenderedSlugs) {
  if (!fs.existsSync(meetingDataDir)) {
    return { routes: [] };
  }

  const routes = [];
  for (const name of fs.readdirSync(meetingDataDir).sort()) {
    if (!name.endsWith(".json")) {
      continue;
    }
    const filePath = path.join(meetingDataDir, name);
    const text = fs.readFileSync(filePath, "utf8");
    const meeting = JSON.parse(text);
    const bodySlug = slugify(meeting.body);
    const meetingSlug = meeting.slug;
    const version = crypto.createHash("sha256").update(text).digest("hex").slice(0, 16);
    const dataKey = `${r2DataPrefix}/${meetingSlug}.${version}.json`;

    for (const chapter of meeting.chapters ?? []) {
      const chapterSlug = chapter.slug;
      routes.push({
        bodySlug,
        meetingSlug,
        chapterSlug,
        dataKey,
        dataVersion: version,
        pathname: `/meetings/${bodySlug}/${meetingSlug}/chapter/${chapterSlug}/`,
        ogPathname: `/og/chapter/${bodySlug}/${meetingSlug}/${chapterSlug}.png`,
        prerendered: prerenderedSlugs.has(meetingSlug),
      });
    }
  }
  return { routes };
}

function slugify(value) {
  return String(value ?? "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

function chapterManifestPlugin(manifest) {
  const publicId = "virtual:chapter-manifest";
  const resolvedId = "\0chapter-manifest";
  return {
    name: "chapter-manifest",
    resolveId(id) {
      return id === publicId ? resolvedId : null;
    },
    load(id) {
      if (id !== resolvedId) {
        return null;
      }
      return [
        `export const chapterRoutes = ${JSON.stringify(manifest.routes)};`,
        // Changes when site code changes, so edge-cached chapter HTML is
        // re-rendered after a deploy that changes templates but not meeting
        // data, and survives a redeploy of unchanged code.
        `export const buildId = ${JSON.stringify(sourceBuildId())};`,
      ].join("\n");
    },
  };
}

function sourceBuildId() {
  const hash = crypto.createHash("sha256");
  const meetingData = path.join(projectDir, "src", "data", "meetings");
  const add = (file) => hash.update(path.relative(projectDir, file)).update(fs.readFileSync(file));
  const walk = (dir) => {
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    for (const entry of entries.sort((a, b) => (a.name < b.name ? -1 : 1))) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (full !== meetingData) walk(full);
      } else {
        add(full);
      }
    }
  };
  walk(path.join(projectDir, "src"));
  walk(path.join(projectDir, "public"));
  for (const name of ["astro.config.mjs", "package.json", "pnpm-lock.yaml", "tailwind.config.mjs", "postcss.config.cjs"]) {
    add(path.join(projectDir, name));
  }
  return hash.digest("hex").slice(0, 12);
}

function binaryBytesPlugin() {
  const query = "?bytes";
  return {
    name: "binary-bytes",
    enforce: "pre",
    async resolveId(source, importer) {
      if (!source.endsWith(query)) {
        return null;
      }
      const bareSource = source.slice(0, -query.length);
      const resolved = await this.resolve(bareSource, importer, { skipSelf: true });
      return resolved ? `${resolved.id}${query}` : null;
    },
    load(id) {
      if (!id.endsWith(query)) {
        return null;
      }
      const filePath = id.slice(0, -query.length);
      const encoded = fs.readFileSync(filePath).toString("base64");
      return [
        `const encoded = ${JSON.stringify(encoded)};`,
        "const bytes = Uint8Array.from(atob(encoded), (char) => char.charCodeAt(0));",
        "export default bytes;",
      ].join("\n");
    },
  };
}
