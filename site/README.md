# WSM documentation site

The documentation site uses Astro and generates static HTML. Run these commands from `site/` with Node.js 22.23.4 or later.

```sh
npm ci
npm run dev
```

Open `http://localhost:4321`. To check and build the site:

```sh
npm run check
npm run build
npm run preview
```

Use the committed lockfile with `npm ci`. It resolves Rolldown 1.2.19, which fixes a native build crash on x64 CPUs without BMI2 support in 1.2.18. The `@astrojs/compiler-rs` override holds the compatible 0.5.2 patch because 0.5.3 has the same CPU regression. Remove the override once [the upstream compiler issue](https://github.com/withastro/compiler-rs/issues/220) has a fixed release.

Deploy the contents of `site/dist/` to a static host at its domain root. No server adapter or credentials are required. The homepage hydrates the Textures Twist React component in the browser through `@astrojs/react`; documentation pages remain static.

## Content

ui-sdk Web Components are available through `@ui-sdk/web` and `@ui-sdk/core`. The shared `DocsLayout.astro` imports the default styles once. Register components in an Astro client `<script>` by importing their entry, such as `import '@ui-sdk/web/dialog'`. See the repository's `AGENTS.md` for the installed skill and package documentation workflow.

`src/content.config.ts` reads `../docs/**/*.md` directly. Edit those source documents to update the generated article pages. `src/lib/navigation.ts` defines the sidebar order. The introduction and offline quickstart are Astro pages under `src/pages/`.

The Markdown processor converts links between repository docs to local routes. Links to other repository files point to GitHub. Search indexes all documentation at build time and loads its JSON only when opened. Search matches words in titles and article text without an external service.

## Browser checks

Follow the [site checks in the contributor guide](../CONTRIBUTING.md#documentation-site). The tests exercise search, navigation, copy, themes, article links, and responsive layouts. Set `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` to use an existing Chromium installation. Screenshots remain in the ignored `test-results/` directory.

## Visual identity

Weight Space Mods uses WSM as shorthand. The bracketed matrix mark represents direct access to named tensors, with one cell selected for modification. Use `public/brand-mark.svg` for the logo and `public/favicon.svg` for the browser icon. Keep clear space of at least one cell around the mark. The SVG uses large, aligned shapes so the brackets and selected cell remain legible at 16px.

The default palette is graphite `#101512`, panel `#141b17`, phosphor `#91e6aa`, foreground `#e5eee8`, supporting text `#a3b5a9`, and border `#688573`. Green identifies edits, links, focus, and primary actions. A saved light-theme preference remains available, with a darker green accent for contrast. Monospace headings and controls pair with Manrope body text; code and tensor values use monospace. Avoid scanlines and simulated logs. The homepage hero mounts the original Twist texture from Textures at `src/components/textures/twist.tsx`, with site colors passed through its tokens. Keep the supplied component unchanged when adjusting its container. It responds to the pointer, uses ambient motion on touch devices, and respects reduced motion. Tensor values on the landing page are illustrative, not experimental results.

The landing page follows the SDK contract: evaluate the unchanged model, edit named tensors, evaluate on the same cases, and explicitly export a checkpoint. The runner records comparisons without automatically choosing a winner. The public brand changes neither the `wsm` import nor the CLI command.

The homepage preview scales one sample value in the browser. The slider updates the highlighted tile, the calculation, and the Python that visitors copy. It never loads a model. The decorative texture stays static on small screens and when visitors prefer reduced motion, so those views can skip the React runtime. The coding agent prompt comes from the repository README at build time.

## Production deployment

The static site is served by the `wsm-site` Cloudflare Worker at <https://wsm.ta-0.com>. `cloudflare.config.ts` owns the custom domain and static HTML/404 behavior. Cloudflare provisions DNS and TLS for the domain. No server code or Astro adapter is deployed.

From `site/`, run `npm run deploy` with Cloudflare CLI authentication to build and publish. To validate without publishing, run `npm run build:deploy` followed by `npm run deploy:check`. The packaging script copies only `dist/` into Cloudflare Build Output and validates it before deployment. The Cloudflare CLI and its Build Output helpers are pinned together because these APIs are in beta.

The `Site` GitHub Actions workflow checks pull requests and changes to `main`. It runs Astro and command spelling checks. Manual dispatch adds browser tests, Cloudflare packaging and a deployment dry run. Deployments run only through the `npm run deploy` command from `site/`.

For token-based command-line authentication, set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in your shell environment. Use an API token scoped to the deployment account with Workers Scripts Edit and Account Settings Read, plus Workers Routes Edit and Zone Read for `ta-0.com`. Keep credentials outside Git. The workflow does not require deployment secrets.

## Social previews

The shared layout emits canonical production URLs, Open Graph metadata, and Twitter large-image cards. All pages use the committed 1200 × 630 PNG at `public/og/wsm.png`, with page-specific titles and descriptions. `astro.config.mjs` defines the production origin so preview hosts and query parameters do not leak into shared URLs.

To regenerate the image, install the Playwright Chromium browser and run `npm run generate:og` from `site/`. Set `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` to use an existing Chromium installation. The generator uses the local logo and Manrope font without network requests. Inspect the PNG and commit it alongside any generator changes; production builds serve the committed image without requiring a browser.
