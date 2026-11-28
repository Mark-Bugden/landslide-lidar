# Plan: the website stub release (P1-15)

Written 2026-11-28 for an agent picking this up without the earlier conversation. It replaces the P1-15 card in
`docs/PLAN.md`. The binding source is the site contract,
`C:\Users\Mark\Code\personal_website\site-contract-landslide-lidar.md`: read it in full first, especially "What the
repo must provide", "Rules" and the appendix "The quickest valid release (a stub)". Where this plan and the contract
disagree, the contract wins; tell Mark.

## Why

Mark's site (mark-bugden.github.io) builds each project's page from the latest GitHub release of the project repo.
It can't include this project until a valid release exists. The stub is that release: a still image in the demo-kit
frame, with `"status": "stub"` (the project page stays hidden). The real demo replaces it later (phase 4).

## Where things stand

- The repo is public at `https://github.com/Mark-Bugden/landslide-lidar`. Phases 1–3 are merged into `main`, and the
  replication verdict is REPLICATED (`REPLICATION.md`).
- There is no `demo/` folder and no workflow yet.
- On this machine: Node 24 and npm 11 are installed, and `gh` is logged in as Mark-Bugden. The newest demo-kit tag
  is v0.5.0 (checked 2026-11-28; check again).

## Steps

1. **Branch.** Cut `demo-stub` from `main`. The stub touches only `demo/`, `.github/workflows/demo.yml` and a still
   renderer (step 4), so it goes to `main` as its own PR.
2. **Kit.** Check the tag exists (`git ls-remote --tags https://github.com/Mark-Bugden/demo-kit.git
   refs/tags/v0.5.0`; pin a newer tag if one exists, and then the kit's README wins; tell Mark). Clone it outside
   the repo, copy `template/` to `demo/`, delete the clone (commands in the contract).
3. **Template rules** (contract §1):
   - keep `vite.config.js` as it is;
   - depend on `github:Mark-Bugden/demo-kit#v0.5.0`, pinned to the tag;
   - `demo/package.json` name `landslide-lidar-demo`, version `0.1.0`;
   - commit `demo/package-lock.json`;
   - `index.html` mounts into `<div data-demo="landslide-lidar">`;
   - `demo/src/main.js` and `demo/src/demo.css` from the contract's appendix.
4. **The still** (must follow the data rules in `docs/BRIEF.md` "Constraints"):
   - Render a hillshade of a 3 × 3 km axis-aligned square wholly inside one map sheet, from DMR 5G only (CC BY 4.0,
     ČÚZK). Use one of the 20 reserved stage-2 sheets, since the demo will be set there. Draw no sheet outline, and
     nothing from the surveyed sheets, the geology or the susceptibility map.
   - Put the renderer in the repo, `scripts/render_still.py` (reads the DTM through `landslide.dtm`, writes a PNG to
     a path given on the command line, outside `demo/`).
   - Turn the PNG into `static.webp`, `thumb.webp` and `og.jpg` in `demo/public/` with the contract's
     `make_stills.py`, saved outside the repo.
   - If the square is chosen because it looks good, its alt text says "chosen for illustration". The alt text also
     credits "DMR 5G © ČÚZK, CC BY 4.0".
5. **Manifest** (`demo/public/manifest.json`, every key in the contract's table):
   - `slug` `landslide-lidar`; `title` "Locating the Landslides"; `status` `"stub"`; `repo`
     `https://github.com/Mark-Bugden/landslide-lidar`; `kitVersion` `"0.5.0"`; `writeup` `"/projects/landslide-lidar/"`;
     `built` any valid date; `demo` `{ "entry": "demo.js", "height": 675, "needsWebGL": false }`.
   - `tagline`, `summary` and `tags`: draft them and flag them for Mark's review in the PR. They must be true and
     within the brief's allowed claims: "agrees with ČGS's mapped landslides on map sheets and regions it never saw",
     "beats slope, the official susceptibility map and simple terrain statistics", "reproduces an earlier
     pre-registered result". Never "detects landslides" without qualification, and never "finds unmapped landslides".
   - **No `modelCard`** in the stub. The demo adds it later, from `results/metrics.json`.
   - `about` (optional): if present, credit ČÚZK and ČGS (CC BY 4.0).
6. **Workflow.** Copy `.github/workflows/demo.yml` unchanged from zombie-outbreak (the contract's `curl` command;
   the local copy is `C:\Users\Mark\Code\personal_website\zombie-outbreak\.github\workflows\demo.yml`). It declares
   `contents: write` for the release. `SITE_DEPLOY_TOKEN` is Mark's secret to set; without it, the site picks the
   release up at its next daily build.
7. **Checks** (contract "Check before every release"), from `demo/`:
   - `npm ci` and `npm run build`;
   - `npx demo-kit validate dist/` must end with "OK … bundle valid";
   - `npx vite preview`: the still shows in the frame, with no console errors;
   - `dist/` holds exactly the contract's files and stays under 2 MB.
8. **PR.** Open `demo-stub` → `main`. Tell Mark that merging it releases `v0.1.0` (the workflow creates the release
   and tag; never push tags yourself). After he merges, confirm with `gh release view v0.1.0` and report.

## Rules

- Don't push to `main`, create tags, or change repo settings or secrets.
- No analytics, cookies, third-party fonts or external scripts in the demo (contract "Rules").
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; PR descriptions end with
  `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.
- If the permission system denies an action, stop and tell Mark; don't work around it.

## Done when

The PR is open, every check in step 7 passes, and Mark has been told that merging releases v0.1.0. After the merge:
the release exists and `gh release view v0.1.0` shows `demo-landslide-lidar.zip`.
