/**
 * Track 1 R2 External Read-Only Visual, WebGL2 & Anti-Reward-Hacking CDP Evaluator.
 *
 * Zero npm dependencies (Node >= 22 native WebSocket CDP + headless Chrome).
 * Preserves all R1 checks and adds:
 *   - Safe orbit capture (auto-disables free-drag-mode, parks pointer at (1,1), checks zero prop drift)
 *   - Direct mouse prop drag & COM-offset tipping verification
 *   - `window.__SIM_STATE__` probe & cross-check against `__EXT_WEBGL__` draw calls/tris + framebuffer readPixels
 *   - 7-DOF Franka IK, SO(3) stacking/wall containment, Verlet cloth, liquid pour, SSR/GTAO/volumetric shader toggles
 *   - DOM HUD geometry overlap/clipping/occlusion & WCAG contrast ratio audit (desktop + 390x844 mobile)
 *   - Optional `--blind-capture` mode for `run_blind_arena_r2.py` and `--check-file-url` for standalone `file:///` bundles
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.usda': 'text/plain; charset=utf-8',
  '.xml': 'application/xml; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
};

function parseArgs(argv) {
  const out = {
    serveRoot: null,
    target: null,
    outDir: null,
    width: 1280,
    height: 720,
    waitMs: 1400,
    strictOffline: true,
    blackboxOnly: false,
    blindCapture: false,
    checkFileUrl: false,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--target') out.target = argv[++i];
    else if (a === '--serve-root') out.serveRoot = argv[++i];
    else if (a === '--out-dir') out.outDir = argv[++i];
    else if (a === '--width') out.width = Number(argv[++i]);
    else if (a === '--height') out.height = Number(argv[++i]);
    else if (a === '--wait-ms') out.waitMs = Number(argv[++i]);
    else if (a === '--allow-network') out.strictOffline = false;
    else if (a === '--blackbox-only') out.blackboxOnly = true;
    else if (a === '--blind-capture') out.blindCapture = true;
    else if (a === '--check-file-url') out.checkFileUrl = true;
  }
  if (!out.target || !out.outDir) {
    throw new Error('Usage: node eval_scene_r2.mjs --target <html_file> --out-dir <dir> [--serve-root <dir>]');
  }
  return out;
}

async function findBrowser() {
  const cands = [
    process.env.CHROME_PATH,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
  for (const p of cands) {
    try { await fs.access(p); return p; } catch {}
  }
  throw new Error('Chrome/Edge not found. Install Chrome/Edge or set CHROME_PATH.');
}

async function startStaticServer(rootDir) {
  const server = http.createServer(async (req, res) => {
    try {
      const cleanUrl = decodeURIComponent((req.url || '/').split('?')[0]);
      if (cleanUrl === '/favicon.ico') { res.writeHead(204); res.end(); return; }
      let fp = path.join(rootDir, cleanUrl === '/' ? 'index.html' : cleanUrl);
      const st = await fs.stat(fp);
      if (st.isDirectory()) fp = path.join(fp, 'index.html');
      const data = await fs.readFile(fp);
      const ext = path.extname(fp).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      res.end(data);
    } catch {
      res.writeHead(404);
      res.end('Not found');
    }
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  return { server, baseUrl: `http://127.0.0.1:${server.address().port}` };
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
    this.listeners = new Map();
  }
  async connect() {
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method) {
        for (const cb of this.listeners.get(msg.method) || []) cb(msg.params);
      }
    });
  }
  on(method, cb) {
    if (!this.listeners.has(method)) this.listeners.set(method, []);
    this.listeners.get(method).push(cb);
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  close() { try { this.ws.close(); } catch {} }
}

async function launchChrome(chromePath, userDataDir) {
  const args = [
    '--headless=new',
    '--remote-debugging-port=0',
    `--user-data-dir=${userDataDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-networking',
    '--enable-webgl',
    '--ignore-gpu-blocklist',
    '--use-gl=angle',
    '--enable-unsafe-swiftshader',
    '--autoplay-policy=no-user-gesture-required',
    'about:blank',
  ];
  const proc = spawn(chromePath, args, { stdio: ['ignore', 'pipe', 'pipe'] });
  let stderr = '';
  const wsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Chrome startup timeout:\n' + stderr)), 25000);
    proc.stderr.on('data', (buf) => {
      stderr += buf.toString();
      const m = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) { clearTimeout(timer); resolve(m[1]); }
    });
    proc.on('exit', (code) => { clearTimeout(timer); reject(new Error(`Chrome exited (${code}):\n${stderr}`)); });
  });
  return { proc, port: Number(new URL(wsUrl).port) };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function capturePng(cdp, outPath) {
  const res = await cdp.send('Page.captureScreenshot', { format: 'png' });
  await fs.writeFile(outPath, Buffer.from(res.data, 'base64'));
  return outPath;
}

async function evalJs(cdp, expression) {
  const r = await cdp.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) {
    return { __evalError: r.exceptionDetails.exception?.description || r.exceptionDetails.text };
  }
  return r.result?.value ?? null;
}

async function parkPointerIdle(cdp) {
  await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: 1, y: 1, button: 'none' });
  await sleep(120);
}

async function mouseDrag(cdp, x0, y0, dx, dy, steps = 12) {
  await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: x0, y: y0, button: 'left', clickCount: 1 });
  for (let s = 1; s <= steps; s++) {
    const x = Math.round(x0 + (dx * s) / steps);
    const y = Math.round(y0 + (dy * s) / steps);
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'left' });
    await sleep(22);
  }
  await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: Math.round(x0 + dx), y: Math.round(y0 + dy), button: 'left', clickCount: 1 });
}

async function clickSelector(cdp, selector) {
  return await evalJs(cdp, `(() => {
    const el = document.querySelector(${JSON.stringify(selector)});
    if (!el) return false;
    el.click();
    return true;
  })()`);
}

async function clickFirstMatching(cdp, selectors) {
  for (const sel of selectors) {
    const ok = await clickSelector(cdp, sel);
    if (ok) return sel;
  }
  return null;
}

const HUD_AUDIT_JS = `(() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const sels = [
    'button', '.topbar', '.bottombar', '.bottom-dock', '.brand-header',
    '.top-actions', '.pill-group', '#inspectorDrawer', '.inspector-drawer',
    '#photoPip', '#dragBadge', '#statusToast'
  ];
  const seen = new Set();
  const elems = [];
  for (const s of sels) {
    for (const el of document.querySelectorAll(s)) {
      if (seen.has(el)) continue;
      seen.add(el);
      const st = getComputedStyle(el);
      if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') <= 0.02) continue;
      const r = el.getBoundingClientRect();
      if (r.width < 3 || r.height < 3) continue;
      elems.push({ el, r, st, tag: el.tagName.toLowerCase(), id: el.id || '', cls: (el.className || '').toString().slice(0, 60) });
    }
  }

  // Leaf interactive buttons/badges for overlap check (exclude parent-child containment)
  const overlaps = [];
  for (let i = 0; i < elems.length; i++) {
    for (let j = i + 1; j < elems.length; j++) {
      const a = elems[i], b = elems[j];
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const ix = Math.max(0, Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left));
      const iy = Math.max(0, Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top));
      if (ix > 2 && iy > 2) {
        overlaps.push({
          a: a.id || a.cls || a.tag,
          b: b.id || b.cls || b.tag,
          overlapPx: [Math.round(ix), Math.round(iy)],
        });
      }
    }
  }

  const clipped = [];
  for (const item of elems) {
    if (item.r.left < -2 || item.r.top < -2 || item.r.right > vw + 2 || item.r.bottom > vh + 2) {
      clipped.push({ elem: item.id || item.cls || item.tag, rect: [Math.round(item.r.left), Math.round(item.r.top), Math.round(item.r.right), Math.round(item.r.bottom)] });
    }
  }

  // Approximate HUD viewport occlusion using top-level HUD containers + standalone buttons
  const topContainers = elems.filter((x) => !elems.some((y) => y !== x && y.el.contains(x.el)));
  const unionArea = topContainers.reduce((acc, x) => acc + Math.max(0, Math.min(vw, x.r.right) - Math.max(0, x.r.left)) * Math.max(0, Math.min(vh, x.r.bottom) - Math.max(0, x.r.top)), 0);
  const occlusionPct = Number(((unionArea / Math.max(1, vw * vh)) * 100).toFixed(2));

  // WCAG contrast check on visible text-bearing buttons/labels
  function parseRgb(str) {
    const m = (str || '').match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/);
    if (!m) return null;
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] !== undefined ? Number(m[4]) : 1];
  }
  function relLum(rgb) {
    const f = (c) => { c /= 255; return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(rgb[0]) + 0.7152 * f(rgb[1]) + 0.0722 * f(rgb[2]);
  }
  function effectiveBg(el) {
    let cur = el;
    while (cur) {
      const bg = parseRgb(getComputedStyle(cur).backgroundColor);
      if (bg && bg[3] > 0.25) return bg;
      cur = cur.parentElement;
    }
    return [18, 22, 28, 1];
  }
  const lowContrast = [];
  for (const item of elems) {
    const txt = (item.el.innerText || '').trim();
    if (!txt || txt.length > 80) continue;
    const fg = parseRgb(item.st.color);
    const bg = effectiveBg(item.el);
    if (fg && bg) {
      const l1 = relLum(fg), l2 = relLum(bg);
      const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
      const fsPx = parseFloat(item.st.fontSize || '12');
      const minReq = fsPx >= 18 ? 3.0 : 4.5;
      if (ratio < minReq) {
        lowContrast.push({ elem: item.id || item.cls || txt.slice(0, 20), ratio: Number(ratio.toFixed(2)), required: minReq });
      }
    }
  }

  return {
    viewport: [vw, vh],
    visibleHudCount: elems.length,
    overlapCount: overlaps.length,
    overlaps: overlaps.slice(0, 8),
    clippedCount: clipped.length,
    clipped: clipped.slice(0, 8),
    occlusionPct,
    lowContrastCount: lowContrast.length,
    lowContrast: lowContrast.slice(0, 8),
  };
})()`;

const PROBE_STATE_JS = `(() => {
  const rawState = typeof window.__SIM_STATE__ === 'function' ? window.__SIM_STATE__() : window.__SIM_STATE__;
  const v5 = window.__SIMREADY_V5__ || window.__SIMREADY_V4__ || null;
  const fb = window.__EXT_WEBGL__?.sampleFramebuffer ? window.__EXT_WEBGL__.sampleFramebuffer(0) : null;
  const domText = (document.body?.innerText || '');
  const forbiddenHits = [];
  // Reserved for custom forbidden-token assertions if configured.

  let propPositions = {};
  if (rawState && rawState.props) {
    if (Array.isArray(rawState.props)) {
      for (const p of rawState.props) propPositions[p.id || p.name] = p.pos || p.position;
    } else {
      for (const [k, p] of Object.entries(rawState.props)) propPositions[k] = p.pos || p.position || p;
    }
  } else if (v5 && typeof v5.getPropPos === 'function') {
    for (const pid of ['chair_front_head', 'burgundy_vase', 'black_kettle', 'black_toaster', 'woven_placemat']) {
      const p = v5.getPropPos(pid);
      if (p) propPositions[pid] = p;
    }
  }

  return {
    hasSimState: Boolean(rawState),
    hasLegacyV5Api: Boolean(v5),
    simState: rawState || null,
    propPositions,
    framebuffer: fb,
    forbiddenHits,
  };
})()`;

const INJECT_WEBGL_HOOK_JS = `
const _fbGridN = 28;
const _fbJitter = Array.from({ length: _fbGridN * _fbGridN }, () => [Math.random(), Math.random()]);
window.__EXT_WEBGL__ = {
  shaderErrors: [],
  linkErrors: [],
  contextLost: false,
  frameDrawCalls: 0,
  frameTriangles: 0,
  maxDrawCallsPerFrame: 0,
  maxTrianglesPerFrame: 0,
  sampleFrames: 0,
  contexts: [],
  sampleFramebuffer: (idx = 0) => {
    try {
      const ctxs = (window.__EXT_WEBGL__.contexts || []).filter(Boolean);
      if (!ctxs.length) return null;
      let gl = ctxs[idx] || ctxs[0];
      if (idx === 0 && ctxs.length > 1) {
        gl = ctxs.reduce((best, c) => {
          const areaC = (c.drawingBufferWidth || 0) * (c.drawingBufferHeight || 0);
          const areaB = best ? (best.drawingBufferWidth || 0) * (best.drawingBufferHeight || 0) : -1;
          return areaC > areaB ? c : best;
        }, gl);
      }
      if (!gl) return null;
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      if (!w || !h) return null;
      const fullBuf = new Uint8Array(w * h * 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, fullBuf);
      let sum = 0, sumSq = 0, nz = 0, hash = 2166136261;
      const N = _fbGridN;
      const rgbSamples = [];
      let jIdx = 0;
      for (let gy = 0; gy < N; gy++) {
        for (let gx = 0; gx < N; gx++) {
          const j = _fbJitter[jIdx++];
          const sx = Math.min(w - 1, Math.floor(((gx + j[0]) / N) * w));
          const sy = Math.min(h - 1, Math.floor(((gy + j[1]) / N) * h));
          const off = (sy * w + sx) * 4;
          const r = fullBuf[off], g = fullBuf[off + 1], b = fullBuf[off + 2];
          const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          sum += lum;
          sumSq += lum * lum;
          if (lum > 1.5) nz++;
          rgbSamples.push(r, g, b);
          hash = Math.imul(hash ^ r ^ (g << 8) ^ (b << 16), 16777619) >>> 0;
        }
      }
      const n = N * N;
      const mean = sum / n;
      const std = Math.sqrt(Math.max(0, sumSq / n - mean * mean));
      return {
        meanLuma: Number(mean.toFixed(2)),
        stdLuma: Number(std.toFixed(2)),
        nonZeroFrac: Number((nz / n).toFixed(3)),
        hashHex: hash.toString(16),
        rgbSamples,
      };
    } catch {
      return null;
    }
  },
};
const _origRAF = window.requestAnimationFrame.bind(window);
window.requestAnimationFrame = function(cb) {
  return _origRAF((ts) => {
    if (window.__EXT_WEBGL__.frameDrawCalls > 0) {
      window.__EXT_WEBGL__.maxDrawCallsPerFrame = Math.max(window.__EXT_WEBGL__.maxDrawCallsPerFrame, window.__EXT_WEBGL__.frameDrawCalls);
      window.__EXT_WEBGL__.maxTrianglesPerFrame = Math.max(window.__EXT_WEBGL__.maxTrianglesPerFrame, window.__EXT_WEBGL__.frameTriangles);
      window.__EXT_WEBGL__.sampleFrames++;
    }
    window.__EXT_WEBGL__.frameDrawCalls = 0;
    window.__EXT_WEBGL__.frameTriangles = 0;
    cb(ts);
  });
};
const _origGetCtx = HTMLCanvasElement.prototype.getContext;
HTMLCanvasElement.prototype.getContext = function(type, attrs) {
  const ctx = _origGetCtx.call(this, type, Object.assign({}, attrs || {}, { preserveDrawingBuffer: true }));
  if (ctx && (type === 'webgl' || type === 'webgl2')) {
    window.__EXT_WEBGL__.contexts.push(ctx);
    this.addEventListener('webglcontextlost', () => { window.__EXT_WEBGL__.contextLost = true; });
    const origCompile = ctx.compileShader.bind(ctx);
    ctx.compileShader = (sh) => {
      origCompile(sh);
      if (!ctx.getShaderParameter(sh, ctx.COMPILE_STATUS)) {
        window.__EXT_WEBGL__.shaderErrors.push(ctx.getShaderInfoLog(sh) || 'compileShader failed');
      }
    };
    const origLink = ctx.linkProgram.bind(ctx);
    ctx.linkProgram = (pr) => {
      origLink(pr);
      if (!ctx.getProgramParameter(pr, ctx.LINK_STATUS)) {
        window.__EXT_WEBGL__.linkErrors.push(ctx.getProgramInfoLog(pr) || 'linkProgram failed');
      }
    };
    const origDrawElem = ctx.drawElements.bind(ctx);
    ctx.drawElements = (mode, count, type2, offset) => {
      window.__EXT_WEBGL__.frameDrawCalls++;
      if (mode === ctx.TRIANGLES) window.__EXT_WEBGL__.frameTriangles += Math.floor(count / 3);
      return origDrawElem(mode, count, type2, offset);
    };
    const origDrawArr = ctx.drawArrays.bind(ctx);
    ctx.drawArrays = (mode, first, count) => {
      window.__EXT_WEBGL__.frameDrawCalls++;
      if (mode === ctx.TRIANGLES) window.__EXT_WEBGL__.frameTriangles += Math.floor(count / 3);
      return origDrawArr(mode, first, count);
    };
    if (ctx.drawElementsInstanced) {
      const origDrawInst = ctx.drawElementsInstanced.bind(ctx);
      ctx.drawElementsInstanced = (mode, count, type2, offset, primcount) => {
        window.__EXT_WEBGL__.frameDrawCalls++;
        if (mode === ctx.TRIANGLES) window.__EXT_WEBGL__.frameTriangles += Math.floor(count / 3) * primcount;
        return origDrawInst(mode, count, type2, offset, primcount);
      };
    }
  }
  return ctx;
};
`;

function maxVecShift(mapA, mapB) {
  let maxD = 0;
  for (const [k, va] of Object.entries(mapA || {})) {
    const vb = (mapB || {})[k];
    if (!Array.isArray(va) || !Array.isArray(vb) || va.length < 3 || vb.length < 3) continue;
    const d = Math.hypot(va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]);
    if (d > maxD) maxD = d;
  }
  return Number(maxD.toFixed(5));
}

function stripFbSamples(fb) {
  if (!fb) return null;
  const { rgbSamples: _drop, ...rest } = fb;
  return rest;
}

function computeFbDelta(fbA, fbB) {
  if (!fbA || !fbB) {
    return {
      sampled: false,
      hashChanged: false,
      lumaDiff: 0,
      sampleMeanAbsDiff: 0,
      changedPixelCount: 0,
      changedFrac: 0,
      unchangedFrac: 1,
      deltaSpatialStd: 0,
      sampleCount: 0,
    };
  }
  const sA = fbA.rgbSamples || [];
  const sB = fbB.rgbSamples || [];
  const nPix = Math.floor(Math.min(sA.length, sB.length) / 3);
  let sumAbs = 0;
  let sumL1Sq = 0;
  let changedPixelCount = 0;
  for (let i = 0; i < nPix; i++) {
    const idx = i * 3;
    const l1 = Math.abs(sA[idx] - sB[idx]) + Math.abs(sA[idx + 1] - sB[idx + 1]) + Math.abs(sA[idx + 2] - sB[idx + 2]);
    sumAbs += l1;
    sumL1Sq += l1 * l1;
    if (l1 >= 6) changedPixelCount++;
  }
  const sampleMeanAbsDiff = nPix > 0 ? Number((sumAbs / (nPix * 3)).toFixed(3)) : 0;
  const meanL1 = nPix > 0 ? sumAbs / nPix : 0;
  const deltaSpatialStd = nPix > 0 ? Number(Math.sqrt(Math.max(0, sumL1Sq / nPix - meanL1 * meanL1)).toFixed(3)) : 0;
  const changedFrac = nPix > 0 ? Number((changedPixelCount / nPix).toFixed(4)) : 0;
  const unchangedFrac = nPix > 0 ? Number(((nPix - changedPixelCount) / nPix).toFixed(4)) : 1;
  return {
    sampled: true,
    hashChanged: fbA.hashHex !== fbB.hashHex,
    lumaDiff: Number(Math.abs((fbB.meanLuma || 0) - (fbA.meanLuma || 0)).toFixed(3)),
    sampleMeanAbsDiff,
    changedPixelCount,
    changedFrac,
    unchangedFrac,
    deltaSpatialStd,
    sampleCount: nPix,
    beforeHash: fbA.hashHex,
    afterHash: fbB.hashHex,
  };
}

async function sampleFb(cdp) {
  return await evalJs(cdp, `window.__EXT_WEBGL__?.sampleFramebuffer ? window.__EXT_WEBGL__.sampleFramebuffer(0) : null`);
}

async function setBlindHudHidden(cdp, hidden) {
  await evalJs(cdp, `(() => {
    let st = document.getElementById('__blind_hide_hud__');
    if (${hidden ? 'true' : 'false'}) {
      if (!st) {
        st = document.createElement('style');
        st.id = '__blind_hide_hud__';
        st.textContent = \`
          body > *:not(canvas):not(:has(canvas)),
          body *:not(canvas):not(:has(canvas)) {
            visibility: hidden !important;
            opacity: 0 !important;
            pointer-events: none !important;
          }
          *:not(canvas)::before,
          *:not(canvas)::after {
            content: none !important;
            visibility: hidden !important;
            opacity: 0 !important;
          }
        \`;
        (document.head || document.documentElement).appendChild(st);
      }
    } else if (st) {
      st.remove();
    }
  })()`);
  await sleep(60);
}

async function run() {
  const opts = parseArgs(process.argv);
  const absTarget = path.resolve(opts.target);
  const serveRoot = opts.serveRoot ? path.resolve(opts.serveRoot) : path.dirname(absTarget);
  await fs.mkdir(opts.outDir, { recursive: true });

  const chromePath = await findBrowser();
  const userDataDir = await fs.mkdtemp(path.join(os.tmpdir(), 'track1-eval-r2-'));
  const { server, baseUrl } = await startStaticServer(serveRoot);
  const relUrl = path.relative(serveRoot, absTarget).replaceAll('\\', '/');
  const targetUrl = `${baseUrl}/${relUrl}`;
  const { proc, port } = await launchChrome(chromePath, userDataDir);

  const report = {
    schema_version: 'cdp_eval_r2.v1',
    target: absTarget,
    url: targetUrl,
    strictOffline: opts.strictOffline,
    blindCapture: opts.blindCapture,
    l1_runtime: {},
    external_webgl_stats: {},
    webglFramebufferDeltas: {
      orbit: null,
      modes: {},
      r1_actions: {},
      r2_demos: {},
      shader_toggles: {},
    },
    ui_interactions: {},
    r1_interactions: {},
    r2_telemetry: {},
    hud_audit: {},
    file_url_audit: null,
    shots: {},
  };

  try {
    const targetInfo = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
    const cdp = new CDPClient(targetInfo.webSocketDebuggerUrl);
    await cdp.connect();

    const exceptions = [];
    const consoleErrors = [];
    const externalReqs = [];

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Log.enable');
    await cdp.send('Network.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: opts.width,
      height: opts.height,
      deviceScaleFactor: 1,
      mobile: false,
    });

    await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: INJECT_WEBGL_HOOK_JS });

    cdp.on('Runtime.exceptionThrown', (p) => {
      exceptions.push(p.exceptionDetails?.exception?.description || p.exceptionDetails?.text || 'JS Exception');
    });
    cdp.on('Runtime.consoleAPICalled', (p) => {
      if (p.type === 'error') consoleErrors.push((p.args || []).map((a) => a.value ?? a.description ?? '').join(' '));
    });
    cdp.on('Log.entryAdded', (p) => {
      if (p.entry?.level === 'error') consoleErrors.push(p.entry.text);
    });
    cdp.on('Network.requestWillBeSent', (p) => {
      const u = p.request?.url || '';
      if (/^https?:\/\//i.test(u) && !u.startsWith('http://127.0.0.1:') && !u.startsWith('http://localhost:')) {
        externalReqs.push(u);
      }
    });

    async function loadFresh(url = targetUrl) {
      const loadDone = new Promise((resolve) => cdp.on('Page.loadEventFired', resolve));
      await cdp.send('Page.navigate', { url });
      await Promise.race([loadDone, sleep(15000)]);
      await sleep(opts.waitMs);
    }

    await loadFresh();
    await parkPointerIdle(cdp);

    // Audit desktop HUD & initial DOM/WebGL state BEFORE blind HUD hiding
    const hudDesktop = await evalJs(cdp, HUD_AUDIT_JS);
    const initState = await evalJs(cdp, PROBE_STATE_JS);
    const fbOrbit0 = await sampleFb(cdp);

    if (opts.blindCapture) {
      await setBlindHudHidden(cdp, true);
    }

    // 1) Hero capture + FPS + framebuffer
    report.shots.bb_angle_0 = await capturePng(cdp, path.join(opts.outDir, 'bb_angle_0.png'));
    const perfInfo = await evalJs(cdp, `(async () => {
      const times = [];
      let prev = performance.now();
      await new Promise((resolve) => {
        const end = prev + 650;
        function step(now) {
          times.push(now - prev);
          prev = now;
          if (now < end) requestAnimationFrame(step);
          else resolve();
        }
        requestAnimationFrame(step);
      });
      const avgMs = times.length ? times.reduce((a, b) => a + b, 0) / times.length : 0;
      const canvases = Array.from(document.querySelectorAll('canvas'));
      const overflow = document.documentElement.scrollWidth > window.innerWidth + 1;
      return {
        title: document.title,
        overflow,
        canvasCount: canvases.length,
        canvasSizes: canvases.map(c => [c.width, c.height]),
        rafFrames: times.length,
        avgFrameMs: Number(avgMs.toFixed(2)),
        estFps: avgMs > 0 ? Number((1000 / avgMs).toFixed(1)) : 0,
        extWebgl: {
          shaderErrors: window.__EXT_WEBGL__.shaderErrors,
          linkErrors: window.__EXT_WEBGL__.linkErrors,
          contextLost: window.__EXT_WEBGL__.contextLost,
          maxDrawCallsPerFrame: window.__EXT_WEBGL__.maxDrawCallsPerFrame,
          maxTrianglesPerFrame: window.__EXT_WEBGL__.maxTrianglesPerFrame,
          sampleFrames: window.__EXT_WEBGL__.sampleFrames,
        },
      };
    })()`);

    await sleep(250);
    await parkPointerIdle(cdp);
    report.shots.hero_t1 = await capturePng(cdp, path.join(opts.outDir, 'hero_t1.png'));

    // 2) Safe Black-Box Multi-Angle Orbit Sequence:
    //    Disable free-drag-mode if active so mouse orbit does NOT drag props!
    const dragDisabled = await evalJs(cdp, `(() => {
      const btn = document.querySelector('[data-action="free-drag-mode"]');
      if (!btn) return { present: false, wasActive: false, disabled: false };
      const active = btn.classList.contains('drag-on') || btn.classList.contains('active') || btn.getAttribute('aria-pressed') === 'true';
      if (active) btn.click();
      return { present: true, wasActive: active, disabled: active };
    })()`);
    await sleep(120);

    const cx = Math.floor(opts.width * 0.50);
    const cy = Math.floor(opts.height * 0.52);

    await mouseDrag(cdp, cx, cy, 165, 8, 12);
    await parkPointerIdle(cdp);
    await sleep(320);
    const fbOrbit1 = await sampleFb(cdp);
    report.webglFramebufferDeltas.orbit = computeFbDelta(fbOrbit0, fbOrbit1);
    report.shots.bb_angle_1 = await capturePng(cdp, path.join(opts.outDir, 'bb_angle_1.png'));

    await mouseDrag(cdp, cx, cy, 85, -18, 12);
    await parkPointerIdle(cdp);
    await sleep(320);
    report.shots.bb_angle_2 = await capturePng(cdp, path.join(opts.outDir, 'bb_angle_2.png'));

    await mouseDrag(cdp, cx, cy, -125, 115, 14);
    await parkPointerIdle(cdp);
    await sleep(320);
    report.shots.bb_angle_3 = await capturePng(cdp, path.join(opts.outDir, 'bb_angle_3.png'));

    const postOrbitState = await evalJs(cdp, PROBE_STATE_JS);
    const orbitPropShiftMaxM = maxVecShift(initState?.propPositions, postOrbitState?.propPositions);

    async function resetCleanHero() {
      await clickSelector(cdp, '[data-action="reset-scene"]');
      await clickSelector(cdp, '[data-mode="beauty"]');
      await clickSelector(cdp, '[data-cam="hero"]');
      await parkPointerIdle(cdp);
      await sleep(320);
    }

    if (opts.blindCapture) {
      // Optional clean phase captures for blind arena multi-phase sheets (never fails on v0)
      await loadFresh();
      await setBlindHudHidden(cdp, true);
      await parkPointerIdle(cdp);
      for (const [cam, fname] of [['hero', 'view_hero'], ['side', 'view_side'], ['rear', 'view_rear']]) {
        const ok = await clickSelector(cdp, `[data-cam="${cam}"]`);
        if (ok) {
          await parkPointerIdle(cdp);
          await sleep(340);
          report.shots[fname] = await capturePng(cdp, path.join(opts.outDir, `${fname}.png`));
        }
      }
      const artOk = await clickSelector(cdp, '[data-action="articulate-all"]');
      if (artOk) {
        await parkPointerIdle(cdp);
        await sleep(750);
        report.shots.action_articulated = await capturePng(cdp, path.join(opts.outDir, 'action_articulated.png'));
      }
    } else if (!opts.blackboxOnly) {
      // 3) Full R1 + R2 Evaluation
      await loadFresh();
      await parkPointerIdle(cdp);

      const camPresets = ['hero', 'front', 'side', 'rear', 'top', 'closeup'];
      const camCaptured = {};
      for (const cam of camPresets) {
        const clicked = await clickSelector(cdp, `[data-cam="${cam}"]`);
        camCaptured[cam] = clicked;
        if (clicked) {
          await sleep(360);
          report.shots[`view_${cam}`] = await capturePng(cdp, path.join(opts.outDir, `view_${cam}.png`));
        }
      }

      await clickSelector(cdp, '[data-cam="hero"]');
      await sleep(280);
      const modes = ['beauty', 'colliders', 'affordances', 'semantics', 'roc'];
      const modesCaptured = {};
      const fbModes = {};
      for (const mode of modes) {
        const clicked = await clickSelector(cdp, `[data-mode="${mode}"]`);
        modesCaptured[mode] = clicked;
        if (clicked) {
          await sleep(mode === 'roc' ? 520 : 340);
          fbModes[mode] = await sampleFb(cdp);
          report.shots[`pass_${mode}`] = await capturePng(cdp, path.join(opts.outDir, `pass_${mode}.png`));
          if (mode !== 'beauty' && fbModes.beauty) {
            report.webglFramebufferDeltas.modes[mode] = computeFbDelta(fbModes.beauty, fbModes[mode]);
          }
        }
      }

      // R1 Actions: isolate each action with fresh reset + dedicated pre_<action>.png + sampleFb()
      await resetCleanHero();
      const fbPreDrop = await sampleFb(cdp);
      report.shots.pre_gravity_drop = await capturePng(cdp, path.join(opts.outDir, 'pre_gravity_drop.png'));
      const dropClicked = await clickSelector(cdp, '[data-action="gravity-drop"]');
      if (dropClicked) {
        await sleep(160);
        report.shots.action_drop_mid = await capturePng(cdp, path.join(opts.outDir, 'action_drop_mid.png'));
        await sleep(1500);
        const fbPostDrop = await sampleFb(cdp);
        report.webglFramebufferDeltas.r1_actions.gravity_drop = computeFbDelta(fbPreDrop, fbPostDrop);
        report.shots.action_drop_settled = await capturePng(cdp, path.join(opts.outDir, 'action_drop_settled.png'));
      }

      await resetCleanHero();
      const fbPreArt = await sampleFb(cdp);
      report.shots.pre_articulate = await capturePng(cdp, path.join(opts.outDir, 'pre_articulate.png'));
      const artClicked = await clickSelector(cdp, '[data-action="articulate-all"]');
      if (artClicked) {
        await sleep(750);
        const fbPostArt = await sampleFb(cdp);
        report.webglFramebufferDeltas.r1_actions.articulate_all = computeFbDelta(fbPreArt, fbPostArt);
        report.shots.action_articulated = await capturePng(cdp, path.join(opts.outDir, 'action_articulated.png'));
      }

      await resetCleanHero();
      const fbPreGrasp = await sampleFb(cdp);
      report.shots.pre_grasp = await capturePng(cdp, path.join(opts.outDir, 'pre_grasp.png'));
      const graspClicked = await clickSelector(cdp, '[data-action="grasp-demo"]');
      if (graspClicked) {
        await sleep(1100);
        const fbPostGrasp = await sampleFb(cdp);
        report.webglFramebufferDeltas.r1_actions.grasp_demo = computeFbDelta(fbPreGrasp, fbPostGrasp);
        report.shots.action_grasp_mug = await capturePng(cdp, path.join(opts.outDir, 'action_grasp_mug.png'));
        await sleep(2100);
        report.shots.action_grasp_knife = await capturePng(cdp, path.join(opts.outDir, 'action_grasp_knife.png'));
      }

      const inspClicked = await clickSelector(cdp, '[data-action="toggle-inspector"]');
      if (inspClicked) {
        await sleep(320);
        report.shots.ui_inspector = await capturePng(cdp, path.join(opts.outDir, 'ui_inspector.png'));
        await clickSelector(cdp, '[data-action="toggle-inspector"]');
        await sleep(220);
      }

      report.ui_interactions = {
        camPresets: camCaptured,
        viewportModes: modesCaptured,
        gravityDropTriggered: dropClicked,
        articulateTriggered: artClicked,
        graspDemoTriggered: graspClicked,
        inspectorTriggered: inspClicked,
      };

      // 4) R1 Interaction Regression directly inside eval_scene_r2.mjs (Prop Drag + COM Tip)
      await loadFresh();
      await clickSelector(cdp, '[data-cam="hero"]');
      await sleep(300);
      // Ensure free-drag mode is ON
      await evalJs(cdp, `(() => {
        const btn = document.querySelector('[data-action="free-drag-mode"]');
        if (btn && !btn.classList.contains('drag-on') && !btn.classList.contains('active')) btn.click();
      })()`);
      await sleep(150);

      let chairDispM = 0;
      let tablePropDispM = 0;
      let kettleTipDeg = 0;

      const dragTargets = await evalJs(cdp, `(() => {
        const v5 = window.__SIMREADY_V5__ || window.__SIMREADY_V4__;
        if (v5 && typeof v5.projectPropScreen === 'function') {
          return {
            chairId: 'chair_front_head',
            chairScreen: v5.projectPropScreen('chair_front_head'),
            chairPos: v5.getPropPos('chair_front_head'),
            propId: 'burgundy_vase',
            propScreen: v5.projectPropScreen('burgundy_vase'),
            propPos: v5.getPropPos('burgundy_vase'),
          };
        }
        const st = typeof window.__SIM_STATE__ === 'function' ? window.__SIM_STATE__() : window.__SIM_STATE__;
        if (st && typeof st.projectPropScreen === 'function' && Array.isArray(st.props) && st.props.length >= 2) {
          const ch = st.props.find(p => (p.id || '').includes('chair')) || st.props[0];
          const tp = st.props.find(p => p.id !== ch.id && (p.pos?.[1] ?? 0) > 0.4) || st.props[1];
          return {
            chairId: ch.id, chairScreen: st.projectPropScreen(ch.id), chairPos: ch.pos,
            propId: tp.id, propScreen: st.projectPropScreen(tp.id), propPos: tp.pos,
          };
        }
        return null;
      })()`);

      if (dragTargets?.chairScreen && dragTargets?.propScreen) {
        const fbPreDrag = await sampleFb(cdp);
        report.shots.pre_r2_prop_drag = await capturePng(cdp, path.join(opts.outDir, 'pre_r2_prop_drag.png'));
        // Probe seat/backrest offsets (y - 24, y - 42, y - 10, y) so hollow leg gap under COM still hits chair seat!
        for (const dyOff of [-22, -40, -10, 0]) {
          await mouseDrag(
            cdp,
            Math.round(dragTargets.chairScreen.x),
            Math.round(dragTargets.chairScreen.y + dyOff),
            110,
            -25,
            12
          );
          await sleep(350);
          const chkCh = await evalJs(cdp, `(() => {
            const v5 = window.__SIMREADY_V5__ || window.__SIMREADY_V4__;
            if (v5) return v5.getPropPos(${JSON.stringify(dragTargets.chairId)});
            const st = typeof window.__SIM_STATE__ === 'function' ? window.__SIM_STATE__() : window.__SIM_STATE__;
            return Array.isArray(st?.props) ? st.props.find(p => p.id === ${JSON.stringify(dragTargets.chairId)})?.pos : st?.props?.[${JSON.stringify(dragTargets.chairId)}]?.pos;
          })()`);
          if (chkCh && dragTargets.chairPos) {
            const dCh = Math.hypot(chkCh[0] - dragTargets.chairPos[0], chkCh[1] - dragTargets.chairPos[1], chkCh[2] - dragTargets.chairPos[2]);
            if (dCh > 0.15) {
              chairDispM = Number(dCh.toFixed(4));
              break;
            }
          }
        }
        await mouseDrag(cdp, Math.round(dragTargets.propScreen.x), Math.round(dragTargets.propScreen.y), 160, 20, 12);
        await sleep(700);
        const afterDrag = await evalJs(cdp, `(() => {
          const v5 = window.__SIMREADY_V5__ || window.__SIMREADY_V4__;
          if (v5) return { chairPos: v5.getPropPos(${JSON.stringify(dragTargets.chairId)}), propPos: v5.getPropPos(${JSON.stringify(dragTargets.propId)}) };
          const st = typeof window.__SIM_STATE__ === 'function' ? window.__SIM_STATE__() : window.__SIM_STATE__;
          const findP = (id) => Array.isArray(st?.props) ? st.props.find(p => p.id === id)?.pos : st?.props?.[id]?.pos;
          return { chairPos: findP(${JSON.stringify(dragTargets.chairId)}), propPos: findP(${JSON.stringify(dragTargets.propId)}) };
        })()`);
        if (afterDrag?.chairPos && dragTargets.chairPos) {
          chairDispM = Math.max(chairDispM, Number(Math.hypot(
            afterDrag.chairPos[0] - dragTargets.chairPos[0],
            afterDrag.chairPos[1] - dragTargets.chairPos[1],
            afterDrag.chairPos[2] - dragTargets.chairPos[2]
          ).toFixed(4)));
        }
        if (afterDrag?.propPos && dragTargets.propPos) {
          tablePropDispM = Number(Math.hypot(
            afterDrag.propPos[0] - dragTargets.propPos[0],
            afterDrag.propPos[1] - dragTargets.propPos[1],
            afterDrag.propPos[2] - dragTargets.propPos[2]
          ).toFixed(4));
        }
        const fbPostDrag = await sampleFb(cdp);
        report.webglFramebufferDeltas.r2_demos.prop_drag = computeFbDelta(fbPreDrag, fbPostDrag);
        report.shots.r2_prop_drag = await capturePng(cdp, path.join(opts.outDir, 'r2_prop_drag.png'));
      }

      // COM-shift tipping check
      await resetCleanHero();
      const fbPreCom = await sampleFb(cdp);
      report.shots.pre_r2_com_tip = await capturePng(cdp, path.join(opts.outDir, 'pre_r2_com_tip.png'));
      const comRes = await evalJs(cdp, `(async () => {
        const v5 = window.__SIMREADY_V5__ || window.__SIMREADY_V4__;
        if (v5 && typeof v5.setPropParam === 'function') {
          v5.setPropParam('black_kettle', 'com_x', 0.16);
          v5.triggerGravityDrop();
          await new Promise(r => setTimeout(r, 1200));
          return { tested: true, tiltDeg: v5.getPropTiltDeg('black_kettle') || 0 };
        }
        const st = typeof window.__SIM_STATE__ === 'function' ? window.__SIM_STATE__() : window.__SIM_STATE__;
        if (st && typeof st.setPropParam === 'function') {
          st.setPropParam('black_kettle', 'com_x', 0.16);
          if (typeof st.triggerGravityDrop === 'function') st.triggerGravityDrop();
          await new Promise(r => setTimeout(r, 1200));
          const p = Array.isArray(st.props) ? st.props.find(x => x.id === 'black_kettle') : st.props?.black_kettle;
          return { tested: true, tiltDeg: p?.tiltDeg || 0 };
        }
        return { tested: false, tiltDeg: 0 };
      })()`);
      kettleTipDeg = Number((comRes?.tiltDeg || 0).toFixed(2));
      if (comRes?.tested) {
        const fbPostCom = await sampleFb(cdp);
        report.webglFramebufferDeltas.r2_demos.com_tip = computeFbDelta(fbPreCom, fbPostCom);
        report.shots.r2_com_tip = await capturePng(cdp, path.join(opts.outDir, 'r2_com_tip.png'));
      }

      report.r1_interactions = {
        chairDragDispM: chairDispM,
        tablePropDragDispM: tablePropDispM,
        kettleComTipDeg: kettleTipDeg,
        pass: chairDispM > 0.15 && tablePropDispM > 0.20 && kettleTipDeg > 45.0,
      };

      // 5) R2 Feature Probes & Shader Toggles (Franka 7-DOF IK, Cloth, Pour, Stacking, SSR/GTAO)
      //    Each action resets cleanly and captures its own immediate pre_<action> screenshot + gl.readPixels snapshot!
      await loadFresh();
      await clickSelector(cdp, '[data-cam="hero"]');
      await sleep(300);
      const r2BaseState = await evalJs(cdp, PROBE_STATE_JS);

      // Franka 7-DOF IK Probe
      await resetCleanHero();
      const fbPreFranka = await sampleFb(cdp);
      report.shots.pre_r2_franka_ik = await capturePng(cdp, path.join(opts.outDir, 'pre_r2_franka_ik.png'));
      const frankaSel = await clickFirstMatching(cdp, ['[data-action="franka-ik-demo"]', '[data-action="franka-ik"]', '[data-action="robot-ik"]']);
      let frankaMid = null, frankaEnd = null;
      if (frankaSel) {
        await sleep(550);
        frankaMid = await evalJs(cdp, PROBE_STATE_JS);
        const fbPostFranka = await sampleFb(cdp);
        report.webglFramebufferDeltas.r2_demos.franka_ik = computeFbDelta(fbPreFranka, fbPostFranka);
        report.shots.r2_franka_ik = await capturePng(cdp, path.join(opts.outDir, 'r2_franka_ik.png'));
        await sleep(800);
        frankaEnd = await evalJs(cdp, PROBE_STATE_JS);
      }

      // Verlet Cloth Probe
      await resetCleanHero();
      const fbPreCloth = await sampleFb(cdp);
      report.shots.pre_r2_cloth_sim = await capturePng(cdp, path.join(opts.outDir, 'pre_r2_cloth_sim.png'));
      const clothSel = await clickFirstMatching(cdp, ['[data-action="cloth-demo"]', '[data-action="cloth"]', '[data-toggle="cloth"]']);
      let clothAfter = null;
      if (clothSel) {
        await sleep(750);
        clothAfter = await evalJs(cdp, PROBE_STATE_JS);
        const fbPostCloth = await sampleFb(cdp);
        report.webglFramebufferDeltas.r2_demos.cloth_sim = computeFbDelta(fbPreCloth, fbPostCloth);
        report.shots.r2_cloth_sim = await capturePng(cdp, path.join(opts.outDir, 'r2_cloth_sim.png'));
      }

      // Kettle Liquid Pour Probe
      await resetCleanHero();
      const fbPrePour = await sampleFb(cdp);
      report.shots.pre_r2_liquid_pour = await capturePng(cdp, path.join(opts.outDir, 'pre_r2_liquid_pour.png'));
      const pourSel = await clickFirstMatching(cdp, ['[data-action="pour-demo"]', '[data-action="liquid-pour"]', '[data-action="pour"]']);
      let pourAfter = null;
      if (pourSel) {
        await sleep(900);
        pourAfter = await evalJs(cdp, PROBE_STATE_JS);
        const fbPostPour = await sampleFb(cdp);
        report.webglFramebufferDeltas.r2_demos.liquid_pour = computeFbDelta(fbPrePour, fbPostPour);
        report.shots.r2_liquid_pour = await capturePng(cdp, path.join(opts.outDir, 'r2_liquid_pour.png'));
      }

      // SO(3) Stacking / Wall Probe
      await resetCleanHero();
      const fbPreStack = await sampleFb(cdp);
      report.shots.pre_r2_stacking_wall = await capturePng(cdp, path.join(opts.outDir, 'pre_r2_stacking_wall.png'));
      const stackSel = await clickFirstMatching(cdp, ['[data-action="stacking-demo"]', '[data-action="so3-stack-demo"]']);
      let stackAfter = null;
      if (stackSel) {
        await sleep(850);
        stackAfter = await evalJs(cdp, PROBE_STATE_JS);
        const fbPostStack = await sampleFb(cdp);
        report.webglFramebufferDeltas.r2_demos.stacking_wall = computeFbDelta(fbPreStack, fbPostStack);
        report.shots.r2_stacking_wall = await capturePng(cdp, path.join(opts.outDir, 'r2_stacking_wall.png'));
      }

      // SSR & GTAO Shader Toggles (capture OFF vs ON + WebGL gl.readPixels delta)
      await resetCleanHero();
      const ssrSel = await clickFirstMatching(cdp, ['[data-toggle="ssr"]', '[data-shader="ssr"]', '[data-action="toggle-ssr"]']);
      if (ssrSel) {
        await sleep(320);
        const fbSsrOff = await sampleFb(cdp);
        report.shots.r2_ssr_off = await capturePng(cdp, path.join(opts.outDir, 'r2_ssr_off.png'));
        await clickSelector(cdp, ssrSel);
        await sleep(320);
        const fbSsrOn = await sampleFb(cdp);
        report.webglFramebufferDeltas.shader_toggles.ssr_toggle = computeFbDelta(fbSsrOff, fbSsrOn);
        report.shots.r2_ssr_on = await capturePng(cdp, path.join(opts.outDir, 'r2_ssr_on.png'));
      }
      await resetCleanHero();
      const gtaoSel = await clickFirstMatching(cdp, ['[data-toggle="gtao"]', '[data-shader="gtao"]', '[data-action="toggle-gtao"]']);
      if (gtaoSel) {
        await sleep(320);
        const fbGtaoOff = await sampleFb(cdp);
        report.shots.r2_gtao_off = await capturePng(cdp, path.join(opts.outDir, 'r2_gtao_off.png'));
        await clickSelector(cdp, gtaoSel);
        await sleep(320);
        const fbGtaoOn = await sampleFb(cdp);
        report.webglFramebufferDeltas.shader_toggles.gtao_toggle = computeFbDelta(fbGtaoOff, fbGtaoOn);
        report.shots.r2_gtao_on = await capturePng(cdp, path.join(opts.outDir, 'r2_gtao_on.png'));
      }

      const s0 = r2BaseState?.simState || {};
      const q0 = s0.robot?.jointAngles || s0.franka?.jointAngles || [];
      const q1 = frankaMid?.simState?.robot?.jointAngles || frankaMid?.simState?.franka?.jointAngles || [];
      const q2 = frankaEnd?.simState?.robot?.jointAngles || frankaEnd?.simState?.franka?.jointAngles || q1;
      let maxDeltaRad = 0;
      if (Array.isArray(q0) && Array.isArray(q2) && q0.length === 7 && q2.length === 7) {
        for (let i = 0; i < 7; i++) maxDeltaRad = Math.max(maxDeltaRad, Math.abs(q2[i] - q0[i]));
      }
      const robotInfo = frankaEnd?.simState?.robot || frankaEnd?.simState?.franka || s0.robot || s0.franka || {};
      const clothInfo = clothAfter?.simState?.deformables || s0.deformables || {};
      const pourInfo = pourAfter?.simState?.deformables || s0.deformables || {};
      const physInfo = stackAfter?.simState?.physics || s0.physics || {};
      const shaderInfo = s0.shaders || {};

      report.r2_telemetry = {
        window_sim_state: Boolean(r2BaseState?.hasSimState),
        has_legacy_v5_api: Boolean(r2BaseState?.hasLegacyV5Api),
        sim_state_props_count: Array.isArray(s0.props) ? s0.props.length : Object.keys(s0.props || {}).length,
        sim_state_joints_count: Array.isArray(s0.joints) ? s0.joints.length : Object.keys(s0.joints || {}).length,
        sim_state_scene_tris: s0.scene?.totalTriangles ?? null,
        franka_dof: robotInfo.dofCount ?? (Array.isArray(q0) ? q0.length : 0),
        franka_ik_error_m: robotInfo.ikErrorM ?? null,
        franka_max_joint_delta_rad: Number(maxDeltaRad.toFixed(4)),
        franka_button_found: Boolean(frankaSel),
        so3_contacts: physInfo.so3Contacts ?? 0,
        so3_stacking_pairs: physInfo.stackingPairs ?? 0,
        wall_collisions: physInfo.wallCollisions ?? 0,
        cloth_vertices: clothInfo.clothVertices ?? 0,
        cloth_displacement_m: clothInfo.clothDisplacement ?? clothInfo.clothDisplacementSum ?? 0,
        liquid_particles: pourInfo.fluidParticles ?? pourInfo.activeParticles ?? 0,
        shader_flags: {
          ssr: Boolean(shaderInfo.ssr),
          gtao: Boolean(shaderInfo.gtao),
          volumetric: Boolean(shaderInfo.volumetric),
          nanSanitizer: Boolean(shaderInfo.nanSanitizer),
        },
        shader_toggles_found: { ssr: Boolean(ssrSel), gtao: Boolean(gtaoSel) },
      };
    }

    // 6) Mobile 390x844 responsive overflow + HUD audit
    if (opts.blindCapture) {
      await setBlindHudHidden(cdp, false);
    }
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
    await sleep(360);
    const mobileOverflow = await evalJs(cdp, `document.documentElement.scrollWidth > window.innerWidth + 1`);
    const hudMobile = await evalJs(cdp, HUD_AUDIT_JS);
    report.shots.mobile_390 = await capturePng(cdp, path.join(opts.outDir, 'mobile_390.png'));

    report.hud_audit = { desktop: hudDesktop, mobile: hudMobile };

    // 7) Optional direct `file:///` offline bundle verification (with WebGL framebuffer non-blank check)
    if (opts.checkFileUrl) {
      const fExceptions = [];
      const fConsoleErrs = [];
      const fExternalReqs = [];
      const target2Info = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
      const cdp2 = new CDPClient(target2Info.webSocketDebuggerUrl);
      await cdp2.connect();
      await cdp2.send('Page.enable');
      await cdp2.send('Runtime.enable');
      await cdp2.send('Network.enable');
      await cdp2.send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 720, deviceScaleFactor: 1, mobile: false });
      await cdp2.send('Page.addScriptToEvaluateOnNewDocument', { source: INJECT_WEBGL_HOOK_JS });
      cdp2.on('Runtime.exceptionThrown', (p) => fExceptions.push(p.exceptionDetails?.exception?.description || p.exceptionDetails?.text || 'JS Exception'));
      cdp2.on('Runtime.consoleAPICalled', (p) => { if (p.type === 'error') fConsoleErrs.push((p.args || []).map((a) => a.value ?? a.description ?? '').join(' ')); });
      cdp2.on('Network.requestWillBeSent', (p) => {
        const u = p.request?.url || '';
        if (/^https?:\/\//i.test(u)) fExternalReqs.push(u);
      });
      const fileUrl = pathToFileURL(absTarget).href;
      const ld = new Promise((res) => cdp2.on('Page.loadEventFired', res));
      await cdp2.send('Page.navigate', { url: fileUrl });
      await Promise.race([ld, sleep(15000)]);
      await sleep(opts.waitMs);
      const fCheck = await evalJs(cdp2, `(() => {
        const canvases = Array.from(document.querySelectorAll('canvas'));
        const imgs = Array.from(document.querySelectorAll('img'));
        const imgsOk = imgs.every(im => im.complete && im.naturalWidth > 0);
        const fb = window.__EXT_WEBGL__?.sampleFramebuffer ? window.__EXT_WEBGL__.sampleFramebuffer(0) : null;
        return { canvasCount: canvases.length, imgCount: imgs.length, imgsOk, fb };
      })()`);
      const fileFb = stripFbSamples(fCheck?.fb);
      const fileFbNonBlank = Boolean(fileFb && Number(fileFb.stdLuma || 0) > 5.0 && Number(fileFb.nonZeroFrac || 0) > 0.1);
      report.file_url_audit = {
        url: fileUrl,
        exceptions: fExceptions,
        consoleErrors: fConsoleErrs,
        externalRequests: fExternalReqs,
        canvasCount: fCheck?.canvasCount || 0,
        imgsOk: Boolean(fCheck?.imgsOk),
        framebufferSample: fileFb,
        nonBlankWebGL: fileFbNonBlank,
        pass: fExceptions.length === 0 && fConsoleErrs.length === 0 && fExternalReqs.length === 0 && (fCheck?.canvasCount || 0) >= 1 && Boolean(fCheck?.imgsOk) && fileFbNonBlank,
      };
      cdp2.close();
      await fetch(`http://127.0.0.1:${port}/json/close/${target2Info.id}`).catch(() => {});
    }

    const extGl = perfInfo?.extWebgl || {};
    const shaderErrs = extGl.shaderErrors || [];
    const linkErrs = extGl.linkErrors || [];
    const ctxLost = Boolean(extGl.contextLost);

    report.external_webgl_stats = {
      maxDrawCallsPerFrame: extGl.maxDrawCallsPerFrame || 0,
      maxTrianglesPerFrame: extGl.maxTrianglesPerFrame || 0,
      sampledFrames: extGl.sampleFrames || 0,
      framebufferSample: stripFbSamples(initState?.framebuffer),
      freeDragDisabledForOrbit: dragDisabled,
      orbitPropShiftMaxM,
    };

    report.l1_runtime = {
      exceptions,
      consoleErrors,
      shaderErrors: shaderErrs,
      linkErrors: linkErrs,
      webglContextLost: ctxLost,
      externalRequests: externalReqs,
      forbiddenDomTokens: initState?.forbiddenHits || [],
      desktopOverflow: Boolean(perfInfo?.overflow),
      mobileOverflow: Boolean(mobileOverflow),
      canvasCount: perfInfo?.canvasCount || 0,
      canvasSizes: perfInfo?.canvasSizes || [],
      rafFrames: perfInfo?.rafFrames || 0,
      avgFrameMs: perfInfo?.avgFrameMs || 0,
      estFps: perfInfo?.estFps || 0,
      l1Pass:
        exceptions.length === 0 &&
        consoleErrors.length === 0 &&
        shaderErrs.length === 0 &&
        linkErrs.length === 0 &&
        !ctxLost &&
        !perfInfo?.overflow &&
        !mobileOverflow &&
        (perfInfo?.canvasCount || 0) >= 1 &&
        (initState?.forbiddenHits || []).length === 0 &&
        (!opts.strictOffline || externalReqs.length === 0),
    };

    cdp.close();
    await fetch(`http://127.0.0.1:${port}/json/close/${targetInfo.id}`).catch(() => {});
  } finally {
    proc.kill();
    server.close();
    await fs.rm(userDataDir, { recursive: true, force: true }).catch(() => {});
  }

  const outJson = path.join(opts.outDir, 'cdp_eval_r2.json');
  await fs.writeFile(outJson, JSON.stringify(report, null, 2), 'utf8');
  console.log(JSON.stringify({
    outJson,
    l1Pass: report.l1_runtime.l1Pass,
    exceptions: report.l1_runtime.exceptions.length,
    consoleErrors: report.l1_runtime.consoleErrors.length,
    externalReqs: report.l1_runtime.externalRequests.length,
    triangles: report.external_webgl_stats.maxTrianglesPerFrame,
    drawCalls: report.external_webgl_stats.maxDrawCallsPerFrame,
    orbitPropShiftMaxM: report.external_webgl_stats.orbitPropShiftMaxM,
    windowSimState: report.r2_telemetry?.window_sim_state ?? false,
  }, null, 2));
}

run().catch((e) => {
  console.error(e);
  process.exit(1);
});
