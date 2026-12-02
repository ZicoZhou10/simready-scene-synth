import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/RoomEnvironment.js';
import { createShaderPipeline } from '@web_v2/shaders_v2.js';
import { createPhysicsEngine } from '@web_v2/physics_browser_v2.js';
import { createFrankaManipulator } from '@web_v2/franka_ik_v2.js';

// Load compiled SimReady artifacts (works over HTTP and offline file:///)
const [blueprint, annotations, usdaRaw, xmlRaw, rocPreview, rocStats] = await Promise.all([
  fetch('./blueprint_v2.json').then(r => r.json()),
  fetch('./annotations.json').then(r => r.json()),
  fetch('./scene.usda').then(r => r.text()),
  fetch('./scene.xml').then(r => r.text()),
  fetch('./roc_preview.json').then(r => r.json()).catch(() => null),
  fetch('./roc_stats.json').then(r => r.json()).catch(() => null),
]);

if (window.__SIMREADY_PHOTO_DATA_URI__) {
  const pImg = document.getElementById('photoImg');
  const pipImg = document.getElementById('pipImg');
  if (pImg) pImg.src = window.__SIMREADY_PHOTO_DATA_URI__;
  if (pipImg) pipImg.src = window.__SIMREADY_PHOTO_DATA_URI__;
}

const viewport = document.getElementById('viewport');
const canvasWrap = document.getElementById('canvasWrap');
const statusToast = document.getElementById('statusToast');
const rocLegend = document.getElementById('rocLegend');
const dragBadge = document.getElementById('dragBadge');
const photoOverlay = document.getElementById('photoOverlay');
const photoImg = document.getElementById('photoImg');
const wipeHandle = document.getElementById('wipeHandle');
const photoPip = document.getElementById('photoPip');
const topbarEl = document.querySelector('.topbar');
const bottombarEl = document.querySelector('.bottombar');
let chromeTopClearance = 50;

function syncResponsiveChromeOffsets() {
  const vpRect = viewport.getBoundingClientRect();
  const tbRect = topbarEl ? topbarEl.getBoundingClientRect() : null;
  const bbRect = bottombarEl ? bottombarEl.getBoundingClientRect() : null;
  const topClearance = tbRect && tbRect.height > 0 ? Math.max(50, Math.ceil(tbRect.bottom - vpRect.top) + 8) : 50;
  const bottomClearance = bbRect && bbRect.height > 0 ? Math.max(48, Math.ceil(vpRect.bottom - bbRect.top) + 8) : 48;
  chromeTopClearance = topClearance;
  viewport.style.setProperty('--chrome-top', `${topClearance}px`);
  viewport.style.setProperty('--chrome-bottom', `${bottomClearance}px`);
  viewport.style.setProperty('--photo-tag-top', `${Math.max(58, topClearance)}px`);
  return { topClearance, bottomClearance };
}

function setStatus(msg, alert = false) {
  if (statusToast) {
    statusToast.textContent = msg;
    statusToast.classList.toggle('alert', alert);
  }
  syncResponsiveChromeOffsets();
}

// ---------------------------------------------------------------------------
// Inline BufferGeometry Transform & Merge Helpers
// ---------------------------------------------------------------------------
const _m4 = new THREE.Matrix4();
const _euler = new THREE.Euler();
const _quat = new THREE.Quaternion();
const _pos = new THREE.Vector3();
const _scl = new THREE.Vector3();

function transformGeo(geo, px = 0, py = 0, pz = 0, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) {
  const g = geo.clone();
  _pos.set(px, py, pz);
  _euler.set(rx, ry, rz, 'XYZ');
  _quat.setFromEuler(_euler);
  _scl.set(sx, sy, sz);
  _m4.compose(_pos, _quat, _scl);
  g.applyMatrix4(_m4);
  return g;
}

function mergeBufferGeometries(geos) {
  const normGeos = [];
  let totalVerts = 0;
  for (const raw of geos) {
    if (!raw) continue;
    const g = raw.index ? raw.toNonIndexed() : raw.clone();
    if (!g.attributes.normal) g.computeVertexNormals();
    const pos = g.attributes.position;
    if (!pos || pos.count === 0) continue;
    if (!g.attributes.uv) {
      g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(pos.count * 2), 2));
    }
    normGeos.push(g);
    totalVerts += pos.count;
  }
  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  let vOff = 0;
  for (const g of normGeos) {
    const p = g.attributes.position;
    const n = g.attributes.normal;
    const u = g.attributes.uv;
    for (let i = 0; i < p.count; i++) {
      const vi = vOff + i;
      positions[vi * 3] = p.getX(i); positions[vi * 3 + 1] = p.getY(i); positions[vi * 3 + 2] = p.getZ(i);
      normals[vi * 3] = n.getX(i); normals[vi * 3 + 1] = n.getY(i); normals[vi * 3 + 2] = n.getZ(i);
      uvs[vi * 2] = u.getX(i); uvs[vi * 2 + 1] = u.getY(i);
    }
    vOff += p.count;
    g.dispose();
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  out.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  out.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  out.computeBoundingSphere();
  out.computeBoundingBox();
  return out;
}

// ---------------------------------------------------------------------------
// Renderer, Camera, Controls & Shader Pipeline
// ---------------------------------------------------------------------------
const initW = canvasWrap.clientWidth || window.innerWidth;
const initH = canvasWrap.clientHeight || window.innerHeight;
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(initW, initH);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = Number(blueprint.lighting?.exposure ?? 0.94);
renderer.outputColorSpace = THREE.SRGBColorSpace;
canvasWrap.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const heroCam = blueprint.camera_presets.hero;
const camera = new THREE.PerspectiveCamera(heroCam.fov, initW / initH, 0.04, 45);
camera.position.set(...heroCam.position);

const shaderPipeline = createShaderPipeline(renderer, scene, camera, blueprint.lighting, initW, initH, blueprint.room_shell);

const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.035).texture;
scene.environmentIntensity = Number(blueprint.lighting?.env_intensity ?? 0.62);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(...heroCam.target);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 0.35;
controls.maxDistance = 8.0;
controls.update();

// ---------------------------------------------------------------------------
// LightingBuilder (Declarative from blueprint.lighting)
// ---------------------------------------------------------------------------
function hash2(x, y) {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}
function vNoise(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y);
  const fx = x - ix, fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy), b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1), d = hash2(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}
function fbm(x, y, oct = 4) {
  let v = 0, amp = 0.5, f = 1;
  for (let i = 0; i < oct; i++) { v += amp * vNoise(x * f, y * f); f *= 2.02; amp *= 0.5; }
  return v;
}
function makeTex(size, drawFn, rx = 1, ry = 1, srgb = true) {
  const c = document.createElement('canvas'); c.width = size; c.height = size;
  drawFn(c.getContext('2d'), size);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(rx, ry);
  t.anisotropy = renderer.capabilities.getMaxAnisotropy();
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function parseHexRGB(hx, fallback = [210, 210, 205]) {
  if (!hx || typeof hx !== 'string') return fallback;
  const h = hx.replace('#', '');
  if (h.length !== 6) return fallback;
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

// Studio sky backdrop from blueprint.lighting.sky_gradient
const skyCols = blueprint.lighting?.sky_gradient || ['#d8d7cf', '#c8c6bd', '#b5b2a8', '#9d9a90'];
const texStudioSky = makeTex(256, (ctx, s) => {
  const g = ctx.createLinearGradient(0, 0, 0, s);
  for (let i = 0; i < skyCols.length; i++) {
    g.addColorStop(i / Math.max(1, skyCols.length - 1), skyCols[i]);
  }
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, s, s);
  for (let i = 0; i < 400; i++) {
    const x = hash2(i, 4) * s, y = hash2(i, 9) * s;
    ctx.fillStyle = `rgba(255,253,248,${0.015 + hash2(i, 2) * 0.025})`;
    ctx.fillRect(x, y, 16, 8);
  }
}, 1, 1, true);
texStudioSky.wrapS = THREE.ClampToEdgeWrapping;
texStudioSky.wrapT = THREE.ClampToEdgeWrapping;
scene.background = texStudioSky;

for (const lcfg of (blueprint.lighting?.lights || [])) {
  const col = new THREE.Color(lcfg.color_hex || '#ffffff');
  if (lcfg.type === 'hemisphere') {
    const gcol = new THREE.Color(lcfg.ground_color_hex || '#888074');
    scene.add(new THREE.HemisphereLight(col, gcol, lcfg.intensity));
  } else if (lcfg.type === 'directional') {
    const dl = new THREE.DirectionalLight(col, lcfg.intensity);
    if (lcfg.position) dl.position.set(...lcfg.position);
    if (lcfg.target) dl.target.position.set(...lcfg.target);
    dl.castShadow = Boolean(lcfg.cast_shadow);
    if (dl.castShadow) {
      dl.shadow.mapSize.set(2048, 2048);
      dl.shadow.bias = -0.00035;
      dl.shadow.normalBias = 0.016;
      dl.shadow.camera.near = 0.4;
      dl.shadow.camera.far = 9.5;
      dl.shadow.camera.left = -2.8;
      dl.shadow.camera.right = 3.0;
      dl.shadow.camera.top = 2.6;
      dl.shadow.camera.bottom = -1.8;
    }
    scene.add(dl);
    scene.add(dl.target);
  } else if (lcfg.type === 'point') {
    const pl = new THREE.PointLight(col, lcfg.intensity, lcfg.distance || 8.0, lcfg.decay || 1.5);
    if (lcfg.position) pl.position.set(...lcfg.position);
    pl.castShadow = false;
    scene.add(pl);
  }
}

// ---------------------------------------------------------------------------
// TextureFactory (Procedural Textures Driven by blueprint.materials[].texture_graph)
// ---------------------------------------------------------------------------
function buildMaterialTextures(matSpec) {
  const tg = matSpec.texture_graph || { recipe: 'solid', scale_uv: [1, 1], seed: 1, primary_hex: matSpec.base_color };
  const recipe = tg.recipe || 'solid';
  const [rx, ry] = tg.scale_uv || [1, 1];
  const [pr, pg, pb] = parseHexRGB(tg.primary_hex || matSpec.base_color);
  const [vr, vg, vb] = parseHexRGB(tg.vein_hex || '#787670', [120, 118, 112]);
  const sd = (tg.seed || 1) * 0.13;

  let map = null, bumpMap = null, roughnessMap = null;

  if (recipe === 'marble_tile') {
    map = makeTex(512, (ctx, s) => {
      const img = ctx.createImageData(s, s);
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const tx = Math.floor(x / 256), ty = Math.floor(y / 256);
          const offX = tx * 3.7 + ty * 1.9 + sd, offY = ty * 4.3 + tx * 2.1 + sd;
          const nx = (x % 256) / 256, ny = (y % 256) / 256;
          const cloud = fbm(nx * 3.2 + offX, ny * 3.2 + offY, 4);
          const warp = fbm(nx * 4.8 + offX * 1.3, ny * 4.8 + offY * 1.1, 3);
          const veinField = Math.abs(Math.sin((nx * 2.4 + ny * 1.8 + warp * 1.55) * Math.PI));
          const vein = Math.pow(1.0 - veinField, 17.0) * 0.32;
          const tileTone = (hash2(tx * 11, ty * 17) - 0.5) * 8;
          const gain = 0.86 + cloud * 0.16 + tileTone / 255.0;
          const i = (y * s + x) * 4;
          img.data[i] = Math.max(40, Math.min(235, Math.round(pr * gain * (1 - vein) + vr * vein)));
          img.data[i + 1] = Math.max(40, Math.min(235, Math.round(pg * gain * (1 - vein) + vg * vein)));
          img.data[i + 2] = Math.max(40, Math.min(235, Math.round(pb * gain * (1 - vein) + vb * vein)));
          img.data[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
      ctx.strokeStyle = 'rgba(104, 102, 95, 0.65)'; ctx.lineWidth = 1.8;
      ctx.strokeRect(1, 1, 254, 254); ctx.strokeRect(257, 1, 254, 254);
      ctx.strokeRect(1, 257, 254, 254); ctx.strokeRect(257, 257, 254, 254);
    }, rx, ry);
    roughnessMap = makeTex(256, (ctx, s) => {
      ctx.fillStyle = '#bcbcbc'; ctx.fillRect(0, 0, s, s);
      for (let i = 0; i < 600; i++) {
        const x = hash2(i, 3) * s, y = hash2(i, 9) * s;
        ctx.fillStyle = `rgba(148,148,148,${0.08 + hash2(i, 5) * 0.12})`;
        ctx.beginPath(); ctx.arc(x, y, 4 + hash2(i, 7) * 14, 0, Math.PI * 2); ctx.fill();
      }
      ctx.strokeStyle = '#f4f4f4'; ctx.lineWidth = 2;
      ctx.strokeRect(1, 1, 126, 126); ctx.strokeRect(129, 1, 126, 126);
      ctx.strokeRect(1, 129, 126, 126); ctx.strokeRect(129, 129, 126, 126);
    }, rx, ry, false);
  } else if (recipe === 'grey_veined_marble' || recipe === 'carrara_marble') {
    const isCarrara = recipe === 'carrara_marble';
    map = makeTex(512, (ctx, s) => {
      const img = ctx.createImageData(s, s);
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const nx = x / s, ny = y / s;
          const w = fbm(nx * 3.6 + sd, ny * 3.2 + sd, 4);
          const v1 = Math.pow(1.0 - Math.abs(Math.sin((nx * 1.5 - ny * 1.25 + w * 1.35) * Math.PI)), isCarrara ? 14.0 : 22.0);
          const v2 = Math.pow(1.0 - Math.abs(Math.sin((nx * 2.7 + ny * 1.8 + w * 1.05) * Math.PI)), isCarrara ? 20.0 : 28.0) * 0.35;
          const vMix = Math.min(0.65, (v1 + v2) * (isCarrara ? 0.32 : 0.42));
          const base = 0.90 + fbm(nx * 2.8, ny * 2.8, 3) * 0.10;
          const i = (y * s + x) * 4;
          img.data[i] = Math.max(40, Math.min(245, Math.round(pr * base * (1 - vMix) + vr * vMix)));
          img.data[i + 1] = Math.max(40, Math.min(245, Math.round(pg * base * (1 - vMix) + vg * vMix)));
          img.data[i + 2] = Math.max(40, Math.min(245, Math.round(pb * base * (1 - vMix) + vb * vMix)));
          img.data[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    }, rx, ry);
  } else if (recipe === 'charcoal_stone') {
    map = makeTex(256, (ctx, s) => {
      const img = ctx.createImageData(s, s);
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const v = fbm(x / 42 + sd, y / 42, 4);
          const g = 0.85 + v * 0.35 + (hash2(x, y) - 0.5) * 0.08;
          const i = (y * s + x) * 4;
          img.data[i] = Math.min(255, Math.round(pr * g));
          img.data[i + 1] = Math.min(255, Math.round(pg * g));
          img.data[i + 2] = Math.min(255, Math.round(pb * g));
          img.data[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    }, rx, ry);
  } else if (recipe === 'white_lacquer' || recipe === 'cabinet_back') {
    map = makeTex(256, (ctx, s) => {
      const img = ctx.createImageData(s, s);
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const v = fbm(x / 28 + sd, y / 28, 3) * 0.05 + (y / s) * 0.03 + (hash2(x, y) - 0.5) * 0.028;
          const g = 0.94 + v;
          const i = (y * s + x) * 4;
          img.data[i] = Math.min(248, Math.round(pr * g));
          img.data[i + 1] = Math.min(248, Math.round(pg * g));
          img.data[i + 2] = Math.min(245, Math.round(pb * g));
          img.data[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
      if (recipe === 'cabinet_back') {
        ctx.strokeStyle = 'rgba(205, 202, 194, 0.40)'; ctx.lineWidth = 1.5;
        ctx.strokeRect(4, 4, s - 8, s - 8);
      }
    }, rx, ry);
  } else if (recipe === 'tufted_velvet') {
    map = makeTex(256, (ctx, s) => {
      ctx.fillStyle = `rgb(${pr},${pg},${pb})`; ctx.fillRect(0, 0, s, s);
      for (let y = 0; y < s; y += 2) {
        for (let x = 0; x < s; x += 2) {
          const n = (fbm(x / 36, y / 36, 3) - 0.5) * 14 + (hash2(x, y) - 0.5) * 5;
          ctx.fillStyle = `rgb(${Math.max(20, Math.min(220, Math.round(pr + n)))},${Math.max(20, Math.min(220, Math.round(pg + n)))},${Math.max(20, Math.min(220, Math.round(pb + n)))})`;
          ctx.fillRect(x, y, 2, 2);
        }
      }
      ctx.strokeStyle = 'rgba(14, 15, 18, 0.52)'; ctx.lineWidth = 1.8;
      for (const gx of [s * 0.33, s * 0.67]) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, s); ctx.stroke(); }
      for (const gy of [s * 0.35, s * 0.68]) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(s, gy); ctx.stroke(); }
      for (const gx of [s * 0.33, s * 0.67]) {
        for (const gy of [s * 0.35, s * 0.68]) {
          const g = ctx.createRadialGradient(gx, gy, 1, gx, gy, 14);
          g.addColorStop(0, 'rgba(10,11,14,0.82)'); g.addColorStop(1, 'rgba(10,11,14,0)');
          ctx.fillStyle = g; ctx.beginPath(); ctx.arc(gx, gy, 14, 0, Math.PI * 2); ctx.fill();
        }
      }
    }, rx, ry);
    bumpMap = makeTex(256, (ctx, s) => {
      ctx.fillStyle = '#bcbcbc'; ctx.fillRect(0, 0, s, s);
      ctx.strokeStyle = '#525252'; ctx.lineWidth = 4;
      for (const gx of [s * 0.33, s * 0.67]) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, s); ctx.stroke(); }
      for (const gy of [s * 0.35, s * 0.68]) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(s, gy); ctx.stroke(); }
      for (const gx of [s * 0.33, s * 0.67]) {
        for (const gy of [s * 0.35, s * 0.68]) {
          const g = ctx.createRadialGradient(gx, gy, 2, gx, gy, 18);
          g.addColorStop(0, '#181818'); g.addColorStop(1, '#bcbcbc');
          ctx.fillStyle = g; ctx.beginPath(); ctx.arc(gx, gy, 18, 0, Math.PI * 2); ctx.fill();
        }
      }
    }, rx, ry, false);
  } else if (recipe === 'cream_leather') {
    map = makeTex(256, (ctx, s) => {
      const img = ctx.createImageData(s, s);
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const v = (fbm(x / 52, y / 52, 3) - 0.5) * 10 + (hash2(x, y) - 0.5) * 4;
          const i = (y * s + x) * 4;
          img.data[i] = Math.min(255, Math.max(20, Math.round(pr + v)));
          img.data[i + 1] = Math.min(255, Math.max(20, Math.round(pg + v)));
          img.data[i + 2] = Math.min(255, Math.max(20, Math.round(pb + v)));
          img.data[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    }, rx, ry);
    bumpMap = makeTex(256, (ctx, s) => {
      const img = ctx.createImageData(s, s);
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const grain = fbm(x / 6, y / 6, 3) * 48 + fbm(x / 28, y / 28, 2) * 30;
          const lum = Math.max(80, Math.min(220, Math.round(132 + grain - 36)));
          const i = (y * s + x) * 4;
          img.data[i] = lum; img.data[i + 1] = lum; img.data[i + 2] = lum; img.data[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    }, 3, 3, false);
  } else if (recipe === 'wool_knit') {
    map = makeTex(256, (ctx, s) => {
      ctx.fillStyle = `rgb(${pr},${pg},${pb})`; ctx.fillRect(0, 0, s, s);
      for (let y = 0; y < s; y += 3) {
        for (let x = 0; x < s; x += 3) {
          const w = ((x + y) % 6 === 0) ? 7 : -4;
          const n = (fbm(x / 28, y / 28, 3) - 0.5) * 12 + w;
          ctx.fillStyle = `rgb(${Math.max(15, Math.round(pr + n))},${Math.max(15, Math.round(pg + n))},${Math.max(15, Math.round(pb + n))})`;
          ctx.fillRect(x, y, 3, 3);
        }
      }
    }, rx, ry);
    bumpMap = map;
  } else if (recipe === 'woven_jute') {
    map = makeTex(256, (ctx, s) => {
      const cx = s / 2, cy = s / 2;
      ctx.fillStyle = `rgb(${pr},${pg},${pb})`; ctx.fillRect(0, 0, s, s);
      for (let r = 8; r < s * 0.5; r += 4) {
        ctx.strokeStyle = (r % 8 === 0) ? 'rgba(104,93,82,0.65)' : 'rgba(28,24,20,0.75)';
        ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
      }
      for (let a = 0; a < 72; a++) {
        const ang = (a / 72) * Math.PI * 2;
        ctx.strokeStyle = 'rgba(20,18,16,0.30)'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(ang) * s * 0.5, cy + Math.sin(ang) * s * 0.5); ctx.stroke();
      }
    }, rx, ry);
  } else if (recipe === 'plaster') {
    map = makeTex(256, (ctx, s) => {
      const img = ctx.createImageData(s, s);
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const v = (fbm(x / 18 + sd, y / 18, 3) - 0.5) * 14 + (hash2(x, y) - 0.5) * 6.0;
          const i = (y * s + x) * 4;
          img.data[i] = Math.min(250, Math.max(25, Math.round(pr + v)));
          img.data[i + 1] = Math.min(250, Math.max(25, Math.round(pg + v)));
          img.data[i + 2] = Math.min(250, Math.max(25, Math.round(pb + v)));
          img.data[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    }, rx, ry);
  } else if (recipe === 'ceiling_ao') {
    map = makeTex(512, (ctx, s) => {
      ctx.fillStyle = `rgb(${pr},${pg},${pb})`; ctx.fillRect(0, 0, s, s);
      for (let i = 0; i < 900; i++) {
        const x = hash2(i, 2) * s, y = hash2(i, 5) * s;
        ctx.fillStyle = `rgba(195,188,176,${0.04 + hash2(i, 8) * 0.05})`;
        ctx.fillRect(x, y, 8, 8);
      }
      for (const [x0, y0, x1, y1] of [[0, 0, 0, s * 0.20], [0, s, 0, s * 0.82], [0, 0, s * 0.18, 0], [s, 0, s * 0.82, 0]]) {
        const g = ctx.createLinearGradient(x0, y0, x1, y1);
        g.addColorStop(0, 'rgba(64,58,48,0.24)'); g.addColorStop(1, 'rgba(64,58,48,0)');
        ctx.fillStyle = g; ctx.fillRect(0, 0, s, s);
      }
      ctx.save();
      ctx.translate(s * 0.48, s * 0.34);
      ctx.rotate(0.06);
      const gl = ctx.createLinearGradient(-s * 0.10, 0, s * 0.10, 0);
      gl.addColorStop(0, 'rgba(255,253,245,0)');
      gl.addColorStop(0.50, 'rgba(255,254,248,0.40)');
      gl.addColorStop(1, 'rgba(255,253,245,0)');
      ctx.fillStyle = gl;
      ctx.fillRect(-s * 0.10, -s * 0.32, s * 0.20, s * 0.54);
      ctx.restore();
    }, 1, 1);
  } else if (recipe === 'shutter_slats') {
    map = makeTex(256, (ctx, s) => {
      ctx.fillStyle = '#24272b'; ctx.fillRect(0, 0, s, s);
      const slats = 18, sh = s / slats;
      for (let k = 0; k < slats; k++) {
        const y0 = k * sh;
        const g = ctx.createLinearGradient(0, y0, 0, y0 + sh);
        g.addColorStop(0, '#44484e'); g.addColorStop(0.55, '#30343a'); g.addColorStop(1, '#202328');
        ctx.fillStyle = g; ctx.fillRect(0, y0 + 1, s, sh - 2.4);
        ctx.fillStyle = 'rgba(255, 255, 250, 0.92)';
        for (let dx = 8; dx < s - 8; dx += 16) ctx.fillRect(dx, y0 + sh - 1.5, 6.5, 1.3);
      }
    }, 1, 1);
  } else if (recipe === 'cooktop_rings') {
    map = makeTex(256, (ctx, s) => {
      ctx.fillStyle = '#191c20'; ctx.fillRect(0, 0, s, s);
      ctx.strokeStyle = 'rgba(180,188,200,0.44)'; ctx.lineWidth = 2.5;
      for (const [bx, by, br] of [[76, 76, 42], [180, 76, 36], [76, 178, 34], [180, 178, 46]]) {
        ctx.beginPath(); ctx.arc(bx, by, br, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(bx - 8, by); ctx.lineTo(bx + 8, by); ctx.moveTo(bx, by - 8); ctx.lineTo(bx, by + 8); ctx.stroke();
      }
      ctx.fillStyle = 'rgba(220,60,60,0.65)';
      ctx.fillRect(92, 236, 72, 4);
    }, 1, 1);
  } else if (recipe === 'framed_art') {
    map = makeTex(256, (ctx, s) => {
      ctx.fillStyle = '#e8e3d9'; ctx.fillRect(0, 0, s, s);
      ctx.fillStyle = '#d4cec2'; ctx.fillRect(18, 18, s - 36, s - 36);
      ctx.fillStyle = '#3d4147'; ctx.beginPath(); ctx.arc(s * 0.42, s * 0.46, 56, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#8b6f52'; ctx.beginPath(); ctx.arc(s * 0.62, s * 0.58, 38, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#1f2226'; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(42, s * 0.72); ctx.lineTo(s - 42, s * 0.28); ctx.stroke();
    }, 1, 1);
  } else if (recipe === 'wood_slat') {
    map = makeTex(256, (ctx, s) => {
      const img = ctx.createImageData(s, s);
      for (let y = 0; y < s; y++) {
        for (let x = 0; x < s; x++) {
          const grain = Math.sin(y * 0.14 + fbm(x / 18, y / 80, 3) * 5.0) * 14 + fbm(x / 32, y / 64, 3) * 16;
          const base = 112 + grain;
          const i = (y * s + x) * 4;
          img.data[i] = Math.max(48, Math.min(180, Math.round(base * 1.12)));
          img.data[i + 1] = Math.max(38, Math.min(150, Math.round(base * 0.90)));
          img.data[i + 2] = Math.max(30, Math.min(125, Math.round(base * 0.70)));
          img.data[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    }, rx, ry);
  } else if (recipe === 'ac_led') {
    map = makeTex(128, (ctx, s) => {
      ctx.fillStyle = '#f2f3f0'; ctx.fillRect(0, 0, s, s);
      ctx.fillStyle = '#a8d8ff'; ctx.font = 'bold 54px Consolas, monospace'; ctx.textAlign = 'center';
      ctx.fillText('25', s / 2, s * 0.68);
    }, 1, 1);
  }
  return { map, bumpMap, roughnessMap };
}

const matMap = {};
for (const [matId, matSpec] of Object.entries(blueprint.materials || {})) {
  const { map, bumpMap, roughnessMap } = buildMaterialTextures(matSpec);
  const usePhysical = Boolean(
    (matSpec.clearcoat && matSpec.clearcoat > 0) ||
    (matSpec.sheen && matSpec.sheen > 0) ||
    (matSpec.transmission && matSpec.transmission > 0) ||
    (matSpec.opacity !== undefined && matSpec.opacity < 0.99)
  );
  const opts = {
    roughness: Number(matSpec.roughness ?? 0.5),
    metalness: Number(matSpec.metalness ?? 0.0),
    side: matSpec.double_sided ? THREE.DoubleSide : THREE.FrontSide,
  };
  if (map) {
    opts.map = map;
  } else {
    opts.color = new THREE.Color(matSpec.base_color);
  }
  if (bumpMap) {
    opts.bumpMap = bumpMap;
    opts.bumpScale = Number(matSpec.texture_graph?.bump_strength ?? 0.004);
  }
  if (roughnessMap) opts.roughnessMap = roughnessMap;
  if (matSpec.opacity !== undefined && matSpec.opacity < 0.99) {
    opts.transparent = true;
    opts.opacity = Number(matSpec.opacity);
    opts.depthWrite = false;
  }
  if (usePhysical) {
    if (matSpec.clearcoat) {
      opts.clearcoat = Number(matSpec.clearcoat);
      opts.clearcoatRoughness = Number(matSpec.clearcoat_roughness ?? 0.15);
    }
    if (matSpec.sheen) {
      opts.sheen = Number(matSpec.sheen);
      opts.sheenRoughness = 0.65;
      if (matSpec.sheen_color) opts.sheenColor = new THREE.Color(matSpec.sheen_color);
    }
  }
  const m = usePhysical ? new THREE.MeshPhysicalMaterial(opts) : new THREE.MeshStandardMaterial(opts);
  shaderPipeline.applyMaterialHooks(m, matSpec);
  matMap[matId] = m;
}

const texCoveAO = makeTex(128, (ctx, s) => {
  const g = ctx.createLinearGradient(0, 0, 0, s);
  g.addColorStop(0.0, 'rgba(42, 36, 28, 0.24)');
  g.addColorStop(0.45, 'rgba(42, 36, 28, 0.08)');
  g.addColorStop(1.0, 'rgba(42, 36, 28, 0.0)');
  ctx.fillStyle = g; ctx.fillRect(0, 0, s, s);
}, 1, 1, false);
const coveAoMat = new THREE.MeshBasicMaterial({ map: texCoveAO, transparent: true, depthWrite: false, side: THREE.DoubleSide });

const texAO = makeTex(128, (ctx, s) => {
  const g = ctx.createRadialGradient(s / 2, s / 2, 4, s / 2, s / 2, s / 2);
  g.addColorStop(0, 'rgba(0,0,0,0.40)'); g.addColorStop(0.6, 'rgba(0,0,0,0.14)'); g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g; ctx.fillRect(0, 0, s, s);
}, 1, 1, false);
const aoMat = new THREE.MeshBasicMaterial({ map: texAO, transparent: true, depthWrite: false });

const SEMANTIC_COLORS = {
  floor: 0x475569, architectural_wall: 0x64748b, dining_table: 0x8b5cf6, sectional_sofa: 0xf59e0b,
  kitchen_cabinetry: 0x0ea5e9, refrigerator_door: 0x0284c7, cabinet_door: 0x38bdf8, cabinet_drawer: 0xec4899,
  oven_door: 0xf97316, faucet_handle: 0x14b8a6, trash_bin: 0x94a3b8, trash_bin_lid: 0x22d3ee,
  window: 0x334155, window_sash: 0x60a5fa, window_shutter: 0x818cf8, air_conditioner: 0x67e8f9, ac_louver: 0x06b6d4,
  dining_chair: 0x10b981, placemat: 0xd97706, floral_vase: 0xe11d48, toaster: 0xef4444,
  electric_kettle: 0xf43f5e, glass_jar: 0x3b82f6, potted_plant: 0x84cc16, throw_blanket: 0xa855f7, sofa_cushion: 0xc084fc,
  workbench: 0x0284c7, tool_drawer: 0xec4899, access_hatch: 0xf97316, locker_door: 0x38bdf8,
  power_tool: 0xf43f5e, soldering_iron: 0xef4444, servo_block: 0x10b981, calibration_tray: 0xd97706,
  oil_dispenser: 0x06b6d4, drip_cup: 0x14b8a6, oscilloscope_cover: 0x3b82f6, bench_cloth: 0xa855f7,
  fume_hood: 0x0ea5e9, fume_hood_sash: 0x22d3ee, lab_bench: 0x8b5cf6, centrifuge: 0x67e8f9,
  reagent_jug: 0xf43f5e, flask: 0xe11d48, hotplate: 0xef4444, beaker: 0x3b82f6,
  vial_rack: 0x10b981, spill_towel: 0xa855f7,
  pallet_rack: 0x0284c7, sliding_bin: 0xec4899, safety_gate: 0xf97316, packing_table: 0x8b5cf6,
  tote_crate: 0x10b981, shrink_gun: 0xef4444, parcel: 0xd97706, jerrycan: 0xf43f5e,
  scanner_prism: 0x3b82f6, packing_tarp: 0xa855f7,
  pharmacy_cart: 0x0ea5e9, med_drawer: 0xec4899, lockbox_door: 0x38bdf8, sharps_flap: 0xf97316,
  saline_pitcher: 0xf43f5e, autoclave_tray: 0xef4444, glass_ampoule: 0x3b82f6, pill_bottle: 0x10b981,
  sterile_drape: 0xa855f7,
  credenza: 0x8b5cf6, bar_cabinet: 0x0284c7, bar_flap: 0xf97316, ceramic_teapot: 0xf43f5e,
  teacup: 0xe11d48, candle_warmer: 0xef4444, crystal_decanter: 0x3b82f6, serving_tray: 0xd97706,
  espresso_mug: 0x10b981, armchair: 0x14b8a6,
};
const SEM_MAT_CACHE = {};
function getSemMat(semClass) {
  const key = String(semClass || 'unknown');
  if (!SEM_MAT_CACHE[key]) {
    let colorVal = SEMANTIC_COLORS[key];
    let mat;
    if (colorVal !== undefined) {
      mat = new THREE.MeshBasicMaterial({ color: colorVal });
    } else {
      let h = 2166136261;
      for (let i = 0; i < key.length; i++) {
        h ^= key.charCodeAt(i);
        h = Math.imul(h, 16777619);
      }
      const hue = ((h >>> 0) % 360) / 360;
      const sat = 0.62 + (((h >>> 8) % 25) / 100);
      const lit = 0.48 + (((h >>> 16) % 16) / 100);
      const col = new THREE.Color().setHSL(hue, sat, lit);
      mat = new THREE.MeshBasicMaterial({ color: col });
    }
    SEM_MAT_CACHE[key] = mat;
  }
  return SEM_MAT_CACHE[key];
}

const visualMeshes = [];
const clickableJointMeshes = [];
const clickablePropMeshes = [];
const dynamicColliders = [];
const affordanceGroup = new THREE.Group(); affordanceGroup.visible = false; scene.add(affordanceGroup);
const rocGroup = new THREE.Group(); rocGroup.visible = false; scene.add(rocGroup);
const decorGroup = new THREE.Group(); scene.add(decorGroup);
const ceilingGroup = new THREE.Group(); decorGroup.add(ceilingGroup);

function regVis(mesh, semClass, jointId = null, propId = null) {
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.userData.origMat = mesh.material;
  mesh.userData.semMat = getSemMat(semClass);
  visualMeshes.push(mesh);
  if (jointId) {
    mesh.userData.jointId = jointId;
    clickableJointMeshes.push(mesh);
  }
  if (propId) {
    mesh.userData.propId = propId;
    clickablePropMeshes.push(mesh);
  }
  return mesh;
}

function regInstanced(inst, semClass, propId = null, castShadow = false) {
  inst.castShadow = castShadow;
  inst.receiveShadow = true;
  inst.instanceMatrix.needsUpdate = true;
  if (inst.instanceColor) {
    inst.instanceColor.needsUpdate = true;
    inst.userData.origColors = new Float32Array(inst.instanceColor.array);
    inst.userData.whiteColors = new Float32Array(inst.instanceColor.array.length).fill(1.0);
  }
  inst.computeBoundingBox();
  inst.computeBoundingSphere();
  inst.userData.origMat = inst.material;
  inst.userData.semMat = getSemMat(semClass);
  visualMeshes.push(inst);
  if (propId) {
    inst.userData.propId = propId;
    clickablePropMeshes.push(inst);
  }
  return inst;
}

class MaterialBatch {
  constructor() { this.buckets = new Map(); }
  add(mat, geo, px = 0, py = 0, pz = 0, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) {
    const tg = (px || py || pz || rx || ry || rz || sx !== 1 || sy !== 1 || sz !== 1)
      ? transformGeo(geo, px, py, pz, rx, ry, rz, sx, sy, sz)
      : geo.clone();
    if (!this.buckets.has(mat)) this.buckets.set(mat, []);
    this.buckets.get(mat).push(tg);
  }
  flush(parent, semClass, jointId = null, propId = null, castShadow = true) {
    const meshes = [];
    for (const [mat, geos] of this.buckets.entries()) {
      const merged = mergeBufferGeometries(geos);
      const m = regVis(new THREE.Mesh(merged, mat), semClass, jointId, propId);
      m.castShadow = castShadow;
      parent.add(m);
      meshes.push(m);
    }
    return meshes;
  }
}

function addColliderVisuals(parent, colliders, colorHex = 0x22d3ee) {
  const grp = new THREE.Group();
  for (const col of (colliders || [])) {
    let geo;
    if (col.shape === 'box') geo = new THREE.BoxGeometry(...col.size);
    else if (col.shape === 'cylinder') geo = new THREE.CylinderGeometry(col.radius, col.radius, col.height, 20);
    else geo = new THREE.SphereGeometry(col.radius, 16, 14);
    const fill = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity: 0.16, depthWrite: false }));
    fill.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: colorHex })));
    fill.position.set(...col.local_pos);
    if (col.local_rot_deg) {
      fill.rotation.set(
        THREE.MathUtils.degToRad(col.local_rot_deg[0]),
        THREE.MathUtils.degToRad(col.local_rot_deg[1]),
        THREE.MathUtils.degToRad(col.local_rot_deg[2])
      );
    }
    grp.add(fill);
  }
  parent.add(grp);
  return grp;
}

// ---------------------------------------------------------------------------
// AstGeometryBuilder — Supports ALL 9 Procedural AST Primitives (Zero Hardcoding)
// ---------------------------------------------------------------------------
function makeRoundedRectShape(w, h, r) {
  const s = new THREE.Shape();
  const hw = w * 0.5, hh = h * 0.5;
  const cr = Math.min(r, hw * 0.95, hh * 0.95);
  s.moveTo(-hw + cr, -hh);
  s.lineTo(hw - cr, -hh); s.quadraticCurveTo(hw, -hh, hw, -hh + cr);
  s.lineTo(hw, hh - cr); s.quadraticCurveTo(hw, hh, hw - cr, hh);
  s.lineTo(-hw + cr, hh); s.quadraticCurveTo(-hw, hh, -hw, hh - cr);
  s.lineTo(-hw, -hh + cr); s.quadraticCurveTo(-hw, -hh, -hw + cr, -hh);
  return s;
}

function buildPrimitiveGeo(g) {
  if (g.type === 'box') {
    const seg = g.segments || [1, 1, 1];
    return new THREE.BoxGeometry(g.size[0], g.size[1], g.size[2], seg[0], seg[1], seg[2]);
  }
  if (g.type === 'cylinder') {
    const radSeg = Math.max(28, Number(g.radial_segments || 18));
    return new THREE.CylinderGeometry(
      g.radius_top, g.radius_bottom, g.height,
      radSeg, 1,
      Boolean(g.open_ended),
      g.theta_start ?? 0, g.theta_length ?? Math.PI * 2
    );
  }
  if (g.type === 'sphere') {
    const wSeg = Math.max(18, Number(g.width_segments || 12));
    const hSeg = Math.max(14, Number(g.height_segments || 10));
    return new THREE.SphereGeometry(g.radius, wSeg, hSeg);
  }
  if (g.type === 'lathe') {
    const pts = g.profile_rz.map(([r, y]) => new THREE.Vector2(r, y));
    const segs = Math.max(48, Number(g.segments || 24));
    return new THREE.LatheGeometry(pts, segs, g.phi_start ?? 0, g.phi_length ?? Math.PI * 2);
  }
  if (g.type === 'extrude') {
    let shape;
    if (g.shape_kind === 'rounded_rect') {
      const rr = g.rounded_rect;
      shape = makeRoundedRectShape(rr.w, rr.h, rr.r);
    } else {
      shape = new THREE.Shape();
      const pts = g.points_2d || [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]];
      shape.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) shape.lineTo(pts[i][0], pts[i][1]);
      shape.closePath();
    }
    const bev = g.bevel || {};
    return new THREE.ExtrudeGeometry(shape, {
      depth: g.depth,
      curveSegments: Math.min(12, Number(g.curve_segments || 12)),
      bevelEnabled: Boolean(bev.enabled),
      bevelThickness: bev.thickness || 0,
      bevelSize: bev.size || 0,
      bevelSegments: bev.segments || 2,
    });
  }
  if (g.type === 'tube') {
    const curve = new THREE.CatmullRomCurve3(g.path_points.map(p => new THREE.Vector3(...p)));
    const tubSeg = Math.max(48, Number(g.tubular_segments || 20));
    const radSeg = Math.max(24, Number(g.radial_segments || 8));
    return new THREE.TubeGeometry(curve, tubSeg, g.radius, radSeg, Boolean(g.closed));
  }
  if (g.type === 'deform') {
    const geo = buildPrimitiveGeo(g.base);
    const pos = geo.attributes.position;
    const uv = geo.attributes.uv;
    const op = g.deform_op;
    const prm = g.params || {};
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      if (op === 'tufted_chair_back') {
        const yn = (y + 0.1925) / 0.385;
        const taper = 1.0 - 0.10 * Math.pow(Math.max(0, yn - 0.35) / 0.65, 1.5);
        x *= taper;
        const xn = x / 0.2125;
        const edgeR = Math.max(Math.abs(xn), Math.abs(y / 0.1925));
        const roundCorner = Math.max(0, Math.hypot(Math.max(0, Math.abs(xn) - 0.55) / 0.45, Math.max(0, Math.abs(y / 0.1925) - 0.55) / 0.45) - 0.4);
        const edgePinch = 1.0 - 0.42 * Math.pow(Math.min(1.0, edgeR), 3.0) - 0.22 * Math.min(1.0, roundCorner);
        z *= Math.max(0.28, edgePinch);
        const cradle = (prm.cradle_depth ?? 0.044) * (xn * xn);
        z += cradle;
        if (z > cradle + 0.003 && Math.abs(xn) < 0.88 && Math.abs(y) < 0.165) {
          const colWave = Math.abs(Math.sin((xn + 0.33) * Math.PI * 1.5));
          const rowWave = Math.abs(Math.sin((yn - 0.15) * Math.PI * 1.45));
          const dome = (prm.tuft_dome ?? 0.012) * Math.pow(colWave * rowWave, 0.65);
          let dimple = 0;
          for (const tx of [-0.068, 0.068]) {
            for (const ty of [-0.052, 0.056]) {
              const dx = x - tx;
              const dy = y - ty;
              dimple += (prm.dimple_depth ?? 0.008) * Math.exp(-(dx * dx + dy * dy) / 0.00045);
            }
          }
          z += dome - dimple;
        }
        uv.setXY(i, x / 0.42 + 0.5, y / 0.38 + 0.5);
      } else if (op === 's_folded_throw') {
        y += 0.042;
        const xn = x / 0.08, zn = z / 0.17, yn = Math.max(0, Math.min(1, y / 0.084));
        const wy = (yn - 0.48) / 0.16;
        const waist = 1.0 - (prm.waist_pinch ?? 0.14) * Math.exp(-(wy * wy));
        x *= waist * (1.0 - 0.12 * zn * zn);
        z += 0.018 * Math.sin(yn * Math.PI) * (1.0 - 0.3 * xn * xn);
        y += (prm.fold_amp ?? 0.008) * Math.sin(zn * 4.5) * Math.sin(yn * Math.PI);
      } else if (op === 'pinched_pillow') {
        y += 0.055;
        const xn = x / 0.075, zn = z / 0.15, yn = y / 0.11;
        const puff = (prm.crown_puff ?? 0.015) * Math.cos(xn * Math.PI * 0.5) * Math.cos(zn * Math.PI * 0.5);
        if (yn > 0.5) y += puff;
        const pinch = 1.0 - 0.28 * Math.pow(Math.max(Math.abs(xn), Math.abs(zn)), 3);
        y = 0.055 + (y - 0.055) * Math.max(0.25, pinch);
      } else if (op === 'rippled_cloth') {
        y += (prm.amp ?? 0.006) * Math.sin(x * 18.0) * Math.cos(z * 14.0);
      } else if (op === 'taper_flare') {
        const fl = prm.flare ?? 0.15;
        x *= 1.0 + fl * y; z *= 1.0 + fl * y;
      }
      pos.setXYZ(i, x, y, z);
    }
    if (g.ensure_min_y_zero) {
      let minY = Infinity;
      for (let i = 0; i < pos.count; i++) minY = Math.min(minY, pos.getY(i));
      if (Number.isFinite(minY)) {
        for (let i = 0; i < pos.count; i++) pos.setY(i, pos.getY(i) - minY);
      }
    }
    geo.computeVertexNormals();
    return geo;
  }
  if (g.type === 'mesh_buffers') {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(g.vertices_flat), 3));
    geo.setIndex(g.indices);
    if (g.normals_flat?.length) {
      geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(g.normals_flat), 3));
    } else {
      geo.computeVertexNormals();
    }
    if (g.uvs_flat?.length) {
      geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(g.uvs_flat), 2));
    }
    return geo;
  }
  return new THREE.BoxGeometry(0.05, 0.05, 0.05);
}

function buildInstancedFoliage(parent, g, semClass, propId) {
  const seed = Number(g.seed || 42);
  const cols = (g.colors_hex || ['#2c4a1f']).map(c => new THREE.Color(c));
  const dm = new THREE.Object3D();

  if (g.recipe === 'vase_bouquet') {
    const leafShape = new THREE.Shape();
    leafShape.moveTo(0, 0);
    leafShape.quadraticCurveTo(0.011, 0.020, 0, 0.050);
    leafShape.quadraticCurveTo(-0.011, 0.020, 0, 0);
    const leafGeo = new THREE.ShapeGeometry(leafShape, 5);
    const stemCount = g.stem_count || 48;
    const stemGeos = [];
    const leafTransforms = [];
    const budTransforms = [];

    for (let s = 0; s < stemCount; s++) {
      const ang = (s / stemCount) * Math.PI * 2 + (hash2(s + seed, 3) - 0.5) * 0.28;
      const tier = s % 3;
      const spread = tier === 0 ? (0.19 + hash2(s + seed, 7) * 0.13) : tier === 1 ? (0.11 + hash2(s + seed, 7) * 0.12) : (0.07 + hash2(s + seed, 7) * 0.15);
      const h = tier === 0 ? (0.27 + hash2(s + seed, 11) * 0.11) : tier === 1 ? (0.34 + hash2(s + seed, 11) * 0.14) : (0.44 + hash2(s + seed, 11) * 0.16);
      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(Math.cos(ang) * 0.016, 0.145, Math.sin(ang) * 0.016),
        new THREE.Vector3(Math.cos(ang) * spread * 0.52, 0.21 + (h - 0.21) * 0.64, Math.sin(ang) * spread * 0.52),
        new THREE.Vector3(Math.cos(ang) * spread, h, Math.sin(ang) * spread)
      );
      stemGeos.push(new THREE.TubeGeometry(curve, 6, 0.0020, 4, false));
      const nLeaves = 7 + (s % 4);
      for (let l = 1; l <= nLeaves; l++) {
        const t = 0.18 + (l / nLeaves) * 0.80;
        const pt = curve.getPoint(t);
        dm.position.copy(pt);
        dm.rotation.set((hash2(s * 13 + seed, l) - 0.5) * 1.5, ang + (l % 2 === 0 ? 1.15 : -1.15), (hash2(l * 7 + seed, s) - 0.5) * 1.2);
        dm.scale.setScalar(0.80 + hash2(s + seed, l * 5) * 0.72);
        dm.updateMatrix();
        leafTransforms.push({ mat: dm.matrix.clone(), col: cols[(s + l) % cols.length] });
      }
      if (s % 3 === 1) {
        const tip = curve.getPoint(0.74 + hash2(s + seed, 23) * 0.20);
        for (let b = 0; b < 3; b++) {
          dm.position.set(tip.x + (hash2(s + seed, b + 1) - 0.5) * 0.026, tip.y + (hash2(b + seed, s + 2) - 0.5) * 0.024, tip.z + (hash2(s + 4 + seed, b) - 0.5) * 0.026);
          dm.rotation.set(0, 0, 0);
          dm.scale.setScalar(1);
          dm.updateMatrix();
          budTransforms.push(dm.matrix.clone());
        }
      }
    }
    const stemMat = matMap[g.stem_material_ref || 'foliage_dark'] || matMap[g.material_ref];
    const stemMesh = regVis(new THREE.Mesh(mergeBufferGeometries(stemGeos), stemMat), semClass, null, propId);
    stemMesh.castShadow = false;
    parent.add(stemMesh);

    const leafInst = new THREE.InstancedMesh(leafGeo, matMap[g.material_ref], leafTransforms.length);
    for (let i = 0; i < leafTransforms.length; i++) {
      leafInst.setMatrixAt(i, leafTransforms[i].mat);
      leafInst.setColorAt(i, leafTransforms[i].col);
    }
    parent.add(regInstanced(leafInst, semClass, propId, false));

    if (budTransforms.length) {
      const budMat = matMap[g.bud_material_ref || 'blossom_white'] || matMap[g.material_ref];
      const budInst = new THREE.InstancedMesh(new THREE.SphereGeometry(0.0072, 6, 5), budMat, budTransforms.length);
      for (let i = 0; i < budTransforms.length; i++) budInst.setMatrixAt(i, budTransforms[i]);
      parent.add(regInstanced(budInst, semClass, propId, false));
    }
  } else if (g.recipe === 'succulent_rosette') {
    const cnt = g.count || 14;
    const petInst = new THREE.InstancedMesh(new THREE.SphereGeometry(0.010, 7, 5), matMap[g.material_ref], cnt);
    for (let r = 0; r < cnt; r++) {
      const a = r * 2.39996;
      const rad = 0.006 + (r / cnt) * 0.022;
      dm.position.set(Math.cos(a) * rad, 0.074 + (1 - r / cnt) * 0.014, Math.sin(a) * rad);
      dm.rotation.set(0.35, -a, 0.25);
      dm.scale.set(1.3, 0.55, 0.85);
      dm.updateMatrix();
      petInst.setMatrixAt(r, dm.matrix);
      petInst.setColorAt(r, cols[r % cols.length]);
    }
    parent.add(regInstanced(petInst, semClass, propId, false));
  } else {
    const cnt = g.count || 18;
    const itemInst = new THREE.InstancedMesh(new THREE.SphereGeometry(0.013, 7, 6), matMap[g.material_ref], cnt);
    for (let k = 0; k < cnt; k++) {
      const a = k * 2.1 + seed * 0.1;
      const rad = 0.012 + (k % 3) * 0.011;
      dm.position.set(Math.cos(a) * rad, 0.024 + Math.floor(k / 5) * 0.026, Math.sin(a) * rad);
      dm.rotation.set(0, 0, 0);
      dm.scale.setScalar(1);
      dm.updateMatrix();
      itemInst.setMatrixAt(k, dm.matrix);
      itemInst.setColorAt(k, cols[k % cols.length]);
    }
    parent.add(regInstanced(itemInst, semClass, propId, false));
  }
}

function compilePartsIntoGroup(parent, parts, semClass, jointId = null, propId = null) {
  const shadowBatch = new MaterialBatch();
  const noShadowBatch = new MaterialBatch();
  let hasShadow = false, hasNoShadow = false;

  for (const part of (parts || [])) {
    const g = part.geometry;
    if (g.type === 'instanced_foliage') {
      buildInstancedFoliage(parent, g, semClass, propId);
      continue;
    }
    const geo = buildPrimitiveGeo(g);
    const mat = matMap[g.material_ref] || Object.values(matMap)[0];
    const [px, py, pz] = g.local_pos || [0, 0, 0];
    const [rx, ry, rz] = (g.local_rot_deg || [0, 0, 0]).map(THREE.MathUtils.degToRad);
    const [sx, sy, sz] = g.scale_xyz || [1, 1, 1];
    if (part.cast_shadow === false) {
      noShadowBatch.add(mat, geo, px, py, pz, rx, ry, rz, sx, sy, sz);
      hasNoShadow = true;
    } else {
      shadowBatch.add(mat, geo, px, py, pz, rx, ry, rz, sx, sy, sz);
      hasShadow = true;
    }
  }
  if (hasShadow) shadowBatch.flush(parent, semClass, jointId, propId, true);
  if (hasNoShadow) noShadowBatch.flush(parent, semClass, jointId, propId, false);
}

// ---------------------------------------------------------------------------
// RoomShellController (360° Volumetric 0.16m Walls + Exterior Section-Plinth Cutaway)
// ---------------------------------------------------------------------------
const rs = blueprint.room_shell;
const bounds = rs.bounds_m;
const x0 = bounds.x[0], x1 = bounds.x[1];
const y0 = bounds.y[0], y1 = bounds.y[1];
const z0 = bounds.z[0], z1 = bounds.z[1];
const wt = rs.wall_thickness_m || 0.16;
const rx = 0.5 * (x0 + x1), rz = 0.5 * (z0 + z1);
const rw = x1 - x0, rd = z1 - z0, rh = y1 - y0;

// Floor slab
const floorMesh = regVis(
  new THREE.Mesh(new THREE.BoxGeometry(rw + 2 * wt + 0.1, rs.floor.thickness_m, rd + 2 * wt + 0.1), matMap[rs.floor.material_ref]),
  'floor'
);
floorMesh.position.set(rx, -rs.floor.thickness_m * 0.5, rz);
floorMesh.castShadow = false;
scene.add(floorMesh);

// Ceiling + Luminaires (in ceilingGroup so top-down view hides ceiling cleanly)
const ceilMat = matMap[rs.ceiling.material_ref].clone();
ceilMat.side = THREE.FrontSide;
const ceilingMesh = regVis(new THREE.Mesh(new THREE.PlaneGeometry(rw + 2 * wt, rd + 2 * wt), ceilMat), 'architectural_wall');
ceilingMesh.rotation.x = Math.PI / 2;
ceilingMesh.position.set(rx, y1, rz);
ceilingMesh.castShadow = false;
ceilingGroup.add(ceilingMesh);

for (const lum of (rs.luminaires || [])) {
  const [lx, ly, lz] = lum.world_pos;
  const lumBatch = new MaterialBatch();
  const accentMat = matMap[lum.accent_material_ref || 'chrome_metal'];
  const bodyMat = matMap[lum.material_ref || 'glossy_white_lacquer'];
  lumBatch.add(accentMat, new THREE.CylinderGeometry(0.085, 0.095, 0.022, 24), lx, y1 - 0.012, lz);
  const ledGeos = [];
  for (const ring of (lum.rings || [])) {
    const [ox, oz] = ring.offset_xz;
    lumBatch.add(bodyMat, new THREE.TorusGeometry(ring.radius_m, ring.tube_r_m, 14, 42), lx + ox, ly, lz + oz, Math.PI / 2, 0, 0);
    lumBatch.add(accentMat, new THREE.TorusGeometry(ring.radius_m + ring.tube_r_m * 0.9, 0.0045, 10, 42), lx + ox, ly + 0.008, lz + oz, Math.PI / 2, 0, 0);
    ledGeos.push(transformGeo(new THREE.TorusGeometry(ring.radius_m - ring.tube_r_m * 0.6, 0.006, 8, 42), lx + ox, ly - 0.004, lz + oz, Math.PI / 2, 0, 0));
  }
  lumBatch.flush(ceilingGroup, 'architectural_wall', null, null, false);
  if (ledGeos.length) {
    const [er, eg, eb] = lum.emissive_rgb || [1.22, 1.18, 1.10];
    const ledMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(er, eg, eb) });
    ceilingGroup.add(new THREE.Mesh(mergeBufferGeometries(ledGeos), ledMat));
  }
}

// Per-wall Volumetric Full-Height Group + 8cm Section-Cut Plinth Group
const wallControllers = [];
const openingsByWall = {};
for (const op of (rs.openings || [])) {
  if (!openingsByWall[op.wall_id]) openingsByWall[op.wall_id] = [];
  openingsByWall[op.wall_id].push(op);
}
const detailsByWall = {};
for (const det of (rs.architectural_details || [])) {
  if (!detailsByWall[det.wall_id]) detailsByWall[det.wall_id] = [];
  detailsByWall[det.wall_id].push(det);
}

for (const w of (rs.walls || [])) {
  const fullGrp = new THREE.Group();
  const plinthGrp = new THREE.Group();
  plinthGrp.visible = false;
  scene.add(fullGrp);
  scene.add(plinthGrp);

  const wFullBatch = new MaterialBatch();
  const wPlinthBatch = new MaterialBatch();
  const wallMat = matMap[w.material_ref];
  const ops = [...(openingsByWall[w.id] || [])].sort((a, b) => Number(a.center_uv[0]) - Number(b.center_uv[0]));
  const plinthH = 0.08;

  if (w.axis === 'z') {
    const wCz = w.pos_m - w.inward_normal[2] * wt * 0.5;
    if (!ops.length) {
      wFullBatch.add(wallMat, new THREE.BoxGeometry(rw + 2 * wt, rh, wt), rx, rh * 0.5, wCz);
    } else {
      const uMin = x0 - wt;
      const uMax = x1 + wt;
      if (ops.length === 1) {
        const op = ops[0];
        const [ocx, ocy] = op.center_uv;
        const [ow, oh] = op.size_m;
        const ox0 = ocx - ow * 0.5, ox1 = ocx + ow * 0.5;
        const oy0 = ocy - oh * 0.5, oy1 = ocy + oh * 0.5;
        const leftW = Math.max(0.05, ox0 - uMin);
        const rightW = Math.max(0.05, uMax - ox1);
        wFullBatch.add(wallMat, new THREE.BoxGeometry(leftW, rh, wt), uMin + leftW * 0.5, rh * 0.5, wCz);
        wFullBatch.add(wallMat, new THREE.BoxGeometry(rightW, rh, wt), ox1 + rightW * 0.5, rh * 0.5, wCz);
        wFullBatch.add(wallMat, new THREE.BoxGeometry(ow, Math.max(0.05, oy0), wt), ocx, oy0 * 0.5, wCz);
        wFullBatch.add(wallMat, new THREE.BoxGeometry(ow, Math.max(0.05, rh - oy1), wt), ocx, oy1 + (rh - oy1) * 0.5, wCz);
      } else {
        let cursor = uMin;
        for (const op of ops) {
          const [ocx, ocy] = op.center_uv;
          const [ow, oh] = op.size_m;
          const ox0 = ocx - ow * 0.5, ox1 = ocx + ow * 0.5;
          const oy0 = ocy - oh * 0.5, oy1 = ocy + oh * 0.5;
          if (ox0 > cursor + 0.02) {
            const sw = ox0 - cursor;
            wFullBatch.add(wallMat, new THREE.BoxGeometry(sw, rh, wt), cursor + sw * 0.5, rh * 0.5, wCz);
          }
          if (oy0 > 0.02) {
            wFullBatch.add(wallMat, new THREE.BoxGeometry(ow, Math.max(0.05, oy0), wt), ocx, oy0 * 0.5, wCz);
          }
          if (rh - oy1 > 0.02) {
            wFullBatch.add(wallMat, new THREE.BoxGeometry(ow, Math.max(0.05, rh - oy1), wt), ocx, oy1 + (rh - oy1) * 0.5, wCz);
          }
          cursor = Math.max(cursor, ox1);
        }
        if (uMax > cursor + 0.02) {
          const sw = uMax - cursor;
          wFullBatch.add(wallMat, new THREE.BoxGeometry(sw, rh, wt), cursor + sw * 0.5, rh * 0.5, wCz);
        }
      }
      for (const op of ops) {
        const [ocx, ocy] = op.center_uv;
        const [ow, oh] = op.size_m;
        const oy0 = ocy - oh * 0.5;
        if (op.sill) {
          const sill = op.sill;
          const szC = w.pos_m + w.inward_normal[2] * (sill.depth_m * 0.5 - 0.01);
          wFullBatch.add(matMap[sill.material_ref], new THREE.BoxGeometry(ow + 0.04, sill.thickness_m, sill.depth_m), ocx, oy0 - sill.thickness_m * 0.5, szC);
        }
        const [sr, sg, sb] = op.exterior_sky_color_rgb || [1.38, 1.38, 1.34];
        const skyPane = new THREE.Mesh(
          new THREE.PlaneGeometry(ow + 0.45, oh + 0.45),
          new THREE.MeshBasicMaterial({ color: new THREE.Color(sr, sg, sb) })
        );
        skyPane.position.set(ocx, ocy, w.pos_m - w.inward_normal[2] * (wt + 0.04));
        if (w.inward_normal[2] < 0) skyPane.rotation.y = Math.PI;
        fullGrp.add(skyPane);
      }
    }
    wPlinthBatch.add(wallMat, new THREE.BoxGeometry(rw + 2 * wt, plinthH, wt), rx, plinthH * 0.5, wCz);
    if (w.backsplash) {
      const [s0, s1] = w.backsplash.span_range, [by0, by1] = w.backsplash.y_range;
      wFullBatch.add(matMap[w.backsplash.material_ref], new THREE.BoxGeometry(s1 - s0, by1 - by0, 0.008), 0.5 * (s0 + s1), 0.5 * (by0 + by1), w.pos_m + w.inward_normal[2] * 0.005);
    }
    if (w.baseboard) {
      const bb = w.baseboard;
      for (const [s0, s1] of (bb.segments || [])) {
        wFullBatch.add(matMap[bb.material_ref], new THREE.BoxGeometry(s1 - s0, bb.height_m, bb.depth_m), 0.5 * (s0 + s1), bb.height_m * 0.5, w.pos_m + w.inward_normal[2] * (bb.depth_m * 0.5));
        wPlinthBatch.add(matMap[bb.material_ref], new THREE.BoxGeometry(s1 - s0, bb.height_m, bb.depth_m), 0.5 * (s0 + s1), bb.height_m * 0.5, w.pos_m + w.inward_normal[2] * (bb.depth_m * 0.5));
      }
    }
  } else {
    const wCx = w.pos_m - w.inward_normal[0] * wt * 0.5;
    if (!ops.length) {
      wFullBatch.add(wallMat, new THREE.BoxGeometry(wt, rh, rd), wCx, rh * 0.5, rz);
    } else {
      const uMin = z0;
      const uMax = z1;
      if (ops.length === 1) {
        const op = ops[0];
        const [ocz, ocy] = op.center_uv;
        const [ow, oh] = op.size_m;
        const oz0 = ocz - ow * 0.5, oz1 = ocz + ow * 0.5;
        const oy0 = ocy - oh * 0.5, oy1 = ocy + oh * 0.5;
        const leftW = Math.max(0.05, oz0 - uMin);
        const rightW = Math.max(0.05, uMax - oz1);
        wFullBatch.add(wallMat, new THREE.BoxGeometry(wt, rh, leftW), wCx, rh * 0.5, uMin + leftW * 0.5);
        wFullBatch.add(wallMat, new THREE.BoxGeometry(wt, rh, rightW), wCx, rh * 0.5, oz1 + rightW * 0.5);
        wFullBatch.add(wallMat, new THREE.BoxGeometry(wt, Math.max(0.05, oy0), ow), wCx, oy0 * 0.5, ocz);
        wFullBatch.add(wallMat, new THREE.BoxGeometry(wt, Math.max(0.05, rh - oy1), ow), wCx, oy1 + (rh - oy1) * 0.5, ocz);
      } else {
        let cursor = uMin;
        for (const op of ops) {
          const [ocz, ocy] = op.center_uv;
          const [ow, oh] = op.size_m;
          const oz0 = ocz - ow * 0.5, oz1 = ocz + ow * 0.5;
          const oy0 = ocy - oh * 0.5, oy1 = ocy + oh * 0.5;
          if (oz0 > cursor + 0.02) {
            const sw = oz0 - cursor;
            wFullBatch.add(wallMat, new THREE.BoxGeometry(wt, rh, sw), wCx, rh * 0.5, cursor + sw * 0.5);
          }
          if (oy0 > 0.02) {
            wFullBatch.add(wallMat, new THREE.BoxGeometry(wt, Math.max(0.05, oy0), ow), wCx, oy0 * 0.5, ocz);
          }
          if (rh - oy1 > 0.02) {
            wFullBatch.add(wallMat, new THREE.BoxGeometry(wt, Math.max(0.05, rh - oy1), ow), wCx, oy1 + (rh - oy1) * 0.5, ocz);
          }
          cursor = Math.max(cursor, oz1);
        }
        if (uMax > cursor + 0.02) {
          const sw = uMax - cursor;
          wFullBatch.add(wallMat, new THREE.BoxGeometry(wt, rh, sw), wCx, rh * 0.5, cursor + sw * 0.5);
        }
      }
      for (const op of ops) {
        const [ocz, ocy] = op.center_uv;
        const [ow, oh] = op.size_m;
        const oy0 = ocy - oh * 0.5;
        if (op.sill) {
          const sill = op.sill;
          const sxC = w.pos_m + w.inward_normal[0] * (sill.depth_m * 0.5 - 0.01);
          wFullBatch.add(matMap[sill.material_ref], new THREE.BoxGeometry(sill.depth_m, sill.thickness_m, ow + 0.04), sxC, oy0 - sill.thickness_m * 0.5, ocz);
        }
        const [sr, sg, sb] = op.exterior_sky_color_rgb || [1.38, 1.38, 1.34];
        const skyPane = new THREE.Mesh(
          new THREE.PlaneGeometry(ow + 0.45, oh + 0.45),
          new THREE.MeshBasicMaterial({ color: new THREE.Color(sr, sg, sb) })
        );
        skyPane.position.set(w.pos_m - w.inward_normal[0] * (wt + 0.04), ocy, ocz);
        skyPane.rotation.y = w.inward_normal[0] > 0 ? Math.PI / 2 : -Math.PI / 2;
        fullGrp.add(skyPane);
      }
    }
    wPlinthBatch.add(wallMat, new THREE.BoxGeometry(wt, plinthH, rd), wCx, plinthH * 0.5, rz);
    if (w.backsplash) {
      const [s0, s1] = w.backsplash.span_range, [by0, by1] = w.backsplash.y_range;
      wFullBatch.add(matMap[w.backsplash.material_ref], new THREE.BoxGeometry(0.008, by1 - by0, s1 - s0), w.pos_m + w.inward_normal[0] * 0.005, 0.5 * (by0 + by1), 0.5 * (s0 + s1));
    }
    if (w.baseboard) {
      const bb = w.baseboard;
      for (const [s0, s1] of (bb.segments || [])) {
        wFullBatch.add(matMap[bb.material_ref], new THREE.BoxGeometry(bb.depth_m, bb.height_m, s1 - s0), w.pos_m + w.inward_normal[0] * (bb.depth_m * 0.5), bb.height_m * 0.5, 0.5 * (s0 + s1));
        wPlinthBatch.add(matMap[bb.material_ref], new THREE.BoxGeometry(bb.depth_m, bb.height_m, s1 - s0), w.pos_m + w.inward_normal[0] * (bb.depth_m * 0.5), bb.height_m * 0.5, 0.5 * (s0 + s1));
      }
    }
  }

  // Wall-mounted architectural details (credenza, slats, TV, art, switches, sconce, outlets)
  const [nxW, , nzW] = w.inward_normal;
  for (const det of (detailsByWall[w.id] || [])) {
    const cnt = det.count || 1;
    const step = det.step_m || 0.05;
    const [dx, dy, dz] = det.world_pos;
    const [sx, sy, sz] = det.size_m;
    for (let k = 0; k < cnt; k++) {
      const ox = w.axis === 'z' ? k * step : 0;
      const oz = w.axis === 'x' ? k * step : 0;
      wFullBatch.add(matMap[det.material_ref], new THREE.BoxGeometry(sx, sy, sz), dx + ox, dy, dz + oz);
    }
    if (det.secondary_material_ref) {
      if (det.kind === 'media_credenza') {
        wFullBatch.add(matMap[det.secondary_material_ref], new THREE.BoxGeometry(sx + 0.02, 0.024, sz + 0.02), dx, dy + sy * 0.5 + 0.012, dz);
      } else if (det.kind === 'wall_screen' || det.kind === 'framed_art') {
        const inset = 0.012;
        if (w.axis === 'z') {
          wFullBatch.add(matMap[det.secondary_material_ref], new THREE.BoxGeometry(sx - 0.05, sy - 0.05, 0.008), dx, dy, dz + nzW * inset);
        } else {
          wFullBatch.add(matMap[det.secondary_material_ref], new THREE.BoxGeometry(0.008, sy - 0.05, sz - 0.05), dx + nxW * inset, dy, dz);
        }
      }
    }
    if (det.kind === 'outlet') {
      const rotY = w.axis === 'z' ? (nzW < 0 ? Math.PI : 0) : (nxW > 0 ? Math.PI / 2 : -Math.PI / 2);
      for (const off of [-0.070, 0.0, 0.070]) {
        const cx = dx + nxW * 0.008 + (w.axis === 'z' ? off : 0);
        const cz = dz + nzW * 0.008 + (w.axis === 'x' ? off : 0);
        wFullBatch.add(matMap.white_interior || wallMat, new THREE.CircleGeometry(0.022, 16), cx, dy, cz, 0, rotY, 0);
      }
    }
  }

  // Cove AO strip along ceiling/wall edge
  if (rs.ceiling?.cove_ao) {
    if (w.axis === 'z') {
      fullGrp.add(new THREE.Mesh(transformGeo(new THREE.PlaneGeometry(rw, 0.34), rx, y1 - 0.17, w.pos_m + w.inward_normal[2] * 0.004, 0, w.inward_normal[2] < 0 ? Math.PI : 0, 0), coveAoMat));
    } else {
      fullGrp.add(new THREE.Mesh(transformGeo(new THREE.PlaneGeometry(rd, 0.34), w.pos_m + w.inward_normal[0] * 0.004, y1 - 0.17, rz, 0, w.inward_normal[0] > 0 ? Math.PI / 2 : -Math.PI / 2, 0), coveAoMat));
    }
  }

  wFullBatch.flush(fullGrp, 'architectural_wall', null, null, false);
  wPlinthBatch.flush(plinthGrp, 'architectural_wall', null, null, false);

  wallControllers.push({
    wall: w,
    fullGrp,
    plinthGrp,
    attachedRoots: [],
    attachedProps: [],
    update(cam) {
      if (!w.cutaway_outside_view) return;
      const distInside = (cam.position.x - w.pos_m) * w.inward_normal[0] + (cam.position.z - w.pos_m) * w.inward_normal[2];
      const outside = distInside < -0.02;
      fullGrp.visible = !outside;
      plinthGrp.visible = outside;
      for (const obj of this.attachedRoots) {
        obj.visible = !outside && currentMode !== 'roc';
      }
      for (const prop of this.attachedProps) {
        const unmoved = prop.grp.position.distanceTo(prop.restPos) < 0.08;
        prop.grp.visible = (!outside || !unmoved) && currentMode !== 'roc';
      }
    },
  });
}

// ---------------------------------------------------------------------------
// Build All Assets Declaratively from blueprint.assets[]
// ---------------------------------------------------------------------------
const jointControllers = {};
const propNodes = {};
const openingWallByAssetId = {};
for (const op of (rs.openings || [])) {
  if (op.shutter?.articulated_asset_id && op.wall_id) {
    openingWallByAssetId[op.shutter.articulated_asset_id] = op.wall_id;
  }
}

function findWallControllerForPos(pos, maxDist) {
  let best = null;
  let bestDist = maxDist;
  for (const wc of wallControllers) {
    const w = wc.wall;
    const d = w.axis === 'z' ? Math.abs(pos[2] - w.pos_m) : Math.abs(pos[0] - w.pos_m);
    if (d < bestDist) {
      bestDist = d;
      best = wc;
    }
  }
  return best;
}

function registerArticulatedLink(linkSpec, rootGroup) {
  const j = linkSpec.joint;
  const pivot = new THREE.Group();
  const originW = linkSpec.link_origin_world || j.anchor_world;
  pivot.position.set(...originW);
  (rootGroup || scene).add(pivot);

  compilePartsIntoGroup(pivot, linkSpec.parts, linkSpec.semantic_class, linkSpec.id, null);

  const colVis = addColliderVisuals(pivot, linkSpec.colliders, 0xf472b6);
  colVis.visible = false;
  dynamicColliders.push(colVis);

  const axisVec = new THREE.Vector3(...j.axis).normalize();
  const basePos = pivot.position.clone();
  const ctrl = {
    id: linkSpec.id,
    type: j.type,
    lower: j.lower,
    upper: j.upper,
    q: j.lower,
    qd: 0,
    targetQ: j.lower,
    axis: axisVec,
    basePos,
    pivot,
    params: { stiffness: j.stiffness, damping: j.damping, friction: j.friction },
    defaultParams: { stiffness: j.stiffness, damping: j.damping, friction: j.friction },
    apply(qVal) {
      this.q = THREE.MathUtils.clamp(qVal, this.lower, this.upper);
      if (this.type === 'prismatic') {
        this.pivot.position.copy(this.basePos).addScaledVector(this.axis, this.q);
      } else {
        this.pivot.quaternion.setFromAxisAngle(this.axis, this.q);
      }
    },
  };
  jointControllers[linkSpec.id] = ctrl;
  return ctrl;
}

for (const asset of (blueprint.assets || [])) {
  if (asset.mobility === 'static') {
    const grp = new THREE.Group();
    grp.position.set(...asset.world_pos);
    if (asset.world_rot_deg) {
      grp.rotation.set(...asset.world_rot_deg.map(THREE.MathUtils.degToRad));
    }
    scene.add(grp);
    compilePartsIntoGroup(grp, asset.parts, asset.semantic_class, null, null);
    const colVis = addColliderVisuals(grp, asset.colliders, 0x38bdf8);
    colVis.visible = false;
    dynamicColliders.push(colVis);
  } else if (asset.mobility === 'articulated') {
    const openingWallId = openingWallByAssetId[asset.id];
    const attachedWallCtrl = openingWallId
      ? wallControllers.find(wc => wc.wall.id === openingWallId)
      : (asset.world_pos[1] > 1.0 ? findWallControllerForPos(asset.world_pos, 0.25) : null);
    const hostContainer = new THREE.Group();
    scene.add(hostContainer);
    if (attachedWallCtrl) {
      attachedWallCtrl.attachedRoots.push(hostContainer);
    }

    const baseGrp = new THREE.Group();
    baseGrp.position.set(...asset.world_pos);
    hostContainer.add(baseGrp);
    compilePartsIntoGroup(baseGrp, asset.parts, asset.semantic_class, null, null);
    const baseColVis = addColliderVisuals(baseGrp, asset.articulation.base_colliders, 0x38bdf8);
    baseColVis.visible = false;
    dynamicColliders.push(baseColVis);

    for (const link of (asset.articulation?.links || [])) {
      registerArticulatedLink(link, hostContainer);
    }
  } else if (asset.mobility === 'free_rigid') {
    const grp = new THREE.Group();
    grp.position.set(...asset.world_pos);
    const rotY = asset.world_rot_deg ? THREE.MathUtils.degToRad(asset.world_rot_deg[1]) : 0;
    grp.rotation.set(0, rotY, 0);
    scene.add(grp);

    // Subtle contact AO under floor/counter props
    if (asset.physics && asset.physics.support_radius_m >= 0.05) {
      const aoSize = Math.max(0.16, asset.physics.support_radius_m * 2.8);
      const ao = regVis(new THREE.Mesh(new THREE.PlaneGeometry(aoSize, aoSize), aoMat), asset.semantic_class);
      ao.rotation.x = -Math.PI / 2;
      ao.position.y = 0.002;
      ao.castShadow = false;
      grp.add(ao);
    }
    if (!asset.physics?.deformable_cloth) {
      compilePartsIntoGroup(grp, asset.parts, asset.semantic_class, null, asset.id);
    }

    const colVis = addColliderVisuals(grp, asset.colliders, 0x34d399);
    colVis.visible = false;
    dynamicColliders.push(colVis);

    for (const ap of (asset.apertures || [])) {
      const apGeo = new THREE.BoxGeometry(...ap.clear_extents);
      const apMesh = new THREE.Mesh(apGeo, new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.28, depthWrite: false }));
      apMesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(apGeo), new THREE.LineBasicMaterial({ color: 0xfbbf24 })));
      apMesh.position.set(...ap.local_center);
      colVis.add(apMesh);
    }
    for (const fz of (asset.forbidden_contact_zones || [])) {
      const fg = new THREE.BoxGeometry(...fz.size);
      const fm = new THREE.Mesh(fg, new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.58, depthWrite: false }));
      fm.add(new THREE.LineSegments(new THREE.EdgesGeometry(fg), new THREE.LineBasicMaterial({ color: 0xfca5a5 })));
      fm.position.copy(new THREE.Vector3(...asset.world_pos)).add(new THREE.Vector3(...fz.local_center));
      affordanceGroup.add(fm);
    }
    for (const az of (asset.allowed_grasp_zones || [])) {
      const ag = new THREE.BoxGeometry(...az.size);
      const am = new THREE.Mesh(ag, new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.24, depthWrite: false }));
      am.add(new THREE.LineSegments(new THREE.EdgesGeometry(ag), new THREE.LineBasicMaterial({ color: 0x6ee7b7 })));
      am.position.copy(new THREE.Vector3(...asset.world_pos)).add(new THREE.Vector3(...az.local_center));
      affordanceGroup.add(am);
    }

    const matInfo = blueprint.materials[asset.primary_material] || {};
    const supEntry = (blueprint.support_tree || []).find(s => s.child_id === asset.id);
    const ph = asset.physics || {};
    const defParams = {
      mass_kg: ph.mass_kg ?? 1.0,
      static_friction: matInfo.static_friction ?? 0.55,
      restitution: matInfo.restitution ?? 0.12,
      com_x: (ph.com_local || [0, 0.05, 0])[0],
      com_y: (ph.com_local || [0, 0.05, 0])[1],
      drop_height_m: 0.38,
    };
    propNodes[asset.id] = {
      spec: asset,
      grp,
      restPos: new THREE.Vector3(...asset.world_pos),
      restRotY: rotY,
      supportY: supEntry ? supEntry.support_surface_y : 0.0,
      vx: 0, vy: 0, vz: 0, tiltX: 0, tiltZ: 0, tiltVelX: 0, tiltVelZ: 0,
      tipped: false, fractured: false, activePhysics: false,
      params: { ...defParams },
      defaultParams: { ...defParams },
    };
    if (supEntry && supEntry.parent_id === 'room_shell_walls') {
      const hostWallCtrl = findWallControllerForPos(asset.world_pos, 0.35);
      if (hostWallCtrl) hostWallCtrl.attachedProps.push(propNodes[asset.id]);
    }
  }
}

// ---------------------------------------------------------------------------
// Affordances, Trajectories & ROC Voxel InstancedMesh
// ---------------------------------------------------------------------------
for (const gf of (annotations.grasp_affordances || [])) {
  const pos = new THREE.Vector3(...gf.world_pos_yup);
  const app = new THREE.Vector3(...gf.approach_dir_yup).normalize();
  const sph = new THREE.Mesh(new THREE.SphereGeometry(0.025, 12, 10), new THREE.MeshBasicMaterial({ color: 0x10b981 }));
  sph.position.copy(pos);
  affordanceGroup.add(sph);
  affordanceGroup.add(new THREE.ArrowHelper(app.clone().negate(), pos, 0.19, 0x34d399, 0.052, 0.030));
}
for (const tr of (annotations.articulation_trajectories || [])) {
  const anchor = new THREE.Vector3(...tr.anchor_world_yup);
  const ax = new THREE.Vector3(...tr.axis_yup).normalize();
  affordanceGroup.add(new THREE.ArrowHelper(ax, anchor, 0.44, 0xf472b6, 0.068, 0.038));
}

if (rocPreview?.ijk?.length) {
  const n = rocPreview.ijk.length;
  const vs = rocPreview.voxel_size_m;
  const org = rocPreview.origin_world_m;
  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  const boxMat = new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.08 });
  const inst = new THREE.InstancedMesh(boxGeo, boxMat, n);
  const dummy = new THREE.Object3D();
  const cStat = new THREE.Color(0x64748b), cArt = new THREE.Color(0x38bdf8);
  const cProp = new THREE.Color(0x34d399), cAllow = new THREE.Color(0x22c55e), cForb = new THREE.Color(0xef4444);
  for (let i = 0; i < n; i++) {
    const [ix, iy, iz] = rocPreview.ijk[i];
    const sm = rocPreview.scale ? rocPreview.scale[i] : 1;
    const cell = vs * sm;
    dummy.position.set(org[0] + (ix + 0.5) * cell, org[1] + (iy + 0.5) * cell, org[2] + (iz + 0.5) * cell);
    dummy.scale.setScalar(cell * 0.99);
    dummy.updateMatrix();
    inst.setMatrixAt(i, dummy.matrix);
    const mob = rocPreview.mob[i], sf = rocPreview.safe[i];
    inst.setColorAt(i, sf === 2 ? cForb : sf === 1 ? cAllow : mob === 2 ? cProp : mob === 1 ? cArt : cStat);
  }
  inst.instanceMatrix.needsUpdate = true;
  if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
  rocGroup.add(inst);
}

// ---------------------------------------------------------------------------
// Physics Engine & Franka Manipulator Hooks
// ---------------------------------------------------------------------------
const physics = createPhysicsEngine(blueprint, propNodes, jointControllers, (pid, p) => {
  const rSup = p.spec.physics?.support_radius_m ?? 0.08;
  setStatus(`⚠ 倾倒检测：${pid} 质心超出支撑底面半径（r_sup=${(rSup * 100).toFixed(1)}cm），已发生真实物理倾倒！`, true);
}, {
  scene,
  matMap,
  regVis,
  attachToWall: (wallId, obj) => {
    const wc = wallControllers.find(w => w.wall.id === wallId);
    if (wc && obj) wc.attachedRoots.push(obj);
  },
});
const franka = createFrankaManipulator(blueprint, annotations, scene, propNodes, jointControllers, setStatus);

// Selection Halo & Drag Ring
const firstPropId = Object.keys(propNodes)[0];
const selectionBox = firstPropId ? new THREE.BoxHelper(propNodes[firstPropId].grp, 0x38bdf8) : null;
if (selectionBox) { selectionBox.visible = false; scene.add(selectionBox); }

const dragFloorRing = new THREE.Mesh(
  new THREE.RingGeometry(0.07, 0.10, 32),
  new THREE.MeshBasicMaterial({ color: 0xfbbf24, side: THREE.DoubleSide, transparent: true, opacity: 0.85, depthWrite: false })
);
dragFloorRing.rotation.x = -Math.PI / 2;
dragFloorRing.visible = false;
scene.add(dragFloorRing);

let currentMode = 'beauty';
let currentCam = 'hero';
let selectedInstance = { kind: 'prop', id: firstPropId || '' };
let hasUserSelected = false;

function updateSelectionHalo() {
  if (!selectionBox) return;
  const obj = selectedInstance.kind === 'prop'
    ? propNodes[selectedInstance.id]?.grp
    : jointControllers[selectedInstance.id]?.pivot;
  if (hasUserSelected && obj && currentMode === 'beauty') {
    selectionBox.setFromObject(obj);
    selectionBox.visible = true;
  } else {
    selectionBox.visible = false;
  }
}

function updateCeilingVisibility() {
  const dy = camera.position.y - controls.target.y;
  const horiz = Math.hypot(camera.position.x - controls.target.x, camera.position.z - controls.target.z);
  const elev = Math.atan2(dy, Math.max(1e-4, horiz));
  ceilingGroup.visible = (currentMode !== 'semantics' && currentMode !== 'roc' && currentCam !== 'top' && elev < 0.56);
  for (const wc of wallControllers) wc.update(camera);
}

// ---------------------------------------------------------------------------
// Interactive Drag/Drop + Click Articulation + Photo Compare + Inspector Drawer
// ---------------------------------------------------------------------------
let freeDragMode = true;
let pickGraspMode = false;
let dragState = null;

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
const dragIntersect = new THREE.Vector3();
let downPos = { x: 0, y: 0 };

function updatePointer(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
}

renderer.domElement.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  downPos = { x: e.clientX, y: e.clientY };
  updatePointer(e);
  raycaster.setFromCamera(pointer, camera);
  if (freeDragMode && !pickGraspMode) {
    const propHits = raycaster.intersectObjects(clickablePropMeshes, false);
    if (propHits.length) {
      const pid = propHits[0].object.userData.propId;
      const pNode = propNodes[pid];
      if (pNode) {
        const sameAsAttached = franka.isPropAttached?.(pid);
        if (franka.abortPlan) franka.abortPlan(!sameAsAttached);
        else franka.releaseAttachedProp?.(!sameAsAttached);
        dragState = {
          pid, pNode, startedMoving: false, pointerId: e.pointerId,
          dragY: pNode.grp.position.y,
          lastPos: pNode.grp.position.clone(),
          vel: new THREE.Vector3(), offset: new THREE.Vector3(),
        };
        dragPlane.setFromNormalAndCoplanarPoint(new THREE.Vector3(0, 1, 0), pNode.grp.position);
        if (raycaster.ray.intersectPlane(dragPlane, dragIntersect)) {
          dragState.offset.copy(pNode.grp.position).sub(dragIntersect);
        }
        controls.enabled = false;
        try { renderer.domElement.setPointerCapture(e.pointerId); } catch {}
        renderer.domElement.style.cursor = 'grabbing';
        selectInstance('prop', pid, false);
      }
    }
  }
});

renderer.domElement.addEventListener('pointermove', (e) => {
  updatePointer(e);
  if (dragState) {
    const moved = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
    if (moved > 5) dragState.startedMoving = true;
    if (!dragState.startedMoving) return;

    const p = dragState.pNode;
    p.activePhysics = false; p.tipped = false;
    p.tiltX = 0; p.tiltZ = 0; p.tiltVelX = 0; p.tiltVelZ = 0;
    if (p.vel) p.vel.set(0, 0, 0);
    if (p.omega) p.omega.set(0, 0, 0);
    p.grp.rotation.set(0, p.restRotY, 0);

    if (e.shiftKey) {
      dragState.dragY = THREE.MathUtils.clamp(dragState.dragY - e.movementY * 0.0055, 0.0, 2.25);
      p.grp.position.y = dragState.dragY;
      physics.clampToRoomBounds(p);
      dragPlane.setFromNormalAndCoplanarPoint(new THREE.Vector3(0, 1, 0), p.grp.position);
    } else {
      dragPlane.constant = -dragState.dragY;
      raycaster.setFromCamera(pointer, camera);
      if (raycaster.ray.intersectPlane(dragPlane, dragIntersect)) {
        const nx = dragIntersect.x + dragState.offset.x;
        const nz = dragIntersect.z + dragState.offset.z;
        const sup = physics.computeSupportUnder(dragState.pid, nx, dragState.dragY + 0.35, nz);
        const minClearY = Math.max(0.0, dragState.dragY, sup.topY + 0.08);
        p.grp.position.set(nx, minClearY, nz);
        physics.clampToRoomBounds(p);
      }
    }

    dragState.vel.copy(p.grp.position).sub(dragState.lastPos).multiplyScalar(22.0).clampLength(0, 2.4);
    dragState.lastPos.copy(p.grp.position);
    const supNow = physics.computeSupportUnder(dragState.pid, p.grp.position.x, p.grp.position.y, p.grp.position.z);
    dragFloorRing.position.set(p.grp.position.x, supNow.topY + 0.005, p.grp.position.z);
    dragFloorRing.scale.setScalar(Math.max(0.6, (p.spec.physics?.support_radius_m ?? 0.09) / 0.09));
    dragFloorRing.visible = true;
    if (dragBadge) {
      dragBadge.style.display = 'block';
      dragBadge.style.left = `${Math.min(window.innerWidth - 210, e.clientX + 16)}px`;
      dragBadge.style.top = `${Math.max(chromeTopClearance, e.clientY - 26)}px`;
      dragBadge.textContent = `✋ ${dragState.pid} | y=${p.grp.position.y.toFixed(2)}m (Shift/滚轮调高)`;
    }
    setStatus(`正在拖拽 ${dragState.pid} (${p.params.mass_kg.toFixed(2)}kg) · 松手触发120Hz下落/碰撞仿真`);
    return;
  }
  raycaster.setFromCamera(pointer, camera);
  const hitsProp = raycaster.intersectObjects(clickablePropMeshes, false);
  const hitsJoint = raycaster.intersectObjects(clickableJointMeshes, false);
  if (pickGraspMode) renderer.domElement.style.cursor = hitsProp.length ? 'crosshair' : 'default';
  else if (freeDragMode && hitsProp.length) renderer.domElement.style.cursor = 'grab';
  else if (hitsJoint.length) renderer.domElement.style.cursor = 'pointer';
  else renderer.domElement.style.cursor = 'default';
});

renderer.domElement.addEventListener('wheel', (e) => {
  if (!dragState) return;
  e.preventDefault();
  dragState.startedMoving = true;
  dragState.dragY = THREE.MathUtils.clamp(dragState.dragY - Math.sign(e.deltaY) * 0.07, 0.0, 2.25);
  dragState.pNode.grp.position.y = dragState.dragY;
  physics.clampToRoomBounds(dragState.pNode);
}, { passive: false });

function endActiveDrag(e, isCancel = false) {
  if (!dragState) return false;
  if (e && e.pointerId !== undefined && dragState.pointerId !== undefined && e.pointerId !== dragState.pointerId) return false;
  const ds = dragState;
  dragState = null;
  controls.enabled = true;
  try {
    if (e && e.pointerId !== undefined && (!renderer.domElement.hasPointerCapture || renderer.domElement.hasPointerCapture(e.pointerId))) {
      renderer.domElement.releasePointerCapture(e.pointerId);
    }
  } catch {}
  dragFloorRing.visible = false;
  if (dragBadge) dragBadge.style.display = 'none';
  renderer.domElement.style.cursor = freeDragMode ? 'grab' : 'default';
  if (isCancel) {
    if (ds.startedMoving) {
      ds.pNode.vx = ds.pNode.vy = ds.pNode.vz = 0;
      if (ds.pNode.vel) ds.pNode.vel.set(0, 0, 0);
      if (ds.pNode.omega) ds.pNode.omega.set(0, 0, 0);
      ds.pNode.sleepTimer = 0;
      ds.pNode.activePhysics = true;
    }
    return true;
  }
  if (ds.startedMoving) {
    const p = ds.pNode;
    p.vx = ds.vel.x * 0.45; p.vy = Math.min(0.4, ds.vel.y * 0.3); p.vz = ds.vel.z * 0.45;
    if (p.vel) p.vel.set(p.vx, p.vy, p.vz);
    if (p.omega) p.omega.set(0, 0, 0);
    p.sleepTimer = 0;
    p.activePhysics = true;
    setStatus(`已释放 ${ds.pid} · 120Hz实时物理接管（m=${p.params.mass_kg.toFixed(2)}kg, μ=${p.params.static_friction.toFixed(2)}）`);
  } else {
    selectInstance('prop', ds.pid, true);
  }
  return true;
}
renderer.domElement.addEventListener('pointercancel', (e) => endActiveDrag(e, true));
renderer.domElement.addEventListener('lostpointercapture', (e) => endActiveDrag(e, true));
renderer.domElement.addEventListener('pointerup', (e) => {
  if (endActiveDrag(e, false)) return;
  if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 5) return;
  updatePointer(e);
  raycaster.setFromCamera(pointer, camera);
  const propHits = raycaster.intersectObjects(clickablePropMeshes, false);
  if (propHits.length) {
    const pid = propHits[0].object.userData.propId;
    if (pickGraspMode) franka.startCustomGrasp(pid);
    else selectInstance('prop', pid, true);
    return;
  }
  const jointHits = raycaster.intersectObjects(clickableJointMeshes, false);
  if (jointHits.length) {
    const jid = jointHits[0].object.userData.jointId;
    const jc = jointControllers[jid];
    if (jc) {
      const mid = (jc.lower + jc.upper) * 0.5;
      jc.targetQ = jc.q > mid ? jc.lower : jc.upper * 0.92;
      selectInstance('joint', jid, false);
      setStatus(`驱动关节 ${jid} → ${jc.targetQ > mid ? '打开 OPEN' : '关闭 CLOSED'}`);
    }
  }
});

// Photo Compare Modes
const PHOTO_MODES = ['off', 'wipe', 'split', 'pip'];
let photoModeIdx = 0;
let wipeFrac = 0.50;

function applyWipe(frac) {
  wipeFrac = THREE.MathUtils.clamp(frac, 0.05, 0.95);
  if (photoImg) photoImg.style.clipPath = `inset(0 ${((1 - wipeFrac) * 100).toFixed(2)}% 0 0)`;
  if (wipeHandle) wipeHandle.style.left = `${(wipeFrac * 100).toFixed(2)}%`;
}

function setPhotoCompareMode(mode) {
  photoModeIdx = Math.max(0, PHOTO_MODES.indexOf(mode));
  if (photoOverlay) photoOverlay.className = '';
  viewport.classList.remove('split-mode');
  if (photoPip) photoPip.classList.remove('show');
  if (mode !== 'wipe' && photoImg) photoImg.style.clipPath = '';
  const btn = document.querySelector('[data-action="photo-compare"]');
  if (mode === 'off') {
    if (btn) { btn.classList.remove('photo-on'); btn.textContent = '📷 原图对比'; }
  } else if (mode === 'wipe') {
    setCameraPreset('hero');
    if (photoOverlay) photoOverlay.classList.add('mode-wipe');
    applyWipe(wipeFrac);
    if (btn) { btn.classList.add('photo-on'); btn.textContent = '📷 卷帘对比'; }
  } else if (mode === 'split') {
    setCameraPreset('hero');
    viewport.classList.add('split-mode');
    if (photoOverlay) photoOverlay.classList.add('mode-split');
    if (btn) { btn.classList.add('photo-on'); btn.textContent = '📷 左右分屏'; }
  } else if (mode === 'pip') {
    if (photoPip) photoPip.classList.add('show');
    if (btn) { btn.classList.add('photo-on'); btn.textContent = '📷 浮窗参考'; }
  }
  onResize();
}

let wiping = false;
if (wipeHandle) wipeHandle.addEventListener('pointerdown', (e) => { wiping = true; e.stopPropagation(); try { wipeHandle.setPointerCapture(e.pointerId); } catch {} });
window.addEventListener('pointermove', (e) => {
  if (!wiping) return;
  const r = viewport.getBoundingClientRect();
  applyWipe((e.clientX - r.left) / r.width);
});
window.addEventListener('pointerup', () => { wiping = false; });
window.addEventListener('pointercancel', () => { wiping = false; });
const pipSnapBtn = document.getElementById('pipSnapBtn');
if (pipSnapBtn) pipSnapBtn.addEventListener('click', () => setCameraPreset('hero'));

function setMode(mode) {
  currentMode = mode;
  const baseExposure = Number(blueprint.lighting?.exposure ?? 0.94);
  renderer.toneMappingExposure = (mode === 'affordances') ? baseExposure * 0.80 : baseExposure;
  shaderPipeline.setRenderMode?.(mode);
  document.querySelectorAll('[data-mode]').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
  for (const c of dynamicColliders) c.visible = (mode === 'colliders');
  affordanceGroup.visible = (mode === 'affordances');
  rocGroup.visible = (mode === 'roc');
  if (rocLegend) rocLegend.classList.toggle('show', mode === 'roc');
  decorGroup.visible = (mode !== 'semantics' && mode !== 'roc');
  for (const m of visualMeshes) {
    m.visible = (mode !== 'roc');
    m.material = (mode === 'semantics') ? m.userData.semMat : m.userData.origMat;
    if (m.isInstancedMesh && m.instanceColor && m.userData.origColors) {
      m.instanceColor.array.set(mode === 'semantics' ? m.userData.whiteColors : m.userData.origColors);
      m.instanceColor.needsUpdate = true;
    }
  }
  updateCeilingVisibility();
  updateSelectionHalo();
  const labels = {
    beauty: 'Beauty PBR 渲染模式 · 100%声明式AST重建 · 支持自由拖拽与120Hz多表面物理',
    colliders: '多凸包碰撞体 + 琥珀色中空孔洞（100% 保留未阻塞）',
    affordances: '1-DOF 关节轴（洋红）· 对指抓取点（翠绿）· 热安全禁区（绯红）',
    semantics: '语义分割 Mask 通道（OpenUSD / MuJoCo 统一语义标签）',
    roc: `Part-Aware 自适应多分辨率 ROC 体素流（Depth ${rocStats?.octree_depth ?? 11} · ${rocStats?.voxel_size_mm ?? 3.91}mm · ${rocStats ? rocStats.occupied_leaf_voxels.toLocaleString() : ''}体素）`,
  };
  setStatus(labels[mode] || mode);
}

function setCameraPreset(name) {
  const p = blueprint.camera_presets[name];
  if (!p) return;
  currentCam = name;
  document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === name));
  camera.fov = p.fov;
  camera.updateProjectionMatrix();
  camera.position.set(...p.position);
  controls.target.set(...p.target);
  controls.update();
  updateCeilingVisibility();
}

function triggerGravityDrop(singlePropId = null) {
  franka.reset();
  physics.triggerDrop(singlePropId);
  setStatus(singlePropId ? `下落测试 ${singlePropId}...` : '全屋自由刚体 120Hz 重力下落测试...');
}

function triggerGraspDemo() {
  resetScene();
  setCameraPreset('closeup');
  franka.runDemo();
}

function resetScene() {
  dragState = null;
  controls.enabled = true;
  franka.reset();
  physics.reset();
  dragFloorRing.visible = false;
  if (dragBadge) dragBadge.style.display = 'none';
  updateSelectionHalo();
  setStatus('全屋刚体与关节已复位至标定平衡态。');
}

function getPatchedUsda() {
  let out = usdaRaw;
  const tunedMatDefs = [];
  for (const [id, p] of Object.entries(propNodes)) {
    const marker = `        def Xform "${id}"`;
    const startIdx = out.indexOf(marker);
    if (startIdx < 0) continue;
    const nextSibling = out.indexOf('\n        def Xform "', startIdx + marker.length);
    const scopeEnd = out.indexOf('\n    }\n', startIdx + marker.length);
    const endIdx = nextSibling >= 0 && (scopeEnd < 0 || nextSibling < scopeEnd) ? nextSibling : (scopeEnd >= 0 ? scopeEnd : out.length);
    let blk = out.slice(startIdx, endIdx);
    blk = blk.replace(/(float physics:mass = )([0-9.eE+-]+)/, `$1${p.params.mass_kg.toFixed(4)}`);
    blk = blk.replace(/(point3f physics:centerOfMass = )\(([^,]+),\s*([^,]+),\s*([^)]+)\)/, (_, prefix, _cx, _cy, existingZ) => `${prefix}(${p.params.com_x.toFixed(4)}, ${p.params.com_y.toFixed(4)}, ${existingZ.trim()})`);
    const fricChanged = Math.abs(p.params.static_friction - p.defaultParams.static_friction) > 1e-4;
    const restChanged = Math.abs(p.params.restitution - p.defaultParams.restitution) > 1e-4;
    if (fricChanged || restChanged) {
      const matName = `${id}_tuned_phys`;
      blk = blk.replace(/rel material:binding:physics = <\/World\/Looks\/[^>]+>/g, `rel material:binding:physics = </World/Looks/${matName}>`);
      const dynFric = Math.max(0.02, p.params.static_friction * 0.80);
      tunedMatDefs.push(`        def Material "${matName}" (\n            prepend apiSchemas = ["UsdPhysicsMaterialAPI"]\n        )\n        {\n            float physics:staticFriction = ${p.params.static_friction.toFixed(4)}\n            float physics:dynamicFriction = ${dynFric.toFixed(4)}\n            float physics:restitution = ${p.params.restitution.toFixed(4)}\n        }`);
    }
    out = out.slice(0, startIdx) + blk + out.slice(endIdx);
  }
  if (tunedMatDefs.length > 0) {
    const anchorIdx = out.indexOf('\n    }\n\n    def Scope "StaticFacility"');
    if (anchorIdx >= 0) out = out.slice(0, anchorIdx) + '\n' + tunedMatDefs.join('\n') + out.slice(anchorIdx);
  }
  return out;
}

function getPatchedXml() {
  let out = xmlRaw;
  for (const [id, p] of Object.entries(propNodes)) {
    const startTag = `<body name="${id}"`;
    const sIdx = out.indexOf(startTag);
    if (sIdx < 0) continue;
    const eIdx = out.indexOf('</body>', sIdx);
    if (eIdx < 0) continue;
    let blk = out.slice(sIdx, eIdx);
    blk = blk.replace(/(<inertial pos=")([^"]+)(" mass=")([^"]+)(")/, (_, a, posStr, b, _m, c) => {
      const parts = posStr.trim().split(/\s+/);
      const existingNegZ = parts.length === 3 ? parts[1] : '0';
      return `${a}${p.params.com_x.toFixed(4)} ${existingNegZ} ${p.params.com_y.toFixed(4)}${b}${p.params.mass_kg.toFixed(4)}${c}`;
    });
    if (Math.abs(p.params.static_friction - p.defaultParams.static_friction) > 1e-4) {
      blk = blk.replace(/(friction=")([0-9.eE+-]+)(\s+[^"]+")/g, `$1${p.params.static_friction.toFixed(4)}$3`);
    }
    if (Math.abs(p.params.restitution - p.defaultParams.restitution) > 1e-4) {
      const dampRatio = THREE.MathUtils.clamp(1.0 - 0.70 * p.params.restitution, 0.35, 1.0);
      blk = blk.replace(/(solref="[0-9.eE+-]+\s+)([0-9.eE+-]+)(")/g, `$1${dampRatio.toFixed(4)}$3`);
    }
    out = out.slice(0, sIdx) + blk + out.slice(eIdx);
  }
  return out;
}

function downloadText(filename, text) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
  a.download = filename; a.click();
}

const drawer = document.getElementById('inspectorDrawer');
const drawerBody = document.getElementById('drawerBody');
let activeTab = 'instance';

function selectInstance(kind, id, openDrawer = false) {
  selectedInstance = { kind, id };
  hasUserSelected = true;
  updateSelectionHalo();
  if (openDrawer && drawer) { activeTab = 'instance'; syncResponsiveChromeOffsets(); drawer.classList.add('open'); }
  if (drawer && drawer.classList.contains('open')) renderDrawer();
}

function addSlider(parent, label, min, max, step, val, fmt, onChange) {
  const row = document.createElement('div');
  row.className = 'slider-row';
  row.innerHTML = `<label>${label}</label><input type="range" min="${min}" max="${max}" step="${step}" value="${val}"><span class="slider-val">${fmt(val)}</span>`;
  const inp = row.querySelector('input'), sp = row.querySelector('.slider-val');
  inp.addEventListener('input', (e) => { const v = parseFloat(e.target.value); sp.textContent = fmt(v); onChange(v); });
  parent.appendChild(row);
}

function renderDrawer() {
  if (!drawerBody) return;
  document.querySelectorAll('[data-tab]').forEach(b => b.classList.toggle('active', b.dataset.tab === activeTab));
  if (activeTab === 'instance') {
    drawerBody.innerHTML = '';
    const hint = document.createElement('div');
    hint.className = 'inst-hint';
    hint.textContent = '点击或拖拽3D场景中任意物体，实时调节质量/摩擦/弹性/质心偏移，支持单物体下落验证与OpenUSD/MJCF导出。';
    drawerBody.appendChild(hint);

    const sel = document.createElement('select');
    sel.className = 'inst-select';
    const ogP = document.createElement('optgroup'); ogP.label = `可自由拖拽刚体 (${Object.keys(propNodes).length})`;
    for (const id of Object.keys(propNodes)) {
      const o = document.createElement('option'); o.value = `prop:${id}`;
      o.textContent = `🧊 ${id} (${propNodes[id].spec.semantic_class})`;
      if (selectedInstance.kind === 'prop' && selectedInstance.id === id) o.selected = true;
      ogP.appendChild(o);
    }
    const ogJ = document.createElement('optgroup'); ogJ.label = `1-DOF 关节 (${Object.keys(jointControllers).length})`;
    for (const id of Object.keys(jointControllers)) {
      const o = document.createElement('option'); o.value = `joint:${id}`;
      o.textContent = `⚙ ${id} (${jointControllers[id].type})`;
      if (selectedInstance.kind === 'joint' && selectedInstance.id === id) o.selected = true;
      ogJ.appendChild(o);
    }
    sel.appendChild(ogP); sel.appendChild(ogJ);
    sel.addEventListener('change', () => { const [k, id] = sel.value.split(':'); selectInstance(k, id, false); });
    drawerBody.appendChild(sel);

    if (selectedInstance.kind === 'prop' && propNodes[selectedInstance.id]) {
      const p = propNodes[selectedInstance.id];
      const nv = (blueprint.materials[p.spec.primary_material] || {}).nonvisual || {};
      const act = document.createElement('div'); act.className = 'inst-actions';
      act.innerHTML = `<button class="pill accent" data-ia="grasp">🤖 机械爪抓取</button><button class="pill" data-ia="drop">▶ 单物体下落</button>`;
      act.querySelector('[data-ia="grasp"]').onclick = () => franka.startCustomGrasp(p.spec.id);
      act.querySelector('[data-ia="drop"]').onclick = () => triggerGravityDrop(p.spec.id);
      drawerBody.appendChild(act);

      const chips = document.createElement('div'); chips.className = 'meta-chips';
      chips.innerHTML = `<span class="meta-chip">colliders:${(p.spec.colliders || []).length}</span><span class="meta-chip">r_sup:${((p.spec.physics?.support_radius_m ?? 0.08) * 1000).toFixed(0)}mm</span><span class="meta-chip">LiDAR:${nv.lidar_reflectivity ?? '-'}</span>`;
      drawerBody.appendChild(chips);

      addSlider(drawerBody, '质量 Mass (kg)', 0.05, 12.0, 0.05, p.params.mass_kg, v => `${v.toFixed(2)}kg`, v => { p.params.mass_kg = v; });
      addSlider(drawerBody, '静摩擦系数 μ', 0.05, 1.20, 0.02, p.params.static_friction, v => v.toFixed(2), v => { p.params.static_friction = v; });
      addSlider(drawerBody, '弹性恢复 e', 0.00, 0.85, 0.02, p.params.restitution, v => v.toFixed(2), v => { p.params.restitution = v; });
      addSlider(drawerBody, '质心高度 COM_y', 0.01, 0.55, 0.01, p.params.com_y, v => `${(v * 100).toFixed(0)}cm`, v => { p.params.com_y = v; });
      addSlider(drawerBody, '质心偏移 COM_x', -0.22, 0.22, 0.005, p.params.com_x, v => `${(v * 100).toFixed(1)}cm`, v => { p.params.com_x = v; });
      addSlider(drawerBody, '下落高度', 0.03, 0.50, 0.01, p.params.drop_height_m, v => `${(v * 100).toFixed(0)}cm`, v => { p.params.drop_height_m = v; });

      const foot = document.createElement('div'); foot.className = 'inst-actions';
      foot.innerHTML = `<button class="pill sm" data-ia="reset">↺ 复位参数</button><button class="pill sm" data-ia="usd">⬇ 导出调参USD</button>`;
      foot.querySelector('[data-ia="reset"]').onclick = () => {
        p.params = { ...p.defaultParams };
        p.grp.position.copy(p.restPos);
        if (p.restQuat) p.grp.quaternion.copy(p.restQuat);
        else p.grp.rotation.set(0, p.restRotY, 0);
        if (p.vel) p.vel.set(0, 0, 0);
        if (p.omega) p.omega.set(0, 0, 0);
        p.tipped = false;
        renderDrawer();
      };
      foot.querySelector('[data-ia="usd"]').onclick = () => downloadText(`${p.spec.id}_tuned.usda`, getPatchedUsda());
      drawerBody.appendChild(foot);
    } else if (selectedInstance.kind === 'joint' && jointControllers[selectedInstance.id]) {
      const j = jointControllers[selectedInstance.id];
      const fmtQ = v => j.type === 'prismatic' ? `${v.toFixed(2)}m` : `${Math.round(THREE.MathUtils.radToDeg(v))}°`;
      addSlider(drawerBody, '目标位置 q', j.lower, j.upper, 0.01, j.targetQ, fmtQ, v => { j.targetQ = v; });
      addSlider(drawerBody, '驱动刚度 kp', 1.0, 60.0, 1.0, j.params.stiffness, v => v.toFixed(0), v => { j.params.stiffness = v; });
      addSlider(drawerBody, '阻尼系数 kd', 0.2, 14.0, 0.2, j.params.damping, v => v.toFixed(1), v => { j.params.damping = v; });
    }
  } else if (activeTab === 'joints') {
    drawerBody.innerHTML = '';
    for (const j of Object.values(jointControllers)) {
      const fmt = v => j.type === 'prismatic' ? `${v.toFixed(2)}m` : `${Math.round(THREE.MathUtils.radToDeg(v))}°`;
      addSlider(drawerBody, j.id, j.lower, j.upper, 0.01, j.q, fmt, v => { j.targetQ = v; j.apply(v); });
    }
  } else if (activeTab === 'pack') {
    drawerBody.innerHTML = `
      <div class="kv-grid">
        <div class="kv-card"><div class="k">自由刚体 Props</div><div class="v">${Object.keys(propNodes).length}</div></div>
        <div class="kv-card"><div class="k">1-DOF 关节 Joints</div><div class="v">${Object.keys(jointControllers).length}</div></div>
        <div class="kv-card"><div class="k">对指抓取点 Grasps</div><div class="v">${(annotations.grasp_affordances || []).length}</div></div>
        <div class="kv-card"><div class="k">ROC 体素精度</div><div class="v">${rocStats ? rocStats.voxel_size_mm + ' mm' : '-'}</div></div>
      </div>
      <div class="inst-actions">
        <button class="pill sm" id="dlUsdBtn">⬇ 下载 scene.usda</button>
        <button class="pill sm" id="dlXmlBtn">⬇ 下载 scene.xml</button>
      </div>
      <pre class="codebox"># SHA-256 Asset Integrity Hash:\n${annotations.asset_hash_sha256}</pre>
    `;
    drawerBody.querySelector('#dlUsdBtn').onclick = () => downloadText('scene.usda', getPatchedUsda());
    drawerBody.querySelector('#dlXmlBtn').onclick = () => downloadText('scene.xml', getPatchedXml());
  } else if (activeTab === 'usda') {
    drawerBody.innerHTML = `<pre class="codebox">${getPatchedUsda().slice(0, 7500).replace(/</g, '&lt;')}</pre>`;
  } else if (activeTab === 'xml') {
    drawerBody.innerHTML = `<pre class="codebox">${getPatchedXml().slice(0, 7500).replace(/</g, '&lt;')}</pre>`;
  } else if (activeTab === 'roc') {
    drawerBody.innerHTML = `<pre class="codebox">${JSON.stringify(rocStats, null, 2)}</pre>`;
  } else if (activeTab === 'r2') {
    drawerBody.innerHTML = '';
    const hint = document.createElement('div');
    hint.className = 'inst-hint';
    hint.textContent = '7-DOF Franka Panda DLS IK 自主操作任务、Verlet 布料风力、流体倾倒与脆性碎裂控制面板。';
    drawerBody.appendChild(hint);

    const firstBrittle = propNodes.glass_candy_jar
      ? 'glass_candy_jar'
      : (Object.values(propNodes).find(p => p.spec.physics?.fracture_threshold_j != null)?.spec.id || Object.keys(propNodes)[0]);
    const firstPick = propNodes.glass_candy_jar
      ? 'glass_candy_jar'
      : ((blueprint.tasks || []).find(t => t.goal_type === 'pick_and_place')?.target_asset_id || Object.keys(propNodes)[0]);
    const firstPrismJoint = jointControllers.kitchen_drawer_upper
      ? 'kitchen_drawer_upper'
      : (Object.values(jointControllers).find(j => j.type === 'prismatic')?.id || Object.keys(jointControllers)[0]);
    const firstRevJoint = jointControllers.glass_cabinet_door_L
      ? 'glass_cabinet_door_L'
      : (Object.values(jointControllers).find(j => j.type === 'revolute')?.id || Object.keys(jointControllers)[0]);

    const taskActions = document.createElement('div');
    taskActions.className = 'inst-actions';
    taskActions.innerHTML = `
      <button class="pill sm accent" data-r2="pour">🦾 倾倒/抓取任务</button>
      <button class="pill sm" data-r2="pick">📦 避障取放测试</button>
      <button class="pill sm" data-r2="drawer">⇄ 拉开滑动关节</button>
      <button class="pill sm" data-r2="vitrine">🚪 拉开铰链门扇</button>
      <button class="pill sm" data-r2="fracture">💥 脆性碎裂测试</button>
      <button class="pill sm" data-r2="reset">↺ 复位全部仿真</button>
    `;
    taskActions.querySelector('[data-r2="pour"]').onclick = () => { resetScene(); franka.runFrankaIKDemo(); };
    taskActions.querySelector('[data-r2="pick"]').onclick = () => { resetScene(); franka.runPickPlaceDemo(firstPick); };
    taskActions.querySelector('[data-r2="drawer"]').onclick = () => { resetScene(); franka.runOpenArticulationDemo(firstPrismJoint); };
    taskActions.querySelector('[data-r2="vitrine"]').onclick = () => { resetScene(); franka.runOpenArticulationDemo(firstRevJoint); };
    taskActions.querySelector('[data-r2="fracture"]').onclick = () => {
      const id = physics.triggerFractureDemo(firstBrittle);
      setStatus(`💥 脆性断裂冲击测试：${id || firstBrittle}（E > 2.0 J）`);
    };
    taskActions.querySelector('[data-r2="reset"]').onclick = () => resetScene();
    drawerBody.appendChild(taskActions);

    addSlider(drawerBody, '布料风速 Wind', 0.0, 2.5, 0.1, clothWindStrength, v => `${v.toFixed(1)}x`, v => {
      clothWindStrength = v;
      physics.setClothWind(v);
    });
  }
}

let clothWindStrength = 1.0;

function runFrankaIKDemoAction() {
  resetScene();
  franka.runFrankaIKDemo();
}
function runClothDemoAction() {
  physics.triggerClothDemo(clothWindStrength);
  setStatus('🧣 Verlet 布料仿真：室内微风驱动窗帘与织物实时飘动...');
}
function runPourDemoAction() {
  resetScene();
  physics.triggerPourDemo();
  setStatus('💧 粒子流体倾倒：容器倾倒水柱与台面积液实时累积...');
}
function runStackingDemoAction() {
  resetScene();
  physics.triggerStackingWallDemo();
  setStatus('🧱 SO(3) 多体堆叠与墙体/柜体 OBB 碰撞仿真已启动...');
}
function triggerFractureDemoAction(propId = null) {
  const defaultBrittle = propNodes.glass_candy_jar
    ? 'glass_candy_jar'
    : (Object.values(propNodes).find(p => p.spec.physics?.fracture_threshold_j != null)?.spec.id || Object.keys(propNodes)[0]);
  const targetId = (typeof propId === 'string' && propId && propNodes[propId]) ? propId : defaultBrittle;
  resetScene();
  const id = physics.triggerFractureDemo(targetId);
  setStatus(`💥 脆性断裂测试：${id || targetId} 高能冲击碎裂！`);
  return id;
}

function syncShaderToggleButtons() {
  const sf = shaderPipeline.getFlags();
  document.querySelectorAll('[data-toggle]').forEach(btn => {
    const key = btn.dataset.toggle;
    if (key in sf) {
      const on = Boolean(sf[key]);
      btn.classList.toggle('shader-on', on);
      btn.setAttribute('aria-pressed', on ? 'true' : 'false');
    }
  });
}
syncShaderToggleButtons();
document.querySelectorAll('[data-toggle]').forEach(btn => {
  btn.addEventListener('click', () => {
    const key = btn.dataset.toggle;
    const cur = shaderPipeline.getFlags();
    if (key in cur) {
      shaderPipeline.setFlags({ [key]: !cur[key] });
      syncShaderToggleButtons();
      const nf = shaderPipeline.getFlags();
      setStatus(`着色器通道 ${key.toUpperCase()} → ${nf[key] ? 'ON' : 'OFF'}`);
    }
  });
});

const btnFrankaIK = document.querySelector('[data-action="franka-ik-demo"]');
if (btnFrankaIK) btnFrankaIK.addEventListener('click', runFrankaIKDemoAction);
const btnCloth = document.querySelector('[data-action="cloth-demo"]');
if (btnCloth) btnCloth.addEventListener('click', runClothDemoAction);
const btnPour = document.querySelector('[data-action="pour-demo"]');
if (btnPour) btnPour.addEventListener('click', runPourDemoAction);
const btnStack = document.querySelector('[data-action="stacking-demo"]');
if (btnStack) btnStack.addEventListener('click', runStackingDemoAction);
const btnFracture = document.querySelector('[data-action="fracture-demo"]');
if (btnFracture) btnFracture.addEventListener('click', () => triggerFractureDemoAction('glass_candy_jar'));

document.querySelectorAll('[data-mode]').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));
document.querySelectorAll('[data-cam]').forEach(b => b.addEventListener('click', () => setCameraPreset(b.dataset.cam)));
document.querySelectorAll('[data-tab]').forEach(b => b.addEventListener('click', () => { activeTab = b.dataset.tab; renderDrawer(); }));

const btnPhoto = document.querySelector('[data-action="photo-compare"]');
if (btnPhoto) btnPhoto.addEventListener('click', () => setPhotoCompareMode(PHOTO_MODES[(photoModeIdx + 1) % PHOTO_MODES.length]));
const btnDrag = document.querySelector('[data-action="free-drag-mode"]');
if (btnDrag) btnDrag.addEventListener('click', (e) => {
  freeDragMode = !freeDragMode;
  if (freeDragMode) pickGraspMode = false;
  e.currentTarget.classList.toggle('drag-on', freeDragMode);
  const pg = document.querySelector('[data-action="pick-grasp-mode"]');
  if (pg) pg.classList.remove('drag-on');
});
const btnPick = document.querySelector('[data-action="pick-grasp-mode"]');
if (btnPick) btnPick.addEventListener('click', (e) => {
  pickGraspMode = !pickGraspMode;
  if (pickGraspMode) freeDragMode = false;
  e.currentTarget.classList.toggle('drag-on', pickGraspMode);
  if (btnDrag) btnDrag.classList.toggle('drag-on', freeDragMode);
});
const btnDrop = document.querySelector('[data-action="gravity-drop"]');
if (btnDrop) btnDrop.addEventListener('click', () => triggerGravityDrop(null));
let artOpen = false;
const btnArt = document.querySelector('[data-action="articulate-all"]');
if (btnArt) btnArt.addEventListener('click', () => {
  artOpen = !artOpen;
  for (const j of Object.values(jointControllers)) j.targetQ = artOpen ? j.upper * 0.90 : j.lower;
  setStatus(artOpen ? `正在展开全屋 ${Object.keys(jointControllers).length} 个 1-DOF 关节...` : '正在闭合全屋关节...');
});
const btnGrasp = document.querySelector('[data-action="grasp-demo"]');
if (btnGrasp) btnGrasp.addEventListener('click', triggerGraspDemo);
const btnInsp = document.querySelector('[data-action="toggle-inspector"]');
if (btnInsp) btnInsp.addEventListener('click', () => {
  syncResponsiveChromeOffsets();
  if (drawer) {
    drawer.classList.toggle('open');
    if (drawer.classList.contains('open')) renderDrawer();
  }
});
const btnClose = document.getElementById('btnCloseDrawer');
if (btnClose) btnClose.addEventListener('click', () => drawer?.classList.remove('open'));
const btnReset = document.querySelector('[data-action="reset-scene"]');
if (btnReset) btnReset.addEventListener('click', resetScene);

function onResize() {
  syncResponsiveChromeOffsets();
  const w = canvasWrap.clientWidth || window.innerWidth;
  const h = canvasWrap.clientHeight || window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  shaderPipeline.resize(w, h);
}
window.addEventListener('resize', onResize);
if (typeof ResizeObserver !== 'undefined') {
  const chromeRo = new ResizeObserver(() => syncResponsiveChromeOffsets());
  if (topbarEl) chromeRo.observe(topbarEl);
  if (bottombarEl) chromeRo.observe(bottombarEl);
  chromeRo.observe(viewport);
}
syncResponsiveChromeOffsets();

let staticTotalTriangles = 0;
for (const m of visualMeshes) {
  const g = m.geometry;
  if (!g) continue;
  const idxCount = g.index ? g.index.count : (g.attributes.position ? g.attributes.position.count : 0);
  const mult = m.isInstancedMesh ? m.count : 1;
  staticTotalTriangles += Math.floor((idxCount / 3) * mult);
}

// Expose R1 APIs + R2 Telemetry Contract (`window.__SIM_STATE__`)
const apiObj = {
  setPhotoCompareMode,
  applyWipe,
  setCameraPreset,
  triggerGravityDrop,
  resetScene,
  runFrankaIKDemo: runFrankaIKDemoAction,
  runClothDemo: runClothDemoAction,
  runPourDemo: runPourDemoAction,
  runStackingDemo: runStackingDemoAction,
  triggerFractureDemo: (propId) => triggerFractureDemoAction(propId),
  runOpenArticulationDemo: (jid) => { resetScene(); franka.runOpenArticulationDemo(jid); },
  runPickPlaceDemo: (pid) => { resetScene(); franka.runPickPlaceDemo(pid); },
  setShaderFlags: (f) => { shaderPipeline.setFlags(f); syncShaderToggleButtons(); },
  getPropPos: (id) => propNodes[id] ? propNodes[id].grp.position.toArray() : null,
  getPropTiltDeg: (id) => propNodes[id] ? THREE.MathUtils.radToDeg(Math.hypot(propNodes[id].tiltX, propNodes[id].tiltZ)) : null,
  projectPropScreen: (id) => {
    const p = propNodes[id]; if (!p) return null;
    const comY = p.spec.physics?.com_local?.[1] ?? 0.1;
    const v = p.grp.position.clone().add(new THREE.Vector3(0, comY, 0)).project(camera);
    const r = renderer.domElement.getBoundingClientRect();
    return { x: r.left + (v.x * 0.5 + 0.5) * r.width, y: r.top + (-v.y * 0.5 + 0.5) * r.height };
  },
  setPropParam: (id, key, val) => physics.applyParam(id, key, val),
  selectInstance,
  setMode,
};
window.__SIMREADY_V6__ = apiObj;
window.__SIMREADY_V5__ = apiObj;
window.__SIMREADY_V4__ = apiObj;

function buildSimStateSnapshot() {
  const propsSnap = {};
  for (const [id, p] of Object.entries(propNodes)) {
    propsSnap[id] = {
      pos: p.grp.position.toArray().map(v => Number(v.toFixed(4))),
      tiltDeg: Number(THREE.MathUtils.radToDeg(Math.hypot(p.tiltX, p.tiltZ)).toFixed(2)),
      tipped: p.tipped,
      fractured: Boolean(p.fractured),
      active: p.activePhysics,
    };
  }
  const jointsSnap = {};
  for (const [id, j] of Object.entries(jointControllers)) {
    jointsSnap[id] = { q: Number(j.q.toFixed(4)), targetQ: Number(j.targetQ.toFixed(4)), type: j.type };
  }
  const robotTel = franka.getTelemetry();
  const physTel = physics.getTelemetry();
  const clothTel = physics.getClothFluidTelemetry();
  const shTel = shaderPipeline.getFlags();
  const triCount = Math.max(staticTotalTriangles, renderer.info.render.triangles || 0);
  return {
    schemaVersion: blueprint.schema_version,
    sceneId: blueprint.meta.scene_id,
    mode: currentMode,
    camPreset: currentCam,
    props: propsSnap,
    joints: jointsSnap,
    robotIK: robotTel,
    robot: robotTel,
    physicsSO3: physTel,
    physics: physTel,
    clothFluid: clothTel,
    deformables: clothTel,
    shaderFlags: shTel,
    shaders: shTel,
    scene: { totalTriangles: triCount },
  };
}
const simStateFn = () => buildSimStateSnapshot();
Object.defineProperties(simStateFn, {
  schemaVersion: { get: () => blueprint.schema_version },
  sceneId: { get: () => blueprint.meta.scene_id },
  mode: { get: () => currentMode },
  camPreset: { get: () => currentCam },
  robotIK: { get: () => franka.getTelemetry() },
  robot: { get: () => franka.getTelemetry() },
  physicsSO3: { get: () => physics.getTelemetry() },
  physics: { get: () => physics.getTelemetry() },
  clothFluid: { get: () => physics.getClothFluidTelemetry() },
  deformables: { get: () => physics.getClothFluidTelemetry() },
  shaderFlags: { get: () => shaderPipeline.getFlags() },
  shaders: { get: () => shaderPipeline.getFlags() },
  scene: { get: () => ({ totalTriangles: Math.max(staticTotalTriangles, renderer.info.render.triangles || 0) }) },
});
window.__SIM_STATE__ = simStateFn;

const clock = new THREE.Clock();
const _orbitRayDir = new THREE.Vector3();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.04);
  physics.step(dt);
  franka.step(dt);
  if (selectionBox?.visible) updateSelectionHalo();
  controls.update();
  if (currentCam !== 'top' && camera.position.y < y1 - 0.01) {
    _orbitRayDir.subVectors(camera.position, controls.target);
    let tMax = 1.0;
    const pad = 0.22;
    const tx = controls.target.x, ty = controls.target.y, tz = controls.target.z;
    if (_orbitRayDir.x > 1e-5) tMax = Math.min(tMax, Math.max(0.05, (x1 - pad - tx) / _orbitRayDir.x));
    else if (_orbitRayDir.x < -1e-5) tMax = Math.min(tMax, Math.max(0.05, (x0 + pad - tx) / _orbitRayDir.x));
    if (_orbitRayDir.y > 1e-5) tMax = Math.min(tMax, Math.max(0.05, (y1 - pad - ty) / _orbitRayDir.y));
    else if (_orbitRayDir.y < -1e-5) tMax = Math.min(tMax, Math.max(0.05, (y0 + 0.15 - ty) / _orbitRayDir.y));
    if (_orbitRayDir.z > 1e-5) tMax = Math.min(tMax, Math.max(0.05, (z1 - pad - tz) / _orbitRayDir.z));
    else if (_orbitRayDir.z < -1e-5) tMax = Math.min(tMax, Math.max(0.05, (z0 + pad - tz) / _orbitRayDir.z));
    if (tMax < 1.0) {
      camera.position.copy(controls.target).addScaledVector(_orbitRayDir, tMax);
    }
  }
  updateCeilingVisibility();
  shaderPipeline.render(dt);
}
animate();
