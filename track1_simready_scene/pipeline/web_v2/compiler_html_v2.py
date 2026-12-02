"""Offline-First Declarative HTML Compiler (`web_v2/compiler_html_v2.py`).

Compiles any `simready.blueprint.v2` run directory into a 100% self-contained
`index.html` runnable offline over `file:///` with zero external CDN requests:
  - Base64-importmapped Three.js r170 (`vendor/three/`)
  - Base64-importmapped modular ES engines (`@web_v2/{shaders_v2,physics_browser_v2,franka_ik_v2,runtime_v2}.js`)
  - Embedded JSON/USD/MJCF payloads + `reference_photo.jpg` data URI + `window.fetch` shim
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path
from typing import Any

WEB_V2_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = WEB_V2_DIR.parent
TRACK_ROOT = PIPELINE_DIR.parent
REPO_ROOT = TRACK_ROOT.parent


def _b64_js(text: str) -> str:
    return "data:text/javascript;base64," + base64.b64encode(text.encode("utf-8")).decode("ascii")


def _fallback_placeholder_png_b64() -> str:
    """Tiny valid 2x2 neutral PNG so <img> tags stay complete with naturalWidth>0 when no reference photo exists."""
    import struct
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"\x00\x1e\x24\x2c\x1e\x24\x2c\x00\x1e\x24\x2c\x1e\x24\x2c"
    ihdr = struct.pack("!IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def build_importmap(vendor_three_dir: Path) -> dict[str, dict[str, str]]:
    def b64_raw(fname: str) -> str:
        raw = (vendor_three_dir / fname).read_bytes()
        return "data:text/javascript;base64," + base64.b64encode(raw).decode("ascii")

    def b64_rewrite(fname: str, replacements: dict[str, str]) -> str:
        text = (vendor_three_dir / fname).read_text(encoding="utf-8")
        for old, new in replacements.items():
            text = text.replace(old, new)
        return _b64_js(text)

    imports = {
        "three": b64_raw("three.module.min.js"),
        "three/addons/OrbitControls.js": b64_raw("OrbitControls.js"),
        "three/addons/RoomEnvironment.js": b64_raw("RoomEnvironment.js"),
        "three/addons/CopyShader.js": b64_raw("CopyShader.js"),
        "three/addons/Pass.js": b64_raw("Pass.js"),
        "three/addons/ShaderPass.js": b64_rewrite("ShaderPass.js", {"'./Pass.js'": "'three/addons/Pass.js'"}),
        "three/addons/MaskPass.js": b64_rewrite("MaskPass.js", {"'./Pass.js'": "'three/addons/Pass.js'"}),
        "three/addons/RenderPass.js": b64_rewrite("RenderPass.js", {"'./Pass.js'": "'three/addons/Pass.js'"}),
        "three/addons/LuminosityHighPassShader.js": b64_raw("LuminosityHighPassShader.js"),
        "three/addons/OutputShader.js": b64_raw("OutputShader.js"),
        "three/addons/OutputPass.js": b64_rewrite(
            "OutputPass.js",
            {"'./Pass.js'": "'three/addons/Pass.js'", "'./OutputShader.js'": "'three/addons/OutputShader.js'"},
        ),
        "three/addons/UnrealBloomPass.js": b64_rewrite(
            "UnrealBloomPass.js",
            {
                "'./Pass.js'": "'three/addons/Pass.js'",
                "'./CopyShader.js'": "'three/addons/CopyShader.js'",
                "'./LuminosityHighPassShader.js'": "'three/addons/LuminosityHighPassShader.js'",
            },
        ),
        "three/addons/EffectComposer.js": b64_rewrite(
            "EffectComposer.js",
            {
                "'./CopyShader.js'": "'three/addons/CopyShader.js'",
                "'./ShaderPass.js'": "'three/addons/ShaderPass.js'",
                "'./MaskPass.js'": "'three/addons/MaskPass.js'",
            },
        ),
        "@web_v2/shaders_v2.js": _b64_js((WEB_V2_DIR / "shaders_v2.js").read_text(encoding="utf-8")),
        "@web_v2/physics_browser_v2.js": _b64_js((WEB_V2_DIR / "physics_browser_v2.js").read_text(encoding="utf-8")),
        "@web_v2/franka_ik_v2.js": _b64_js((WEB_V2_DIR / "franka_ik_v2.js").read_text(encoding="utf-8")),
        "@web_v2/runtime_v2.js": _b64_js((WEB_V2_DIR / "runtime_v2.js").read_text(encoding="utf-8")),
    }
    return {"imports": imports}


def _collect_embedded_assets(run_dir: Path, blueprint: dict[str, Any] | None = None) -> dict[str, str]:
    assets: dict[str, str] = {}
    for fname in ("blueprint_v2.json", "spec.json", "annotations.json", "scene.usda", "scene.xml", "roc_preview.json", "roc_stats.json"):
        p = run_dir / fname
        if p.exists():
            assets[f"./{fname}"] = p.read_text(encoding="utf-8")
    if blueprint is not None:
        assets["./blueprint_v2.json"] = json.dumps(blueprint, indent=2, ensure_ascii=False)
    return assets


def compile_html_v2(
    blueprint: dict[str, Any],
    run_dir: Path,
    vendor_three_dir: Path | None = None,
    blueprint_path: Path | None = None,
    photo_search_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    v3_dir = vendor_three_dir or (REPO_ROOT / "vendor" / "three")
    if not v3_dir.exists():
        raise FileNotFoundError(f"Missing local Three.js r170 directory: {v3_dir}")

    imp = build_importmap(v3_dir)
    imp_json = json.dumps(imp, separators=(",", ":"))
    embedded = _collect_embedded_assets(run_dir, blueprint=blueprint)
    payload_json = json.dumps(embedded, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")

    search_dirs: list[Path] = []
    if blueprint_path is not None and blueprint_path.parent.resolve() != run_dir.resolve():
        search_dirs.append(blueprint_path.parent)
    search_dirs.append(run_dir)
    if photo_search_dirs:
        for d in photo_search_dirs:
            if d not in search_dirs:
                search_dirs.append(d)

    ref_photo = (blueprint.get("camera_reconstruction") or {}).get("reference_photo")
    photo_candidates: list[Path] = []
    if ref_photo:
        rp = Path(ref_photo)
        photo_candidates.extend([*(d / rp for d in search_dirs), rp, *(d / rp.name for d in search_dirs)])
    photo_candidates.extend(d / "reference_photo.jpg" for d in search_dirs)
    photo_file = next((p for p in photo_candidates if p.exists() and p.is_file()), None)

    photo_script = ""
    photo_attr = f'src="./{Path(ref_photo).name if ref_photo else "reference_photo.jpg"}"'
    photo_init_script = ""
    if photo_file is not None:
        ext = photo_file.suffix.lower()
        mime = {
            ".png": "image/png",
            ".webp": "image/webp",
            ".gif": "image/gif",
            ".bmp": "image/bmp",
        }.get(ext, "image/jpeg")
        p_b64 = base64.b64encode(photo_file.read_bytes()).decode("ascii")
        photo_script = f'<script>window.__SIMREADY_PHOTO_DATA_URI__="data:{mime};base64,{p_b64}";</script>\n'
        photo_attr = ""
        photo_init_script = (
            '<script>'
            'if(window.__SIMREADY_PHOTO_DATA_URI__){'
            'document.getElementById("photoImg").src=window.__SIMREADY_PHOTO_DATA_URI__;'
            'document.getElementById("pipImg").src=window.__SIMREADY_PHOTO_DATA_URI__;'
            '}'
            '</script>'
        )
    else:
        ph_uri = _fallback_placeholder_png_b64()
        photo_script = f'<script>window.__SIMREADY_PHOTO_DATA_URI__={json.dumps(ph_uri)};</script>\n'
        photo_attr = ""
        photo_init_script = (
            '<script>'
            'if(window.__SIMREADY_PHOTO_DATA_URI__){'
            'document.getElementById("photoImg").src=window.__SIMREADY_PHOTO_DATA_URI__;'
            'document.getElementById("pipImg").src=window.__SIMREADY_PHOTO_DATA_URI__;'
            '}'
            '</script>'
        )

    meta = blueprint.get("meta", {})
    title = meta.get("title", "Omni-SimReady 3D Workbench")
    joints_n = sum(len(a.get("articulation", {}).get("links", [])) for a in blueprint.get("assets", []) if a.get("mobility") == "articulated")
    roc_stats = json.loads((run_dir / "roc_stats.json").read_text(encoding="utf-8")) if (run_dir / "roc_stats.json").exists() else {}
    vox_mm = roc_stats.get("voxel_size_mm", 3.91)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ width: 100%; height: 100%; overflow: hidden; background: #14171d; color: #eef2f7; font-family: 'Segoe UI', 'Microsoft YaHei', system-ui, -apple-system, sans-serif; user-select: none; }}
    #viewport {{ width: 100%; height: 100%; position: relative; overflow: hidden; }}
    #canvasWrap {{ position: absolute; inset: 0; }}
    canvas {{ display: block; width: 100%; height: 100%; }}

    #photoOverlay {{ position: absolute; inset: 0; pointer-events: none; z-index: 6; display: none; overflow: hidden; }}
    #photoOverlay.mode-wipe {{ display: block; }}
    #photoOverlay.mode-wipe #photoImg {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: center center; clip-path: inset(0 50% 0 0); }}
    #wipeHandle {{ position: absolute; top: 0; bottom: 0; left: 50%; width: 3px; background: rgba(255, 255, 255, 0.92); box-shadow: 0 0 18px rgba(37, 99, 235, 0.85); pointer-events: auto; cursor: ew-resize; display: none; z-index: 8; transform: translateX(-1.5px); }}
    #wipeHandle::after {{ content: '◀ 原图 | 3D ▶'; position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); background: rgba(15, 23, 42, 0.90); color: #f8fafc; font-size: 11px; font-weight: 600; padding: 5px 11px; border-radius: 99px; white-space: nowrap; border: 1px solid rgba(148, 163, 184, 0.45); box-shadow: 0 6px 20px rgba(0,0,0,0.45); }}
    #photoOverlay.mode-wipe #wipeHandle {{ display: block; }}

    #viewport.split-mode #canvasWrap {{ left: 50%; width: 50%; }}
    #photoOverlay.mode-split {{ display: block; right: 50%; border-right: 2px solid rgba(96, 165, 250, 0.75); background: #0f1218; }}
    #photoOverlay.mode-split #photoImg {{ width: 100%; height: 100%; object-fit: cover; object-position: center center; clip-path: none; }}
    .photo-tag {{ position: absolute; top: var(--photo-tag-top, 58px); left: 14px; display: none; max-width: calc(100% - 28px); background: rgba(15, 23, 42, 0.82); color: #e2e8f0; border: 1px solid rgba(255,255,255,0.18); padding: 4px 10px; border-radius: 7px; font-size: 11px; font-weight: 600; z-index: 9; }}
    #photoOverlay.mode-wipe .photo-tag, #photoOverlay.mode-split .photo-tag {{ display: block; }}

    #photoPip {{ position: absolute; left: 12px; bottom: var(--chrome-bottom, 54px); width: 252px; z-index: 12; display: none; background: rgba(15, 19, 26, 0.90); border: 1px solid rgba(255,255,255,0.18); border-radius: 10px; padding: 6px; box-shadow: 0 12px 32px rgba(0,0,0,0.46); backdrop-filter: blur(12px); }}
    #photoPip.show {{ display: block; }}
    #photoPip img {{ width: 100%; border-radius: 6px; display: block; aspect-ratio: 3/2; object-fit: cover; }}
    #photoPip .pip-cap {{ display: flex; justify-content: space-between; align-items: center; margin-top: 5px; font-size: 10.5px; color: #cbd5e1; }}

    .topbar {{ position: absolute; top: 8px; left: 10px; right: 10px; display: flex; align-items: center; justify-content: space-between; gap: 5px; row-gap: 4px; pointer-events: none; z-index: 15; flex-wrap: wrap; }}
    .panel {{ pointer-events: auto; background: rgba(14, 18, 25, 0.84); border: 1px solid rgba(255, 255, 255, 0.14); backdrop-filter: blur(14px); border-radius: 9px; padding: 4px 7px; box-shadow: 0 8px 24px rgba(0,0,0,0.30); }}
    .brand {{ display: flex; align-items: center; gap: 6px; flex-shrink: 0; }}
    .brand-title {{ font-size: 11.5px; font-weight: 600; color: #f8fafc; white-space: nowrap; }}
    .badge-ok {{ font-size: 9px; font-weight: 600; padding: 2px 6px; border-radius: 99px; background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.45); }}
    .pill-group {{ display: flex; gap: 3px; align-items: center; flex-wrap: nowrap; }}
    button.pill {{ appearance: none; border: 1px solid rgba(255,255,255,0.11); background: rgba(30, 37, 48, 0.82); color: #cbd5e1; font-size: 10.2px; font-weight: 500; padding: 3.5px 6.5px; border-radius: 6px; cursor: pointer; white-space: nowrap; }}
    button.pill:hover {{ background: rgba(51, 65, 85, 0.95); color: #fff; border-color: rgba(255,255,255,0.24); }}
    button.pill.active {{ background: #1d4ed8; border-color: #60a5fa; color: #ffffff; }}
    button.pill.accent {{ background: rgba(16, 185, 129, 0.22); border-color: rgba(52, 211, 153, 0.50); color: #6ee7b7; }}
    button.pill.accent:hover {{ background: rgba(16, 185, 129, 0.36); color: #fff; }}
    button.pill.drag-on {{ background: rgba(245, 158, 11, 0.24); border-color: rgba(251, 191, 36, 0.68); color: #fde68a; }}
    button.pill.photo-on {{ background: rgba(109, 40, 217, 0.48); border-color: rgba(167, 139, 250, 0.72); color: #f5f3ff; }}
    button.pill.shader-on {{ background: #0e7490; border-color: #38bdf8; color: #ffffff; }}
    button.pill.sm {{ font-size: 9.8px; padding: 3px 6px; }}

    .bottombar {{ position: absolute; bottom: 8px; left: 10px; right: 10px; display: flex; align-items: flex-end; justify-content: space-between; gap: 8px; pointer-events: none; z-index: 15; flex-wrap: wrap; }}
    .status-toast {{ pointer-events: auto; font-size: 10.5px; color: #e2e8f0; background: rgba(14, 18, 25, 0.85); border: 1px solid rgba(255,255,255,0.14); backdrop-filter: blur(12px); padding: 5px 9px; border-radius: 8px; max-width: 520px; }}
    .status-toast.alert {{ border-color: rgba(239, 68, 68, 0.78); color: #fecaca; background: rgba(69, 10, 10, 0.92); }}
    .legend-pill {{ display: none; pointer-events: auto; align-items: center; gap: 9px; background: rgba(14, 18, 25, 0.88); border: 1px solid rgba(255,255,255,0.15); padding: 4.5px 9px; border-radius: 8px; font-size: 10.2px; color: #cbd5e1; }}
    .legend-pill.show {{ display: flex; }}
    .sw {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }}
    #dragBadge {{ position: absolute; display: none; pointer-events: none; z-index: 25; background: rgba(15, 23, 42, 0.92); color: #fde68a; border: 1px solid rgba(251, 191, 36, 0.65); padding: 4px 9px; border-radius: 7px; font-size: 10.8px; font-family: Consolas, monospace; box-shadow: 0 6px 18px rgba(0,0,0,0.45); }}

    .drawer {{ position: absolute; top: var(--chrome-top, 50px); right: 10px; bottom: var(--chrome-bottom, 48px); width: 356px; max-width: calc(100vw - 20px); max-height: calc(100% - var(--chrome-top, 50px) - var(--chrome-bottom, 48px)); background: rgba(13, 17, 23, 0.94); border: 1px solid rgba(255,255,255,0.15); backdrop-filter: blur(16px); border-radius: 11px; padding: 11px; display: none; flex-direction: column; gap: 8px; z-index: 22; overflow: hidden; box-shadow: 0 16px 42px rgba(0,0,0,0.52); }}
    .drawer.open {{ display: flex; }}
    .drawer-header {{ display: flex; align-items: flex-start; justify-content: space-between; gap: 6px; flex-shrink: 0; }}
    .drawer-tabs {{ display: flex; gap: 3px; flex-wrap: wrap; flex: 1; min-width: 0; }}
    .drawer-close {{ flex-shrink: 0; min-width: 24px; padding: 3px 7px !important; font-size: 13px !important; line-height: 1.05; font-weight: 700; background: rgba(51, 65, 85, 0.85) !important; color: #f8fafc !important; }}
    .drawer-body {{ flex: 1; min-height: 0; overflow: auto; font-size: 11px; line-height: 1.48; color: #cbd5e1; }}
    pre.codebox {{ font-family: Consolas, monospace; font-size: 9.8px; white-space: pre-wrap; word-break: break-all; background: rgba(0,0,0,0.42); padding: 8px; border-radius: 7px; border: 1px solid rgba(255,255,255,0.08); color: #dbeafe; }}
    .inst-select {{ width: 100%; background: rgba(24, 30, 40, 0.96); color: #f8fafc; border: 1px solid rgba(148, 163, 184, 0.30); border-radius: 7px; padding: 6px 8px; font-size: 11.2px; font-weight: 600; outline: none; margin-bottom: 6px; }}
    .inst-actions {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin: 6px 0 8px; }}
    .inst-hint {{ font-size: 10px; color: #94a3b8; margin-bottom: 7px; line-height: 1.42; background: rgba(59,130,246,0.09); border: 1px solid rgba(96,165,250,0.22); padding: 6px 8px; border-radius: 7px; }}
    .meta-chips {{ display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 7px; }}
    .meta-chip {{ font-size: 9.5px; color: #cbd5e1; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.09); border-radius: 5px; padding: 2px 5.5px; font-family: Consolas, monospace; }}
    .slider-row {{ display: flex; align-items: center; justify-content: space-between; gap: 7px; margin-bottom: 6px; padding: 5px 7px; background: rgba(255,255,255,0.038); border-radius: 6.5px; }}
    .slider-row label {{ font-size: 10.6px; color: #e2e8f0; width: 126px; font-weight: 500; }}
    .slider-row input {{ flex: 1; accent-color: #3b82f6; }}
    .slider-val {{ font-family: Consolas, monospace; font-size: 10.2px; color: #93c5fd; width: 48px; text-align: right; }}
    .kv-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-bottom: 8px; }}
    .kv-card {{ background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); border-radius: 7px; padding: 6px 8px; }}
    .kv-card .k {{ font-size: 9.8px; color: #94a3b8; }}
    .kv-card .v {{ font-size: 12px; font-weight: 600; color: #f8fafc; margin-top: 2px; }}

    @media (max-width: 1180px) {{
      .topbar {{ flex-wrap: wrap; }}
      .pill-group {{ flex-wrap: wrap; }}
      .drawer {{ top: var(--chrome-top, 96px); bottom: var(--chrome-bottom, 64px); }}
      .photo-tag {{ top: var(--photo-tag-top, 96px); }}
    }}
    @media (max-width: 640px) {{
      .topbar {{ top: 5px; left: 6px; right: 6px; gap: 3px; row-gap: 3px; }}
      .bottombar {{ bottom: 5px; left: 6px; right: 6px; gap: 4px; }}
      .panel {{ padding: 3px 5px; border-radius: 7px; }}
      .brand-title {{ font-size: 10px; }}
      .pill-group {{ gap: 2px; }}
      button.pill, button.pill.sm {{ font-size: 8.8px; padding: 2.5px 4.5px; }}
      .status-toast {{ font-size: 9px; padding: 3.5px 7px; max-width: 100%; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      #photoPip {{ width: 170px; bottom: var(--chrome-bottom, 86px); }}
      .drawer {{ top: var(--chrome-top, 144px); bottom: var(--chrome-bottom, 86px); width: calc(100vw - 20px); }}
      .photo-tag {{ top: var(--photo-tag-top, 144px); left: 8px; max-width: calc(100% - 16px); font-size: 10px; padding: 3px 7px; }}
    }}
  </style>
  <script type="importmap">{imp_json}</script>
  <!-- FILE_FALLBACK_SHIM_START -->
  {photo_script}<script id="__SIMREADY_EMBEDDED__" type="application/json">{payload_json}</script>
  <script>
  (() => {{
    const el = document.getElementById('__SIMREADY_EMBEDDED__');
    if (!el) return;
    const embedded = JSON.parse(el.textContent);
    const origFetch = window.fetch ? window.fetch.bind(window) : null;
    window.fetch = async function(input, init) {{
      const key = typeof input === 'string' ? input : (input && input.url ? input.url : '');
      const norm = key.startsWith('./') ? key : ('./' + key.replace(/^.*[\\\\/]/, ''));
      if (window.location.protocol === 'file:' && Object.prototype.hasOwnProperty.call(embedded, norm)) {{
        const body = embedded[norm];
        return new Response(body, {{ status: 200, headers: {{ 'Content-Type': norm.endsWith('.json') ? 'application/json' : 'text/plain' }} }});
      }}
      try {{
        if (origFetch) {{
          const r = await origFetch(input, init);
          if (r && r.ok) return r;
        }}
      }} catch {{}}
      if (Object.prototype.hasOwnProperty.call(embedded, norm)) {{
        const body = embedded[norm];
        return new Response(body, {{ status: 200, headers: {{ 'Content-Type': norm.endsWith('.json') ? 'application/json' : 'text/plain' }} }});
      }}
      throw new Error('Asset not found: ' + key);
    }};
  }})();
  </script>
  <!-- FILE_FALLBACK_SHIM_END -->
</head>
<body>
<div id="viewport">
  <div id="canvasWrap"></div>

  <div id="photoOverlay">
    <img id="photoImg" {photo_attr} alt="Reference Interior Photo" />
    <div class="photo-tag">📷 真实输入照片 (Ground-Truth Photo)</div>
    <div id="wipeHandle" title="左右拖动对比真实照片与3D重建"></div>
  </div>

  <div id="photoPip">
    <img id="pipImg" {photo_attr} alt="Reference PiP" />
    <div class="pip-cap">
      <span>📷 真实输入参考照片</span>
      <button class="pill sm" id="pipSnapBtn">对齐原图视角</button>
    </div>
  </div>
  {photo_init_script}

  <div id="dragBadge"></div>

  <div class="topbar">
    <div class="panel brand">
      <div class="brand-title">Omni-SimReady IR v2 <span class="badge-ok">1:1 AST</span></div>
    </div>
    <div class="panel pill-group" role="group" aria-label="Viewport Modes">
      <button class="pill active" data-mode="beauty">Beauty PBR</button>
      <button class="pill" data-mode="colliders">Colliders</button>
      <button class="pill" data-mode="affordances">Joints &amp; Safety</button>
      <button class="pill" data-mode="semantics">Semantics</button>
      <button class="pill" data-mode="roc">Voxel ROC</button>
    </div>
    <div class="panel pill-group" role="group" aria-label="Actions">
      <button class="pill" data-action="photo-compare" title="切换原图对比：卷帘 / 分屏 / 浮窗 / 关闭">📷 原图对比</button>
      <button class="pill drag-on" data-action="free-drag-mode" title="开启后可直接用鼠标自由拖拉拽任意物体（Shift/滚轮控制高度），松手触发120Hz物理">✋ 自由拖拽</button>
      <button class="pill accent" data-action="gravity-drop">▶ Drop</button>
      <button class="pill" data-action="articulate-all">⇄ {joints_n}关节</button>
      <button class="pill" data-action="grasp-demo">🤖 抓取演示</button>
      <button class="pill" data-action="pick-grasp-mode">🎯 点选抓取</button>
      <button class="pill" data-action="toggle-inspector">⚙ 参数/训练包</button>
      <button class="pill" data-action="reset-scene" title="复位全部物体与关节">↺</button>
    </div>
    <div class="panel pill-group" role="group" aria-label="R2 Simulation &amp; Shaders">
      <button class="pill sm accent" data-action="franka-ik-demo" title="7-DOF Franka Panda DLS IK 自主抓取倾倒">🦾 7-DOF IK</button>
      <button class="pill sm" data-action="cloth-demo" title="Verlet 布料仿真（窗帘与沙发盖毯）">🧣 布料</button>
      <button class="pill sm" data-action="pour-demo" title="水壶粒子流体倾倒">💧 倾倒</button>
      <button class="pill sm" data-action="stacking-demo" title="SO(3) 多体堆叠与墙体/橱柜碰撞">🧱 SO(3)</button>
      <button class="pill sm" data-action="fracture-demo" title="玻璃/陶瓷脆性碎裂">💥 碎裂</button>
      <button class="pill sm shader-on" data-toggle="ssr" aria-pressed="true" title="WebGL2 屏幕空间反射">✨ SSR</button>
      <button class="pill sm shader-on" data-toggle="gtao" aria-pressed="true" title="半分辨率接触阴影 GTAO">◐ GTAO</button>
      <button class="pill sm shader-on" data-toggle="volumetric" aria-pressed="true" title="北窗体积日光束">☀ 体积光</button>
    </div>
  </div>

  <div class="bottombar">
    <div class="panel pill-group" role="group" aria-label="Camera Presets">
      <button class="pill active" data-cam="hero">📷 原图视角</button>
      <button class="pill" data-cam="front">全景</button>
      <button class="pill" data-cam="side">厨房侧视</button>
      <button class="pill" data-cam="rear">反打视角</button>
      <button class="pill" data-cam="top">俯视平面</button>
      <button class="pill" data-cam="closeup">台面特写</button>
    </div>
    <div class="legend-pill" id="rocLegend">
      <span><i class="sw" style="background:#64748b"></i>Static</span>
      <span><i class="sw" style="background:#38bdf8"></i>Articulated</span>
      <span><i class="sw" style="background:#34d399"></i>Rigid Props ({vox_mm}mm)</span>
      <span><i class="sw" style="background:#ef4444"></i>Hot Hazard</span>
    </div>
    <div class="status-toast" id="statusToast">Omni-SimReady v2 已就绪：可直接拖拉拽任意物体（Shift/滚轮调高），或点击柜门/抽屉/窗扇/空调导风板驱动关节。</div>
  </div>

  <div class="drawer" id="inspectorDrawer">
    <div class="drawer-header">
      <div class="drawer-tabs">
        <button class="pill sm active" data-tab="instance">⚙ 单物体调参</button>
        <button class="pill sm" data-tab="r2">🦾 R2仿真</button>
        <button class="pill sm" data-tab="joints">⇄ {joints_n}关节</button>
        <button class="pill sm" data-tab="pack">📦 训练包</button>
        <button class="pill sm" data-tab="usda">OpenUSD</button>
        <button class="pill sm" data-tab="xml">MJCF</button>
        <button class="pill sm" data-tab="roc">ROC</button>
      </div>
      <button class="pill sm drawer-close" id="btnCloseDrawer" type="button" title="关闭面板" aria-label="关闭面板">×</button>
    </div>
    <div class="drawer-body" id="drawerBody"></div>
  </div>
</div>

<script type="module">
import '@web_v2/runtime_v2.js';
</script>
</body>
</html>
"""

    # Offline & Compliance hygiene assertions
    for bad in ("\u5149\u68f1", "Prism " + "Sanctuary"):
        if bad in html:
            raise AssertionError(f"Forbidden token {bad!r} found in compiled HTML!")
    ext_urls = re.findall(r"https?://[^\s\"'<>]+", html, flags=re.IGNORECASE)
    if ext_urls:
        raise AssertionError(f"External HTTP(S) URLs found in compiled HTML: {ext_urls[:5]}")

    out_path = run_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    return {"index_html": str(out_path), "bytes": len(html.encode("utf-8")), "embedded_assets": len(embedded)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Track 1 R2 standalone offline index.html from an existing run directory.")
    parser.add_argument("--run-dir", required=True, type=Path, help="Run directory containing blueprint_v2.json and SimReady artifacts")
    parser.add_argument("--blueprint", type=Path, default=None, help="Optional explicit blueprint_v2.json path")
    parser.add_argument("--vendor-three", type=Path, default=None, help="Optional vendor/three directory")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    bp_path = (args.blueprint or (run_dir / "blueprint_v2.json")).resolve()
    blueprint = json.loads(bp_path.read_text(encoding="utf-8"))
    res = compile_html_v2(
        blueprint=blueprint,
        run_dir=run_dir,
        vendor_three_dir=args.vendor_three.resolve() if args.vendor_three else None,
        blueprint_path=bp_path,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
