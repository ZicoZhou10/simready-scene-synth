import * as THREE from 'three';
import { EffectComposer } from 'three/addons/EffectComposer.js';
import { RenderPass } from 'three/addons/RenderPass.js';
import { Pass, FullScreenQuad } from 'three/addons/Pass.js';
import { ShaderPass } from 'three/addons/ShaderPass.js';
import { UnrealBloomPass } from 'three/addons/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/OutputPass.js';

export const HDRSanitizeShader = {
  uniforms: {
    tDiffuse: { value: null },
    uMaxRadiance: { value: 6.5 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uMaxRadiance;
    varying vec2 vUv;
    void main() {
      vec4 c = texture2D(tDiffuse, vUv);
      vec3 rgb = c.rgb;
      bvec3 valid = bvec3(
        rgb.r >= 0.0 && rgb.r <= 1e6,
        rgb.g >= 0.0 && rgb.g <= 1e6,
        rgb.b >= 0.0 && rgb.b <= 1e6
      );
      rgb = vec3(
        valid.r ? rgb.r : 0.0,
        valid.g ? rgb.g : 0.0,
        valid.b ? rgb.b : 0.0
      );
      rgb = clamp(rgb, vec3(0.0), vec3(uMaxRadiance));
      gl_FragColor = vec4(rgb, clamp(c.a, 0.0, 1.0));
    }
  `,
};

const GLSL_COMMON_HELPERS = /* glsl */ `
  vec2 octEncode(vec3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-5);
    if (n.z < 0.0) {
      vec2 s = vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
      n.xy = (1.0 - abs(n.yx)) * s;
    }
    return n.xy * 0.5 + 0.5;
  }

  vec3 octDecode(vec2 f) {
    f = f * 2.0 - 1.0;
    vec3 n = vec3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float t = clamp(-n.z, 0.0, 1.0);
    n.x += n.x >= 0.0 ? -t : t;
    n.y += n.y >= 0.0 ? -t : t;
    return normalize(n);
  }

  vec3 reconstructViewPos(vec2 uv, float depth, mat4 invProj) {
    vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    vec4 vp = invProj * ndc;
    return vp.xyz / max(abs(vp.w), 1e-5) * (vp.w >= 0.0 ? 1.0 : -1.0);
  }

  float interleavedNoise(vec2 px) {
    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
  }

  vec3 safeFinite3(vec3 v, float cap) {
    bvec3 ok = bvec3(
      v.r >= 0.0 && v.r <= 1e6,
      v.g >= 0.0 && v.g <= 1e6,
      v.b >= 0.0 && v.b <= 1e6
    );
    vec3 clean = vec3(ok.r ? v.r : 0.0, ok.g ? v.g : 0.0, ok.b ? v.b : 0.0);
    return clamp(clean, vec3(0.0), vec3(cap));
  }
`;

const GBUFFER_VERT = /* glsl */ `
  varying vec3 vViewNormal;
  varying vec2 vUv;
  void main() {
    vUv = uv;
    vec3 n = normal;
    #ifdef USE_INSTANCING
      mat3 instMat3 = mat3(instanceMatrix);
      n = normalize(instMat3 * n);
      vec4 mvPos = modelViewMatrix * instanceMatrix * vec4(position, 1.0);
    #else
      vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    #endif
    vViewNormal = normalize(normalMatrix * n);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const GBUFFER_FRAG = /* glsl */ `
  uniform float uSsrWeight;
  uniform float uRoughness;
  uniform float uDoubleSided;
  #ifdef USE_ROUGHNESSMAP
    uniform sampler2D uRoughnessMap;
    uniform vec2 uRoughRepeat;
    uniform vec2 uRoughOffset;
  #endif
  varying vec3 vViewNormal;
  varying vec2 vUv;
  ${GLSL_COMMON_HELPERS}
  void main() {
    vec3 n = normalize(vViewNormal);
    if (uDoubleSided > 0.5 && !gl_FrontFacing) {
      n = -n;
    }
    float rough = clamp(uRoughness, 0.02, 1.0);
    float ssrMask = clamp(uSsrWeight, 0.0, 1.0);
    #ifdef USE_ROUGHNESSMAP
      vec2 rUv = vUv * uRoughRepeat + uRoughOffset;
      float rTex = texture2D(uRoughnessMap, rUv).g;
      float groutAtten = 1.0 - smoothstep(0.76, 0.94, rTex);
      ssrMask *= groutAtten;
      rough = clamp(rough * mix(0.85, 1.45, rTex), 0.04, 1.0);
    #endif
    gl_FragColor = vec4(octEncode(n), ssrMask, rough);
  }
`;

const GTAO_SHADER = {
  uniforms: {
    tDepth: { value: null },
    tGBuffer: { value: null },
    uInvProj: { value: new THREE.Matrix4() },
    uProj: { value: new THREE.Matrix4() },
    uResolution: { value: new THREE.Vector2(640, 360) },
    uRadius: { value: 0.46 },
    uBias: { value: 0.024 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDepth;
    uniform sampler2D tGBuffer;
    uniform mat4 uInvProj;
    uniform mat4 uProj;
    uniform vec2 uResolution;
    uniform float uRadius;
    uniform float uBias;
    varying vec2 vUv;
    ${GLSL_COMMON_HELPERS}
    void main() {
      float depth0 = texture2D(tDepth, vUv).r;
      if (depth0 >= 0.99985) {
        gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0);
        return;
      }
      vec4 gb0 = texture2D(tGBuffer, vUv);
      vec3 n0 = octDecode(gb0.rg);
      vec3 p0 = reconstructViewPos(vUv, depth0, uInvProj);

      // Project a view-space radius at p0.z into UV radius
      vec4 projRad = uProj * vec4(uRadius, uRadius, p0.z, 1.0);
      vec2 uvRad = abs(projRad.xy / max(abs(projRad.w), 1e-4)) * 0.5;
      float pxRad = clamp(max(uvRad.x * uResolution.x, uvRad.y * uResolution.y), 4.0, 42.0);
      vec2 uvStepBase = pxRad / uResolution;

      float noise = interleavedNoise(vUv * uResolution);
      float angle0 = noise * 6.2831853;

      float occSum = 0.0;
      float weightSum = 0.0;
      const int DIRS = 4;
      const int STEPS = 3;
      for (int d = 0; d < DIRS; d++) {
        float ang = angle0 + float(d) * (3.14159265 / float(DIRS));
        vec2 dir = vec2(cos(ang), sin(ang));
        for (int side = -1; side <= 1; side += 2) {
          float maxSin = 0.0;
          for (int s = 1; s <= STEPS; s++) {
            float frac = (float(s) - 0.35 + 0.30 * fract(noise * 7.3 + float(d) * 0.37)) / float(STEPS);
            vec2 suv = vUv + dir * float(side) * uvStepBase * frac;
            if (suv.x <= 0.001 || suv.x >= 0.999 || suv.y <= 0.001 || suv.y >= 0.999) continue;
            float sd = texture2D(tDepth, suv).r;
            if (sd >= 0.99985) continue;
            vec3 sp = reconstructViewPos(suv, sd, uInvProj);
            vec3 diff = sp - p0;
            float dist = length(diff);
            if (dist < 0.004 || dist > uRadius * 1.45) continue;
            vec3 vDir = diff / dist;
            float nDot = dot(n0, vDir) - uBias;
            float falloff = 1.0 - smoothstep(uRadius * 0.32, uRadius * 1.35, dist);
            float horizon = clamp(nDot, 0.0, 1.0) * falloff;
            maxSin = max(maxSin, horizon);
          }
          occSum += maxSin;
          weightSum += 1.0;
        }
      }

      // Close-range contact enhancement (wall-floor corners, cabinet plinths, chair legs, tabletop props)
      float aoRaw = 1.0 - clamp((occSum / max(weightSum, 1.0)) * 1.38, 0.0, 0.86);
      float ao = clamp(pow(aoRaw, 1.32), 0.14, 1.0);
      gl_FragColor = vec4(ao, ao, ao, 1.0);
    }
  `,
};

const BILATERAL_BLUR_SHADER = {
  uniforms: {
    tAo: { value: null },
    tDepth: { value: null },
    tGBuffer: { value: null },
    uTexelSize: { value: new THREE.Vector2(1 / 640, 1 / 360) },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tAo;
    uniform sampler2D tDepth;
    uniform sampler2D tGBuffer;
    uniform vec2 uTexelSize;
    varying vec2 vUv;
    ${GLSL_COMMON_HELPERS}
    void main() {
      float d0 = texture2D(tDepth, vUv).r;
      if (d0 >= 0.99985) {
        gl_FragColor = vec4(1.0);
        return;
      }
      vec3 n0 = octDecode(texture2D(tGBuffer, vUv).rg);
      float aoSum = 0.0;
      float wSum = 0.0;
      for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
          vec2 suv = clamp(vUv + vec2(float(x), float(y)) * uTexelSize, vec2(0.001), vec2(0.999));
          float ds = texture2D(tDepth, suv).r;
          vec3 ns = octDecode(texture2D(tGBuffer, suv).rg);
          float wDepth = exp(-abs(ds - d0) * 140.0);
          float wNorm = pow(max(dot(n0, ns), 0.0), 8.0);
          float wSpatial = exp(-float(x * x + y * y) * 0.18);
          float w = max(wDepth * wNorm * wSpatial, 1e-4);
          aoSum += texture2D(tAo, suv).r * w;
          wSum += w;
        }
      }
      float ao = clamp(aoSum / max(wSum, 1e-4), 0.14, 1.0);
      gl_FragColor = vec4(ao, ao, ao, 1.0);
    }
  `,
};

const SSR_SHADER = {
  uniforms: {
    tColor: { value: null },
    tDepth: { value: null },
    tGBuffer: { value: null },
    uInvProj: { value: new THREE.Matrix4() },
    uProj: { value: new THREE.Matrix4() },
    uResolution: { value: new THREE.Vector2(640, 360) },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tColor;
    uniform sampler2D tDepth;
    uniform sampler2D tGBuffer;
    uniform mat4 uInvProj;
    uniform mat4 uProj;
    uniform vec2 uResolution;
    varying vec2 vUv;
    ${GLSL_COMMON_HELPERS}

    vec2 viewToUv(vec3 vp, out float ndcZ) {
      vec4 clip = uProj * vec4(vp, 1.0);
      vec3 ndc = clip.xyz / max(abs(clip.w), 1e-5);
      ndcZ = ndc.z * 0.5 + 0.5;
      return ndc.xy * 0.5 + 0.5;
    }

    void main() {
      float depth0 = texture2D(tDepth, vUv).r;
      if (depth0 >= 0.99985) {
        gl_FragColor = vec4(0.0);
        return;
      }
      vec4 gb = texture2D(tGBuffer, vUv);
      float ssrMask = gb.b;
      float roughness = gb.a;
      if (ssrMask <= 0.005 || roughness >= 0.72) {
        gl_FragColor = vec4(0.0);
        return;
      }

      vec3 vPos = reconstructViewPos(vUv, depth0, uInvProj);
      vec3 vNorm = octDecode(gb.rg);
      vec3 viewDir = normalize(vPos);
      vec3 reflDir = normalize(reflect(viewDir, vNorm));

      // Fade rays pointing strongly back toward camera where no scene depth exists behind camera
      float backFade = smoothstep(-0.35, 0.25, -reflDir.z + 0.65);

      float maxDist = 4.2;
      const int STEPS = 20;
      float stepSize = maxDist / float(STEPS);
      float jitter = interleavedNoise(vUv * uResolution);

      vec3 rayStart = vPos + vNorm * 0.018;
      float prevT = 0.02;
      bool hit = false;
      vec2 hitUv = vec2(0.0);
      float hitT = 0.0;

      for (int i = 1; i <= STEPS; i++) {
        float t = (float(i) - 0.5 + jitter * 0.85) * stepSize;
        vec3 samplePos = rayStart + reflDir * t;
        if (samplePos.z > -0.05) break;
        float rayNdcZ = 0.0;
        vec2 suv = viewToUv(samplePos, rayNdcZ);
        if (suv.x < 0.002 || suv.x > 0.998 || suv.y < 0.002 || suv.y > 0.998) break;
        float sceneDepth = texture2D(tDepth, suv).r;
        if (sceneDepth >= 0.99985) {
          prevT = t;
          continue;
        }
        vec3 sceneView = reconstructViewPos(suv, sceneDepth, uInvProj);
        float depthDiff = sceneView.z - samplePos.z;
        if (depthDiff > 0.0 && depthDiff < 0.16 + 0.04 * t) {
          // 4-step binary refinement
          float lo = prevT;
          float hi = t;
          vec2 bestUv = suv;
          for (int b = 0; b < 4; b++) {
            float mid = 0.5 * (lo + hi);
            vec3 mp = rayStart + reflDir * mid;
            float mZ = 0.0;
            vec2 mUv = viewToUv(mp, mZ);
            if (mUv.x < 0.001 || mUv.x > 0.999 || mUv.y < 0.001 || mUv.y > 0.999) break;
            float md = texture2D(tDepth, mUv).r;
            vec3 msv = reconstructViewPos(mUv, md, uInvProj);
            if (msv.z - mp.z > 0.0) {
              hi = mid;
              bestUv = mUv;
            } else {
              lo = mid;
            }
          }
          hit = true;
          hitUv = bestUv;
          hitT = hi;
          break;
        }
        prevT = t;
      }

      if (!hit) {
        gl_FragColor = vec4(0.0);
        return;
      }

      // Check reflected normal not back-facing too steeply if hitting thin surface
      vec3 reflColor = safeFinite3(texture2D(tColor, hitUv).rgb, 4.0);
      float NoV = clamp(dot(-viewDir, vNorm), 0.0, 1.0);
      float fresnel = 0.06 + 0.94 * pow(1.0 - NoV, 4.5);
      float roughAtten = clamp(1.0 - smoothstep(0.08, 0.65, roughness), 0.14, 1.0);
      vec2 edgeD = min(hitUv, 1.0 - hitUv);
      float edgeFade = smoothstep(0.0, 0.08, min(edgeD.x, edgeD.y));
      float distFade = 1.0 - smoothstep(maxDist * 0.58, maxDist, hitT);

      float weight = clamp(ssrMask * (0.58 + 1.15 * fresnel) * roughAtten * edgeFade * distFade * backFade, 0.0, 0.74);
      gl_FragColor = vec4(reflColor * weight, weight);
    }
  `,
};

const VOLUMETRIC_SHADER = {
  uniforms: {
    tDepth: { value: null },
    uInvViewProj: { value: new THREE.Matrix4() },
    uCamPos: { value: new THREE.Vector3() },
    uWinCenter: { value: new THREE.Vector3(-0.126, 1.86, -2.563) },
    uWinHalfSize: { value: new THREE.Vector2(0.42, 0.581) },
    uWinNormal: { value: new THREE.Vector3(0, 0, 1) },
    uSunDir: { value: new THREE.Vector3(0.22, -0.58, 0.78).normalize() },
    uShaftColor: { value: new THREE.Color('#fff9ec') },
    uDensity: { value: 0.08 },
    uIntensity: { value: 0.45 },
    uResolution: { value: new THREE.Vector2(640, 360) },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDepth;
    uniform mat4 uInvViewProj;
    uniform vec3 uCamPos;
    uniform vec3 uWinCenter;
    uniform vec2 uWinHalfSize;
    uniform vec3 uWinNormal;
    uniform vec3 uSunDir;
    uniform vec3 uShaftColor;
    uniform float uDensity;
    uniform float uIntensity;
    uniform vec2 uResolution;
    varying vec2 vUv;
    ${GLSL_COMMON_HELPERS}

    void main() {
      float depth0 = texture2D(tDepth, vUv).r;
      vec4 ndc = vec4(vUv * 2.0 - 1.0, min(depth0, 0.9996) * 2.0 - 1.0, 1.0);
      vec4 wp4 = uInvViewProj * ndc;
      vec3 worldHit = wp4.xyz / max(abs(wp4.w), 1e-5) * (wp4.w >= 0.0 ? 1.0 : -1.0);

      vec3 rayVec = worldHit - uCamPos;
      float hitDist = length(rayVec);
      vec3 rayDir = rayVec / max(hitDist, 1e-4);
      float maxMarch = min(hitDist, 7.5);
      if (maxMarch < 0.16) {
        gl_FragColor = vec4(0.0);
        return;
      }

      // Build window plane tangent axes
      vec3 upRef = abs(uWinNormal.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0);
      vec3 winU = normalize(cross(upRef, uWinNormal));
      vec3 winV = normalize(cross(uWinNormal, winU));

      // Henyey-Greenstein forward scattering phase
      float cosTheta = dot(rayDir, uSunDir);
      float g = 0.62;
      float phase = (1.0 - g * g) / (4.0 * 3.14159265 * pow(max(1.0 + g * g - 2.0 * g * cosTheta, 0.08), 1.5));
      phase = clamp(phase, 0.04, 1.85);

      float sunDotN = dot(uSunDir, uWinNormal);
      if (sunDotN <= 0.05) {
        gl_FragColor = vec4(0.0);
        return;
      }

      const int STEPS = 14;
      float dt = (maxMarch - 0.12) / float(STEPS);
      float jitter = interleavedNoise(vUv * uResolution);
      float accum = 0.0;

      for (int i = 0; i < STEPS; i++) {
        float t = 0.12 + (float(i) + jitter) * dt;
        vec3 p = uCamPos + rayDir * t;
        // Must be inside room relative to window plane
        float planeDist = dot(p - uWinCenter, uWinNormal);
        if (planeDist < 0.0 || planeDist > 5.8) continue;

        // Back-project p along -uSunDir to window plane
        float tBack = planeDist / sunDotN;
        vec3 hitWin = p - uSunDir * tBack;
        vec3 rel = hitWin - uWinCenter;
        float lu = abs(dot(rel, winU));
        float lv = dot(rel, winV);

        float maskU = 1.0 - smoothstep(uWinHalfSize.x * 0.78, uWinHalfSize.x * 1.05, lu);
        float maskV = 1.0 - smoothstep(uWinHalfSize.y * 0.78, uWinHalfSize.y * 1.05, abs(lv));
        float slats = 0.78 + 0.22 * sin(lv * 42.0);
        float atten = exp(-tBack * max(uDensity * 3.8, 0.18));
        accum += maskU * maskV * slats * atten * dt;
      }

      float scatter = clamp(accum * uIntensity * (0.28 + 0.42 * phase), 0.0, 0.42);
      vec3 col = safeFinite3(uShaftColor * scatter, 1.2);
      gl_FragColor = vec4(col, 1.0);
    }
  `,
};

const F4_COMPOSITE_SHADER = {
  uniforms: {
    tDiffuse: { value: null },
    tGBuffer: { value: null },
    tDepth: { value: null },
    tAoBlur: { value: null },
    tSsr: { value: null },
    tVol: { value: null },
    uEnableGtao: { value: 1.0 },
    uEnableSsr: { value: 1.0 },
    uEnableVol: { value: 1.0 },
    uAoStrength: { value: 0.84 },
    uBypass: { value: 0.0 },
    uHalfTexel: { value: new THREE.Vector2(1 / 640, 1 / 360) },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform sampler2D tGBuffer;
    uniform sampler2D tDepth;
    uniform sampler2D tAoBlur;
    uniform sampler2D tSsr;
    uniform sampler2D tVol;
    uniform float uEnableGtao;
    uniform float uEnableSsr;
    uniform float uEnableVol;
    uniform float uAoStrength;
    uniform float uBypass;
    uniform vec2 uHalfTexel;
    varying vec2 vUv;
    ${GLSL_COMMON_HELPERS}

    void main() {
      vec4 base = texture2D(tDiffuse, vUv);
      vec3 rgb = safeFinite3(base.rgb, 6.5);
      if (uBypass > 0.5) {
        gl_FragColor = vec4(rgb, clamp(base.a, 0.0, 1.0));
        return;
      }

      float d0 = texture2D(tDepth, vUv).r;
      vec4 gb = texture2D(tGBuffer, vUv);

      // Depth-aware bilateral upsample for GTAO
      if (uEnableGtao > 0.5 && d0 < 0.99985) {
        float aoSum = 0.0;
        float wSum = 0.0;
        for (int dy = 0; dy <= 1; dy++) {
          for (int dx = 0; dx <= 1; dx++) {
            vec2 suv = clamp(vUv + vec2(float(dx) - 0.5, float(dy) - 0.5) * uHalfTexel, vec2(0.001), vec2(0.999));
            float ds = texture2D(tDepth, suv).r;
            float w = exp(-abs(ds - d0) * 180.0);
            aoSum += texture2D(tAoBlur, suv).r * w;
            wSum += w;
          }
        }
        float ao = clamp(aoSum / max(wSum, 1e-4), 0.16, 1.0);
        float aoEff = mix(1.0, ao, uAoStrength);
        float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
        // Preserve specular & window highlights while deepening corner/contact AO
        float aoPreserve = mix(aoEff, 1.0, smoothstep(0.75, 2.0, luma));
        rgb *= aoPreserve;
      }

      // Blend half-res SSR reflections on glossy marble/lacquer/chrome/glass
      // Note: ssr.rgb and ssr.a are already scaled by ssrMask in SSR_SHADER
      if (uEnableSsr > 0.5 && d0 < 0.99985) {
        vec4 ssr = texture2D(tSsr, vUv);
        vec3 refl = safeFinite3(ssr.rgb, 4.0);
        float w = clamp(ssr.a, 0.0, 0.72);
        rgb = rgb * (1.0 - w * 0.38) + refl * 0.92;
      }

      // Additive volumetric window daylight scatter
      if (uEnableVol > 0.5) {
        vec3 vol = safeFinite3(texture2D(tVol, vUv).rgb, 1.2);
        rgb += vol * 0.72;
      }

      rgb = safeFinite3(rgb, 6.5);
      gl_FragColor = vec4(rgb, clamp(base.a, 0.0, 1.0));
    }
  `,
};

class F4PostLightingPass extends Pass {
  constructor(runPrePassesFn, compositeUniforms) {
    super();
    this.needsSwap = true;
    this._runPrePasses = runPrePassesFn;
    this._mat = new THREE.ShaderMaterial({
      uniforms: compositeUniforms,
      vertexShader: F4_COMPOSITE_SHADER.vertexShader,
      fragmentShader: F4_COMPOSITE_SHADER.fragmentShader,
      depthTest: false,
      depthWrite: false,
    });
    this._fsQuad = new FullScreenQuad(this._mat);
  }

  render(renderer, writeBuffer, readBuffer) {
    this._runPrePasses(readBuffer.texture);
    this._mat.uniforms.tDiffuse.value = readBuffer.texture;
    if (this.renderToScreen) {
      renderer.setRenderTarget(null);
    } else {
      renderer.setRenderTarget(writeBuffer);
    }
    this._fsQuad.render(renderer);
  }

  dispose() {
    this._mat.dispose();
    this._fsQuad.dispose();
  }
}

export function createShaderPipeline(
  renderer,
  scene,
  camera,
  lightingCfg = {},
  width = 1280,
  height = 720,
  roomShell = null
) {
  const flags = {
    ssr: true,
    gtao: true,
    volumetric: true,
    bloomSanitizer: true,
  };
  let renderMode = 'beauty';

  const makeGBufferRT = (w, h) => {
    const dt = new THREE.DepthTexture(w, h, THREE.UnsignedIntType);
    dt.minFilter = THREE.NearestFilter;
    dt.magFilter = THREE.NearestFilter;
    dt.generateMipmaps = false;
    return new THREE.WebGLRenderTarget(w, h, {
      type: THREE.HalfFloatType,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
      depthTexture: dt,
    });
  };

  const makeHalfRT = (w, h) => new THREE.WebGLRenderTarget(w, h, {
    type: THREE.HalfFloatType,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    depthBuffer: false,
  });

  const pr = renderer.getPixelRatio();
  let effW = Math.max(2, Math.round(width * pr));
  let effH = Math.max(2, Math.round(height * pr));
  let halfW = Math.max(2, effW >> 1);
  let halfH = Math.max(2, effH >> 1);

  let gBufferRT = makeGBufferRT(effW, effH);
  const aoRT = makeHalfRT(halfW, halfH);
  const aoBlurRT = makeHalfRT(halfW, halfH);
  const ssrRT = makeHalfRT(halfW, halfH);
  const volRT = makeHalfRT(halfW, halfH);

  // Extract window + sun direction for volumetric shafts declaratively
  let winCenter = new THREE.Vector3(-0.126, 1.86, -2.563);
  let winHalfSize = new THREE.Vector2(0.42, 0.581);
  let winNormal = new THREE.Vector3(0, 0, 1);
  let sunDir = new THREE.Vector3(0.22, -0.58, 0.78).normalize();
  let shaftColor = new THREE.Color('#fff9ec');
  let shaftDensity = 0.08;
  let shaftIntensity = 0.45;

  const shaftCfg = (lightingCfg.volumetric_shafts || [])[0] || null;
  if (shaftCfg) {
    if (shaftCfg.direction) sunDir.set(...shaftCfg.direction).normalize();
    if (shaftCfg.color_hex) shaftColor.set(shaftCfg.color_hex);
    if (shaftCfg.density !== undefined) shaftDensity = Number(shaftCfg.density);
    if (shaftCfg.intensity !== undefined) shaftIntensity = Number(shaftCfg.intensity);
  } else {
    const dirLight = (lightingCfg.lights || []).find(l => l.type === 'directional' && l.cast_shadow);
    if (dirLight?.position && dirLight?.target) {
      sunDir.set(...dirLight.target).sub(new THREE.Vector3(...dirLight.position)).normalize();
    }
  }
  const winOp = (roomShell?.openings || []).find(o => o.id === shaftCfg?.source_opening_id)
    || (roomShell?.openings || []).find(o => o.kind === 'window');
  if (winOp) {
    const wall = (roomShell?.walls || []).find(w => w.id === winOp.wall_id);
    const [ocx, ocy] = winOp.center_uv || [-0.126, 1.86];
    const [ow, oh] = winOp.size_m || [0.84, 1.162];
    winHalfSize.set(ow * 0.5, oh * 0.5);
    if (wall) {
      winNormal.set(...wall.inward_normal).normalize();
      if (wall.axis === 'z') {
        winCenter.set(ocx, ocy, wall.pos_m);
      } else {
        winCenter.set(wall.pos_m, ocy, ocx);
      }
    }
  }

  // Per-material G-buffer cache
  // Note: Do NOT add defines.USE_INSTANCING manually; Three.js injects USE_INSTANCING automatically for InstancedMesh!
  const gbufMatCache = new Map();
  function getGBufferMaterial(origMat, _isInstanced) {
    const hasRoughMap = Boolean(origMat?.roughnessMap);
    const doubleSided = origMat?.side === THREE.DoubleSide ? 1 : 0;
    const f4 = origMat?.userData?.f4Spec;
    const ssrWeight = f4
      ? f4.ssrWeight
      : ((origMat?.metalness ?? 0) > 0.5 ? 0.25 : ((origMat?.roughness ?? 0.5) <= 0.25 ? 0.18 : 0.0));
    const roughness = f4 ? f4.roughness : Number(origMat?.roughness ?? 0.5);
    const key = `${origMat?.id ?? 'def'}_${hasRoughMap ? 1 : 0}_${doubleSided}`;
    let gm = gbufMatCache.get(key);
    if (!gm) {
      const defines = {};
      if (hasRoughMap) defines.USE_ROUGHNESSMAP = 1;
      const uniforms = {
        uSsrWeight: { value: ssrWeight },
        uRoughness: { value: roughness },
        uDoubleSided: { value: doubleSided },
      };
      if (hasRoughMap) {
        uniforms.uRoughnessMap = { value: origMat.roughnessMap };
        uniforms.uRoughRepeat = { value: origMat.roughnessMap.repeat.clone() };
        uniforms.uRoughOffset = { value: origMat.roughnessMap.offset.clone() };
      }
      gm = new THREE.ShaderMaterial({
        defines,
        uniforms,
        vertexShader: GBUFFER_VERT,
        fragmentShader: GBUFFER_FRAG,
        side: doubleSided ? THREE.DoubleSide : THREE.FrontSide,
      });
      gbufMatCache.set(key, gm);
    } else {
      gm.uniforms.uSsrWeight.value = ssrWeight;
      gm.uniforms.uRoughness.value = roughness;
    }
    return gm;
  }

  // Quad passes for GTAO, Bilateral Blur, SSR, Volumetric
  const aoMatPass = new THREE.ShaderMaterial({
    uniforms: THREE.UniformsUtils.clone(GTAO_SHADER.uniforms),
    vertexShader: GTAO_SHADER.vertexShader,
    fragmentShader: GTAO_SHADER.fragmentShader,
    depthTest: false,
    depthWrite: false,
  });
  const aoQuad = new FullScreenQuad(aoMatPass);

  const aoBlurMat = new THREE.ShaderMaterial({
    uniforms: THREE.UniformsUtils.clone(BILATERAL_BLUR_SHADER.uniforms),
    vertexShader: BILATERAL_BLUR_SHADER.vertexShader,
    fragmentShader: BILATERAL_BLUR_SHADER.fragmentShader,
    depthTest: false,
    depthWrite: false,
  });
  const aoBlurQuad = new FullScreenQuad(aoBlurMat);

  const ssrMat = new THREE.ShaderMaterial({
    uniforms: THREE.UniformsUtils.clone(SSR_SHADER.uniforms),
    vertexShader: SSR_SHADER.vertexShader,
    fragmentShader: SSR_SHADER.fragmentShader,
    depthTest: false,
    depthWrite: false,
  });
  const ssrQuad = new FullScreenQuad(ssrMat);

  const volMat = new THREE.ShaderMaterial({
    uniforms: THREE.UniformsUtils.clone(VOLUMETRIC_SHADER.uniforms),
    vertexShader: VOLUMETRIC_SHADER.vertexShader,
    fragmentShader: VOLUMETRIC_SHADER.fragmentShader,
    depthTest: false,
    depthWrite: false,
  });
  volMat.uniforms.uWinCenter.value.copy(winCenter);
  volMat.uniforms.uWinHalfSize.value.copy(winHalfSize);
  volMat.uniforms.uWinNormal.value.copy(winNormal);
  volMat.uniforms.uSunDir.value.copy(sunDir);
  volMat.uniforms.uShaftColor.value.copy(shaftColor);
  volMat.uniforms.uDensity.value = shaftDensity;
  volMat.uniforms.uIntensity.value = shaftIntensity;
  const volQuad = new FullScreenQuad(volMat);

  const compositeUniforms = THREE.UniformsUtils.clone(F4_COMPOSITE_SHADER.uniforms);
  const invProj = new THREE.Matrix4();
  const invViewProj = new THREE.Matrix4();
  const clearColorTmp = new THREE.Color();

  function renderGBuffer() {
    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    const prevShadowAuto = renderer.shadowMap.autoUpdate;
    const prevBg = scene.background;
    renderer.getClearColor(clearColorTmp);
    const prevClearAlpha = renderer.getClearAlpha();

    const hiddenObjs = [];
    const swappedObjs = [];

    scene.traverse((obj) => {
      if (!obj.visible) return;
      if (obj.isLine || obj.isLineSegments || obj.isPoints) {
        hiddenObjs.push(obj);
        obj.visible = false;
        return;
      }
      if (!obj.isMesh) return;
      const mat = obj.material;
      if (!mat || mat.transparent === true || mat.depthWrite === false) {
        hiddenObjs.push(obj);
        obj.visible = false;
        return;
      }
      swappedObjs.push([obj, mat]);
      obj.material = getGBufferMaterial(mat, Boolean(obj.isInstancedMesh));
    });

    try {
      scene.background = null;
      renderer.shadowMap.autoUpdate = false;
      renderer.autoClear = true;
      renderer.setRenderTarget(gBufferRT);
      renderer.setClearColor(0x000000, 1.0);
      renderer.clear(true, true, false);
      renderer.render(scene, camera);
    } finally {
      for (const [obj, mat] of swappedObjs) obj.material = mat;
      for (const obj of hiddenObjs) obj.visible = true;
      scene.background = prevBg;
      renderer.shadowMap.autoUpdate = prevShadowAuto;
      renderer.autoClear = prevAutoClear;
      renderer.setClearColor(clearColorTmp, prevClearAlpha);
      renderer.setRenderTarget(prevTarget);
    }
  }

  function runPrePasses(sceneColorTex) {
    const bypass = renderMode === 'semantics' || renderMode === 'roc';
    compositeUniforms.uBypass.value = bypass ? 1.0 : 0.0;
    compositeUniforms.uEnableGtao.value = flags.gtao ? 1.0 : 0.0;
    compositeUniforms.uEnableSsr.value = flags.ssr ? 1.0 : 0.0;
    compositeUniforms.uEnableVol.value = flags.volumetric ? 1.0 : 0.0;
    compositeUniforms.uHalfTexel.value.set(1 / halfW, 1 / halfH);
    compositeUniforms.tGBuffer.value = gBufferRT.texture;
    compositeUniforms.tDepth.value = gBufferRT.depthTexture;
    compositeUniforms.tAoBlur.value = aoBlurRT.texture;
    compositeUniforms.tSsr.value = ssrRT.texture;
    compositeUniforms.tVol.value = volRT.texture;

    if (bypass || (!flags.gtao && !flags.ssr && !flags.volumetric)) return;

    camera.updateMatrixWorld();
    invProj.copy(camera.projectionMatrixInverse);
    invViewProj.multiplyMatrices(camera.matrixWorld, invProj);

    renderGBuffer();

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    try {
      if (flags.gtao) {
        aoMatPass.uniforms.tDepth.value = gBufferRT.depthTexture;
        aoMatPass.uniforms.tGBuffer.value = gBufferRT.texture;
        aoMatPass.uniforms.uInvProj.value.copy(invProj);
        aoMatPass.uniforms.uProj.value.copy(camera.projectionMatrix);
        aoMatPass.uniforms.uResolution.value.set(halfW, halfH);
        renderer.setRenderTarget(aoRT);
        aoQuad.render(renderer);

        aoBlurMat.uniforms.tAo.value = aoRT.texture;
        aoBlurMat.uniforms.tDepth.value = gBufferRT.depthTexture;
        aoBlurMat.uniforms.tGBuffer.value = gBufferRT.texture;
        aoBlurMat.uniforms.uTexelSize.value.set(1 / halfW, 1 / halfH);
        renderer.setRenderTarget(aoBlurRT);
        aoBlurQuad.render(renderer);
      }

      if (flags.ssr) {
        ssrMat.uniforms.tColor.value = sceneColorTex;
        ssrMat.uniforms.tDepth.value = gBufferRT.depthTexture;
        ssrMat.uniforms.tGBuffer.value = gBufferRT.texture;
        ssrMat.uniforms.uInvProj.value.copy(invProj);
        ssrMat.uniforms.uProj.value.copy(camera.projectionMatrix);
        ssrMat.uniforms.uResolution.value.set(halfW, halfH);
        renderer.setRenderTarget(ssrRT);
        ssrQuad.render(renderer);
      }

      if (flags.volumetric) {
        volMat.uniforms.tDepth.value = gBufferRT.depthTexture;
        volMat.uniforms.uInvViewProj.value.copy(invViewProj);
        volMat.uniforms.uCamPos.value.copy(camera.position);
        volMat.uniforms.uResolution.value.set(halfW, halfH);
        renderer.setRenderTarget(volRT);
        volQuad.render(renderer);
      }
    } finally {
      renderer.autoClear = prevAutoClear;
      renderer.setRenderTarget(prevTarget);
    }
  }

  const composer = new EffectComposer(renderer);
  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);

  const f4Pass = new F4PostLightingPass(runPrePasses, compositeUniforms);
  composer.addPass(f4Pass);

  const sanitizePass = new ShaderPass(HDRSanitizeShader);
  sanitizePass.uniforms.uMaxRadiance.value = Number(lightingCfg.bloom_clamp_max ?? 6.5);
  sanitizePass.enabled = flags.bloomSanitizer;
  composer.addPass(sanitizePass);

  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(width, height),
    Number(lightingCfg.bloom_strength ?? 0.04),
    Number(lightingCfg.bloom_radius ?? 0.24),
    Number(lightingCfg.bloom_threshold ?? 1.48)
  );
  composer.addPass(bloomPass);

  const outputPass = new OutputPass();
  composer.addPass(outputPass);

  return {
    composer,
    renderPass,
    f4Pass,
    sanitizePass,
    bloomPass,
    outputPass,
    setRenderMode(mode) {
      renderMode = mode || 'beauty';
    },
    setFlags(nextFlags = {}) {
      if (typeof nextFlags.bloomSanitizer === 'boolean') {
        flags.bloomSanitizer = nextFlags.bloomSanitizer;
        sanitizePass.enabled = flags.bloomSanitizer;
      }
      if (typeof nextFlags.nanSanitizer === 'boolean') {
        flags.bloomSanitizer = nextFlags.nanSanitizer;
        sanitizePass.enabled = flags.bloomSanitizer;
      }
      if (typeof nextFlags.ssr === 'boolean') flags.ssr = nextFlags.ssr;
      if (typeof nextFlags.gtao === 'boolean') flags.gtao = nextFlags.gtao;
      if (typeof nextFlags.volumetric === 'boolean') flags.volumetric = nextFlags.volumetric;
    },
    getFlags() {
      return {
        ...flags,
        nanSanitizer: flags.bloomSanitizer,
      };
    },
    applyMaterialHooks(mat, matSpec = {}) {
      if (!mat) return;
      const rough = Number(matSpec.roughness ?? mat.roughness ?? 0.5);
      const trans = Number(matSpec.transmission ?? 0);
      const defaultSsr = (rough <= 0.25 && trans <= 0.01 && (matSpec.opacity ?? 1) >= 0.99) ? 0.28 : 0.0;
      mat.userData.f4Spec = {
        ssrWeight: Number(matSpec.ssr_weight ?? defaultSsr),
        roughness: rough,
        clearcoat: Number(matSpec.clearcoat ?? mat.clearcoat ?? 0),
      };
    },
    resize(w, h) {
      composer.setSize(w, h);
      const curPr = renderer.getPixelRatio();
      const nw = Math.max(2, Math.round(w * curPr));
      const nh = Math.max(2, Math.round(h * curPr));
      if (nw !== effW || nh !== effH) {
        effW = nw;
        effH = nh;
        halfW = Math.max(2, effW >> 1);
        halfH = Math.max(2, effH >> 1);
        // Critical Three.js r170 fix: rt.setSize() does NOT resize DepthTexture
        if (gBufferRT.depthTexture) gBufferRT.depthTexture.dispose();
        gBufferRT.dispose();
        gBufferRT = makeGBufferRT(effW, effH);
        aoRT.setSize(halfW, halfH);
        aoBlurRT.setSize(halfW, halfH);
        ssrRT.setSize(halfW, halfH);
        volRT.setSize(halfW, halfH);
      }
    },
    render(_dt) {
      composer.render();
    },
  };
}
