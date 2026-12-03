window.NeuroVis = (function () {
  const ex16 = new Float32Array(16);
  const ey16 = new Float32Array(16);
  for (let i = 0; i < 16; i++) {
    const a = (2.0 * Math.PI * i) / 16.0;
    ex16[i] = 0.62 * Math.cos(a);
    ey16[i] = 0.62 * Math.sin(a);
  }

  const projX = new Float32Array(120);
  const projY = new Float32Array(120);
  let p = 0, normX = 0, normY = 0;
  for (let i = 0; i < 16; i++) {
    for (let j = i + 1; j < 16; j++) {
      const dx = ex16[j] - ex16[i];
      const dy = ey16[j] - ey16[i];
      projX[p] = dx;
      projY[p] = dy;
      normX += dx * dx;
      normY += dy * dy;
      p++;
    }
  }
  const sx = 2.6 / Math.sqrt(normX);
  const sy = 2.6 / Math.sqrt(normY);
  for (let k = 0; k < 120; k++) {
    projX[k] *= sx;
    projY[k] *= sy;
  }

  function project120(vec) {
    let x = 0, y = 0;
    for (let i = 0; i < 120; i++) {
      x += projX[i] * vec[i];
      y += projY[i] * vec[i];
    }
    return [
      Math.max(-0.52, Math.min(0.52, x)),
      Math.max(-0.52, Math.min(0.52, y))
    ];
  }

  const state = {
    paletteMode: 1,
    isLive: false,
    amp120: new Float32Array(120).fill(0.15),
    temp120: new Float32Array(120).fill(0.0),
    p0: [-0.15, -0.1],
    p1: [0.0, 0.18],
    p2: [0.18, -0.05],
    trail: new Float32Array(48 * 2),
    trailPtr: 0
  };

  const canvas = document.getElementById('glCanvas');
  const gl = canvas.getContext('webgl2', { antialias: false, powerPreference: 'high-performance' });

  const vsSrc = [
    '#version 300 es',
    'in vec2 aPos;',
    'void main() { gl_Position = vec4(aPos, 0.0, 1.0); }'
  ].join('\n');

  const fsSrc = [
    '#version 300 es',
    'precision highp float;',
    'uniform vec2 uRes;',
    'uniform int uPalette;',
    'uniform vec2 uElec[16];',
    'uniform float uAmp[120];',
    'uniform float uTemp[120];',
    'uniform vec2 uP0;',
    'uniform vec2 uP1;',
    'uniform vec2 uP2;',
    'uniform vec2 uTrail[48];',
    'out vec4 fragColor;',
    'vec3 paletteRGB(float val, float temp) {',
    '  float p = clamp(0.5 * (1.0 + temp), 0.0, 1.0);',
    '  if (uPalette == 1) {',
    '    return vec3(val * (0.15 + 0.85 * p), val * (0.85 - 0.25 * abs(p - 0.5)), val * (0.90 - 0.65 * p + 0.35 * p * p * p));',
    '  } else if (uPalette == 2) {',
    '    return vec3(val * (0.30 + 0.70 * pow(p, 1.5)), val * (0.20 + 0.75 * sin(3.14159265 * p)), val * (1.00 - 0.55 * p));',
    '  } else {',
    '    return vec3(val * p, val * (0.45 + 0.45 * p), val * (1.0 - 0.65 * p));',
    '  }',
    '}',
    'float segDist2(vec2 p, vec2 a, vec2 b) {',
    '  vec2 ab = b - a;',
    '  float t = clamp(dot(p - a, ab) / (dot(ab, ab) + 1e-6), 0.0, 1.0);',
    '  vec2 d = (p - a) - t * ab;',
    '  return dot(d, d);',
    '}',
    'void main() {',
    '  float minDim = min(uRes.x, uRes.y);',
    '  vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / (0.5 * minDim);',
    '  uv.y = -uv.y;',
    '  float r = length(uv);',
    '  float theta = atan(uv.y, uv.x);',
    '  float webInt = 0.0;',
    '  float webTmp = 0.0;',
    '  if (r < 0.65) {',
    '    int idx = 0;',
    '    for (int i = 0; i < 16; i++) {',
    '      for (int j = i + 1; j < 16; j++) {',
    '        float w = uAmp[idx];',
    '        if (w > 0.01) {',
    '          float d2 = segDist2(uv, uElec[i], uElec[j]);',
    '          float m = exp(-d2 * 1100.0) * w;',
    '          webInt += m;',
    '          webTmp += m * uTemp[idx];',
    '        }',
    '        idx++;',
    '      }',
    '    }',
    '  }',
    '  webTmp = webTmp / (webInt + 1e-4);',
    '  float crownInt = 0.0;',
    '  float crownTmp = 0.0;',
    '  if (r >= 0.61 && r < 0.98) {',
    '    for (int d = 0; d < 120; d++) {',
    '      float rayAng = -3.14159265 + (6.2831853 * float(d)) / 120.0;',
    '      float da = sin(0.5 * (theta - rayAng));',
    '      float angM = exp(-(da * da) * 950.0);',
    '      float rayLen = 0.05 + 0.26 * clamp(uAmp[d] * 0.65, 0.0, 1.0);',
    '      float radM = 1.0 / (1.0 + exp(-((rayLen - (r - 0.63)) * 55.0)));',
    '      float c = angM * radM;',
    '      crownInt += c;',
    '      crownTmp += c * uTemp[d];',
    '    }',
    '    crownTmp /= (crownInt + 1e-4);',
    '  }',
    '  float elGlow = 0.0;',
    '  for (int i = 0; i < 16; i++) {',
    '    vec2 de = uv - uElec[i];',
    '    elGlow = max(elGlow, exp(-dot(de, de) * 1800.0));',
    '  }',
    '  float arcGlow = 0.0;',
    '  if (r < 0.64) {',
    '    for (int k = 0; k < 28; k++) {',
    '      float t = float(k) / 27.0;',
    '      float omt = 1.0 - t;',
    '      vec2 bp = omt * omt * uP0 + 2.0 * omt * t * uP1 + t * t * uP2;',
    '      vec2 db = uv - bp;',
    '      arcGlow = max(arcGlow, exp(-dot(db, db) * 2200.0));',
    '    }',
    '  }',
    '  float trailGlow = 0.0;',
    '  for (int k = 0; k < 48; k += 2) {',
    '    vec2 dt = uv - uTrail[k];',
    '    trailGlow += exp(-dot(dt, dt) * 2800.0);',
    '  }',
    '  trailGlow *= 0.28;',
    '  float futDot = exp(-dot(uv - uP2, uv - uP2) * 1700.0);',
    '  float pastDot = exp(-dot(uv - uP0, uv - uP0) * 2100.0);',
    '  vec3 col = vec3(0.018, 0.020, 0.032)',
    '    + paletteRGB(webInt * 0.55, webTmp)',
    '    + paletteRGB(crownInt * 0.85, crownTmp)',
    '    + vec3(1.0, 0.85, 0.25) * arcGlow',
    '    + vec3(0.25, 0.85, 1.0) * trailGlow',
    '    + vec3(1.2, 0.22, 0.88) * futDot',
    '    + vec3(0.12, 0.82, 1.2) * pastDot',
    '    + vec3(0.75) * elGlow;',
    '  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);',
    '}'
  ].join('\n');

  function compileShader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(s));
    }
    return s;
  }

  const prog = gl.createProgram();
  gl.attachShader(prog, compileShader(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compileShader(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  gl.useProgram(prog);

  const quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const aPos = gl.getAttribLocation(prog, 'aPos');
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

  const uRes = gl.getUniformLocation(prog, 'uRes');
  const uPalette = gl.getUniformLocation(prog, 'uPalette');
  const uElec = gl.getUniformLocation(prog, 'uElec');
  const uAmp = gl.getUniformLocation(prog, 'uAmp');
  const uTemp = gl.getUniformLocation(prog, 'uTemp');
  const uP0 = gl.getUniformLocation(prog, 'uP0');
  const uP1 = gl.getUniformLocation(prog, 'uP1');
  const uP2 = gl.getUniformLocation(prog, 'uP2');
  const uTrail = gl.getUniformLocation(prog, 'uTrail');

  const elecFlat = new Float32Array(32);
  for (let i = 0; i < 16; i++) {
    elecFlat[i * 2] = ex16[i];
    elecFlat[i * 2 + 1] = ey16[i];
  }
  gl.uniform2fv(uElec, elecFlat);

  function renderLoop(t) {
    requestAnimationFrame(renderLoop);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(window.innerWidth * dpr);
    const h = Math.floor(window.innerHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
    if (!state.isLive) {
      const sec = t * 0.001;
      for (let d = 0; d < 120; d++) {
        state.amp120[d] = 0.25 + 0.55 * Math.pow(Math.max(0, Math.sin(d * 0.17 + sec * 2.1)), 3.0);
        state.temp120[d] = Math.sin(d * 0.09 - sec * 1.3);
      }
      state.p0 = [0.28 * Math.cos(sec), 0.28 * Math.sin(sec)];
      state.p1 = [0.35 * Math.cos(sec + 1.1), 0.35 * Math.sin(sec + 1.1)];
      state.p2 = [0.28 * Math.cos(sec + 2.2), 0.28 * Math.sin(sec + 2.2)];
    }
    gl.uniform2f(uRes, w, h);
    gl.uniform1i(uPalette, state.paletteMode);
    gl.uniform1fv(uAmp, state.amp120);
    gl.uniform1fv(uTemp, state.temp120);
    gl.uniform2fv(uP0, state.p0);
    gl.uniform2fv(uP1, state.p1);
    gl.uniform2fv(uP2, state.p2);
    gl.uniform2fv(uTrail, state.trail);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
  requestAnimationFrame(renderLoop);

  return {
    setLive: function (live) {
      state.isLive = !!live;
    },
    cyclePalette: function () {
      state.paletteMode = (state.paletteMode % 3) + 1;
      return state.paletteMode;
    },
    updateFromWorklet: function (d) {
      state.isLive = true;
      for (let i = 0; i < 120; i++) {
        state.amp120[i] = Math.min(2.5, d.amp120[i] * 1.4);
        state.temp120[i] = d.temp120[i];
      }
      state.p0 = project120(d.zPast);
      const mid = new Float32Array(120);
      for (let i = 0; i < 120; i++) {
        mid[i] = d.zNow[i] + d.sag120[i] * 1.4;
      }
      state.p1 = project120(mid);
      state.p2 = project120(d.zFut);

      const sPt = project120(d.s120);
      state.trail[state.trailPtr * 2] = sPt[0];
      state.trail[state.trailPtr * 2 + 1] = sPt[1];
      state.trailPtr = (state.trailPtr + 1) % 48;
    }
  };
})();

