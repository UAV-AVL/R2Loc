/* R2Loc result browser. All examples are measured independent image pairs. */
(() => {
  "use strict";
  const data = window.R2LOC_CASES;
  const groups = [...new Set(data.map(c => c.dataset))];
  const $ = id => document.getElementById(id);
  let group = groups[0], index = 0, generation = 0;
  let current = null, currentImages = null;
  const colors = {gt: "#26b98a", r2: "#f36f50", footprint: "#e9b349"};

  function loadImage(path) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("Unable to load " + path));
      image.src = path;
    });
  }

  function sizeCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(rect.width * ratio));
    canvas.height = Math.max(1, Math.round(rect.height * ratio));
    return [canvas.width, canvas.height];
  }

  function uvFromXY(c, xy) {
    const a = c.uv_to_xy, x = xy[0] - a[0][2], y = xy[1] - a[1][2];
    const det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    return [(a[1][1] * x - a[0][1] * y) / det, (-a[1][0] * x + a[0][0] * y) / det];
  }

  function drawMap(c, image) {
    const canvas = $("map2d"), [w, h] = sizeCanvas(canvas);
    const ctx = canvas.getContext("2d");
    const scale = Math.min(w / image.width, h / image.height);
    const ox = (w - scale * image.width) / 2, oy = (h - scale * image.height) / 2;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(image, ox, oy, image.width * scale, image.height * scale);
    const point = p => [ox + p[0] * scale, oy + p[1] * scale];
    ctx.save();
    ctx.beginPath(); ctx.rect(ox, oy, image.width * scale, image.height * scale); ctx.clip();
    ctx.beginPath();
    c.footprint_uv.forEach((p, i) => {
      const [x, y] = point(p);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.closePath();
    ctx.fillStyle = "rgba(233,179,73,0.18)"; ctx.fill();
    ctx.strokeStyle = "rgba(20,35,50,0.85)"; ctx.lineWidth = Math.max(5, w / 100); ctx.stroke();
    ctx.strokeStyle = colors.footprint; ctx.lineWidth = Math.max(3, w / 180); ctx.stroke();
    for (const [pose, color, gt] of [[c.gt, colors.gt, true], [c.prediction, colors.r2, false]]) {
      const [x, y] = point(uvFromXY(c, pose.xy));
      const r = Math.max(7, w / 52);
      ctx.lineWidth = Math.max(2, w / 190);
      ctx.strokeStyle = color;
      if (gt) {
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke();
      } else {
        ctx.beginPath(); ctx.moveTo(x - r, y); ctx.lineTo(x + r, y);
        ctx.moveTo(x, y - r); ctx.lineTo(x, y + r); ctx.stroke();
      }
    }
    ctx.restore();
    const outside = [c.gt, c.prediction].some(p => {
      const [u, v] = uvFromXY(c, p.xy);
      return u < 0 || v < 0 || u > image.width || v > image.height;
    });
    if ($("map-note")) $("map-note").textContent = outside ? "A camera center lies outside this candidate map. Its footprint still overlaps the reference." : "Gold region: UAV footprint. Green circle: GT. Coral cross: R²Loc.";
  }

  class MapScene {
    constructor(canvas) {
      this.canvas = canvas;
      this.gl = canvas.getContext("webgl", {antialias: true, alpha: false, preserveDrawingBuffer: true});
      if (!this.gl) throw new Error("WebGL is unavailable. Try a browser with graphics support.");
      const gl = this.gl;
      const shader = (type, source) => {
        const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        return s;
      };
      const vertex = shader(gl.VERTEX_SHADER, `
        attribute vec4 position;
        attribute vec2 uv;
        varying vec2 texcoord;
        void main() { gl_Position = position; texcoord = uv; }
      `);
      const fragment = shader(gl.FRAGMENT_SHADER, `
        precision mediump float;
        varying vec2 texcoord;
        uniform sampler2D image;
        uniform bool textured;
        uniform vec4 color;
        void main() { gl_FragColor = textured ? texture2D(image, texcoord) : color; }
      `);
      const program = gl.createProgram(); gl.attachShader(program, vertex); gl.attachShader(program, fragment); gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
      gl.useProgram(program);
      this.program = program;
      this.position = gl.getAttribLocation(program, "position");
      this.uv = gl.getAttribLocation(program, "uv");
      this.textured = gl.getUniformLocation(program, "textured");
      this.color = gl.getUniformLocation(program, "color");
      this.positionBuffer = gl.createBuffer(); this.uvBuffer = gl.createBuffer();
      this.texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.uniform1i(gl.getUniformLocation(program, "image"), 0);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this.reset();
      let dragging = false, previous = null;
      canvas.addEventListener("pointerdown", event => {
        dragging = true; previous = [event.clientX, event.clientY]; canvas.setPointerCapture(event.pointerId);
      });
      canvas.addEventListener("pointerup", () => { dragging = false; });
      canvas.addEventListener("pointercancel", () => { dragging = false; });
      canvas.addEventListener("pointermove", event => {
        if (!dragging) return;
        this.azimuth += (event.clientX - previous[0]) * 0.008;
        this.elevation = Math.max(0.15, Math.min(1.50, this.elevation + (event.clientY - previous[1]) * 0.006));
        previous = [event.clientX, event.clientY]; this.draw();
      });
      canvas.addEventListener("wheel", event => {
        event.preventDefault();
        this.zoom = Math.max(0.65, Math.min(3.5, this.zoom * Math.exp(event.deltaY * 0.001)));
        this.draw();
      }, {passive: false});
    }

    reset() { this.azimuth = -0.55; this.elevation = 0.90; this.zoom = 1; this.distanceScale = 1.50; this.fitted = false; }

    load(c, image) {
      this.case = c;
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      // Upload the entire same-resolution reference used by the 2D panel.
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
      this.textureSize = [image.width, image.height];
      this.reset(); this.draw();
    }

    project(point, dimensions) {
      const [w, h] = dimensions, aspect = w / h;
      const c = this.center, v = point.map((x, i) => x - c[i]);
      const a = this.azimuth, e = this.elevation;
      const right = [Math.cos(a), Math.sin(a), 0];
      const vertical = [-Math.sin(a) * Math.sin(e), Math.cos(a) * Math.sin(e), Math.cos(e)];
      const normal = [Math.sin(a) * Math.cos(e), -Math.cos(a) * Math.cos(e), Math.sin(e)];
      const dot = (x, y) => x.reduce((s, value, i) => s + value * y[i], 0);
      const distance = this.span * this.distanceScale * this.zoom;
      const z = distance - dot(v, normal), near = this.span * 0.01, far = this.span * 30;
      const f = 1 / Math.tan(Math.PI / 8);
      return [dot(v, right) * f / aspect, dot(v, vertical) * f,
        (far + near) / (far - near) * z - 2 * far * near / (far - near), z];
    }

    paint(vertices, mode, color, texcoords, dimensions) {
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.positionBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertices.flatMap(v => this.project(v, dimensions))), gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(this.position); gl.vertexAttribPointer(this.position, 4, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(texcoords || vertices.flatMap(() => [0, 0])), gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(this.uv); gl.vertexAttribPointer(this.uv, 2, gl.FLOAT, false, 0, 0);
      gl.uniform1i(this.textured, !!texcoords); gl.uniform4fv(this.color, color);
      gl.drawArrays(mode, 0, vertices.length);
    }

    thickLines(segments, color, dimensions) {
      // Triangles give a consistent line thickness even when WebGL lineWidth
      // is restricted to one pixel by the platform.
      const gl = this.gl, triangles = [], width = 2.6 * (window.devicePixelRatio || 1);
      for (const [a, b] of segments) {
        const A = this.project(a, dimensions), B = this.project(b, dimensions);
        const dx = B[0] / B[3] - A[0] / A[3], dy = B[1] / B[3] - A[1] / A[3];
        const len = Math.hypot(dx * dimensions[0], dy * dimensions[1]);
        if (len < 1e-8 || A[3] <= 0 || B[3] <= 0) continue;
        const sx = -dy * dimensions[1] / len * width / dimensions[0];
        const sy = dx * dimensions[0] / len * width / dimensions[1];
        const offset = (p, sign) => [p[0] + sign * sx * p[3], p[1] + sign * sy * p[3], p[2] - this.span * 0.0001, p[3]];
        triangles.push(offset(A, 1), offset(A, -1), offset(B, 1), offset(B, 1), offset(A, -1), offset(B, -1));
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.positionBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(triangles.flat()), gl.DYNAMIC_DRAW);
      gl.vertexAttribPointer(this.position, 4, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(triangles.length * 2), gl.DYNAMIC_DRAW);
      gl.vertexAttribPointer(this.uv, 2, gl.FLOAT, false, 0, 0);
      gl.uniform1i(this.textured, false); gl.uniform4fv(this.color, color);
      gl.drawArrays(gl.TRIANGLES, 0, triangles.length);
    }

    draw() {
      if (!this.case) return;
      const gl = this.gl, c = this.case, dimensions = sizeCanvas(this.canvas);
      gl.viewport(0, 0, ...dimensions); gl.clearColor(0.935, 0.953, 0.973, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const xy = ([u, v]) => [c.uv_to_xy[0][0] * u + c.uv_to_xy[0][1] * v + c.uv_to_xy[0][2],
        c.uv_to_xy[1][0] * u + c.uv_to_xy[1][1] * v + c.uv_to_xy[1][2], 0];
      const ground = [[0, 0], [512, 0], [512, 384], [0, 384]].map(xy);
      const bounds = [0, 1].map(i => [Math.min(...ground.map(p => p[i])), Math.max(...ground.map(p => p[i]))]);
      this.span = Math.max(...bounds.map(b => b[1] - b[0]));
      this.center = [...bounds.map(b => (b[0] + b[1]) / 2), c.display_altitude_m * 0.30];
      if (!this.fitted) {
        const points = ground.concat([c.gt, c.prediction].map(p => [...p.xy, c.display_altitude_m]));
        for (let i = 0; i < 30; i++) {
          const fits = points.every(p => {
            const q = this.project(p, dimensions);
            return q[3] > 0 && Math.max(Math.abs(q[0] / q[3]), Math.abs(q[1] / q[3])) < 0.87;
          });
          if (fits) break;
          this.distanceScale *= 1.035;
        }
        this.fitted = true;
      }
      this.paint([ground[0], ground[1], ground[2], ground[0], ground[2], ground[3]], gl.TRIANGLES,
        [1, 1, 1, 1], [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1], dimensions);
      const footprint = c.footprint_clipped_uv.map(uv => { const p = xy(uv); p[2] = this.span * 0.001; return p; });
      if (footprint.length >= 3) {
        const triangles = [];
        for (let i = 1; i < footprint.length - 1; i++) triangles.push(footprint[0], footprint[i], footprint[i + 1]);
        this.paint(triangles, gl.TRIANGLES, [0.94, 0.72, 0.25, 0.16], null, dimensions);
        this.thickLines(footprint.map((p, i) => [p, footprint[(i + 1) % footprint.length]]), [0.91, 0.66, 0.12, 1], dimensions);
      }
      for (const [pose, color] of [[c.gt, [0.10, 0.69, 0.50, 1]], [c.prediction, [0.95, 0.36, 0.23, 1]]]) {
        const center = [...pose.xy, c.display_altitude_m];
        if (!center.every(Number.isFinite) || Math.hypot(...pose.xy) > this.span * 4) continue;
        const K = c.K, R = pose.R;
        const corners = [[0, 0], [511, 0], [511, 383], [0, 383]].map(([u, v]) => {
          const ray = [(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], 1];
          return center.map((x, i) => x + c.glyph_depth_m * 1.3 * ray.reduce((s, t, j) => s + R[j][i] * t, 0));
        });
        const segments = corners.map(p => [center, p]).concat(corners.map((p, i) => [p, corners[(i + 1) % 4]]));
        this.thickLines(segments, color, dimensions);
      }
      window.R2LOC_RENDER_STATE = {caseId: c.case_id, textureSize: this.textureSize,
        footprintVertices: footprint.length, webglError: gl.getError(), displayHeightOnly: true};
    }
  }

  let scene;
  try { scene = new MapScene($("scene3d")); }
  catch (error) { $("status").textContent = error.message; }
  function renderNavigation() {
    const items = data.filter(c => c.dataset === group);
    $("dataset").value = group;
    $("counter").textContent = `${index + 1} / ${items.length}`;
    $("sample-buttons").replaceChildren(...items.map((c, i) => {
      const b = document.createElement("button"); b.textContent = String(i + 1);
      b.title = c.sample_id; b.className = i === index ? "active" : "";
      b.setAttribute("aria-pressed", String(i === index));
      b.onclick = () => { index = i; render(); }; return b;
    }));
  }
  async function render() {
    const stamp = ++generation;
    const items = data.filter(c => c.dataset === group);
    index = (index + items.length) % items.length;
    renderNavigation();
    $("status").textContent = "Loading example…";
    const c = items[index];
    try {
      const [query, reference, texture] = await Promise.all([
        loadImage(c.query_url), loadImage(c.reference_url),
        window.location.protocol === "file:" ? loadImage(window.R2LOC_TEXTURES[c.case_id]) : Promise.resolve(null)
      ]);
      if (stamp !== generation) return;
      current = c; currentImages = {query, reference};
      $("query-image").src = c.query_url;
      $("reference-title").textContent = c.reference_type;
      drawMap(c, reference);
      if (scene) scene.load(c, texture || reference);
      $("xy-error").textContent = c.xy_error_m.toFixed(2) + " m";
      $("rotation-error").textContent = c.so3_error_deg.toFixed(2) + "°";
      $("geometry").textContent = `ρ ${c.rho.toFixed(2)} · o ${c.overlap.toFixed(2)}`;
      $("sample-id").textContent = c.sample_id;
      $("status").textContent = "Measured result";
      window.R2LOC_CURRENT_CASE = c.case_id;
    } catch (error) {
      if (stamp === generation) $("status").textContent = error.message;
    }
  }
  groups.forEach(name => { const o = document.createElement("option"); o.textContent = name; $("dataset").append(o); });
  $("dataset").onchange = event => { group = event.target.value; index = 0; render(); };
  $("previous").onclick = () => { index--; render(); };
  $("next").onclick = () => { index++; render(); };
  $("reset-view").onclick = () => { if (scene) { scene.reset(); scene.draw(); } };
  document.addEventListener("keydown", event => {
    if (["SELECT", "INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (event.key === "ArrowRight") { index++; render(); }
    if (event.key === "ArrowLeft") { index--; render(); }
  });
  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (current && currentImages) { drawMap(current, currentImages.reference); if (scene) scene.draw(); }
    }, 80);
  });
  // Public controls for embedding and capturing the measured results.
  window.R2LOC_GALLERY = {
    async select(dataset, sampleIndex) {
      if (!groups.includes(dataset)) throw new Error("Unknown dataset");
      group = dataset; index = sampleIndex;
      await render();
    },
    setView(azimuth, elevation = 0.90) {
      if (!scene) return;
      scene.azimuth = azimuth;
      scene.elevation = Math.max(0.15, Math.min(1.5, elevation));
      scene.draw();
    }
  };
  render();
  // Keep an embedded preview fitted to the compact result card.
  if (window.parent !== window) {
    new ResizeObserver(() => {
      window.parent.postMessage({type: "r2loc-gallery-height", height: Math.ceil(document.querySelector("main").getBoundingClientRect().height)}, "*");
    }).observe(document.querySelector("main"));
  }
})();
