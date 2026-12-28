(function () {
  "use strict";

  const AXIS = "#94a3b8";
  const GRID = "rgba(148, 163, 184, 0.25)";
  const TEXT = "#475569";
  const FAINT = "#64748b";

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width || canvas.parentElement.clientWidth || 600));
    const h = Math.max(200, Math.floor(rect.height || 280));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function fmtCompact(v) {
    if (v === 0) return "0";
    const abs = Math.abs(v);
    if (abs >= 1000) {
      const units = ["k", "M", "B"];
      let u = -1;
      let x = v;
      while (Math.abs(x) >= 1000 && u < units.length - 1) {
        x /= 1000;
        u += 1;
      }
      return x.toFixed(Math.abs(x) >= 100 ? 0 : 1) + units[u];
    }
    if (abs < 0.01) {
      return v.toExponential(1);
    }
    if (abs < 1) {
      return v.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
    }
    return v.toFixed(abs < 10 ? 2 : 1).replace(/0+$/, "").replace(/\.$/, "");
  }

  function fmtTick(v, logY) {
    if (logY) {
      return fmtCompact(Math.pow(10, v));
    }
    return fmtCompact(v);
  }

  function drawLegend(ctx, series, rightX, y) {
    ctx.font = "11px Inter, system-ui, sans-serif";
    ctx.textBaseline = "middle";
    let x = rightX;
    const items = series.filter((s) => s.name);
    const widths = items.map((s) => ctx.measureText(s.name).width + 22);
    const total = widths.reduce((a, b) => a + b, 0) + Math.max(0, items.length - 1) * 14;
    x = rightX - total;
    items.forEach((s, i) => {
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(x + 4, y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = TEXT;
      ctx.textAlign = "left";
      ctx.fillText(s.name, x + 13, y + 0.5);
      x += widths[i] + 14;
    });
  }

  function drawLineChart(canvas, config) {
    const { ctx, w, h } = setupCanvas(canvas);
    const series = (config.series || []).filter((s) => Array.isArray(s.data));
    const logY = !!config.logY;
    const pad = { l: 60, r: 18, t: 30, b: 40 };
    const plotW = w - pad.l - pad.r;
    const plotH = h - pad.t - pad.b;

    let yMin = Infinity;
    let yMax = -Infinity;
    let maxLen = 2;
    series.forEach((s) => {
      maxLen = Math.max(maxLen, s.data.length);
      s.data.forEach((v) => {
        if (v === null || v === undefined || !isFinite(v)) return;
        const y = logY ? Math.log10(Math.max(v, 1e-12)) : v;
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
      });
    });
    if (!isFinite(yMin)) {
      yMin = 0;
      yMax = 1;
    }
    if (yMin === yMax) {
      yMin -= 1;
      yMax += 1;
    }
    const padSpan = (yMax - yMin) * 0.08;
    yMin -= padSpan;
    yMax += padSpan;

    const xMax = typeof config.xMax === "number" && config.xMax > 0 ? config.xMax : maxLen - 1;
    const xAt = (i) => pad.l + (maxLen <= 1 ? 0 : (i / (maxLen - 1)) * plotW);
    const yAt = (v) => {
      const y = logY ? Math.log10(Math.max(v, 1e-12)) : v;
      return pad.t + (1 - (y - yMin) / (yMax - yMin)) * plotH;
    };

    ctx.lineWidth = 1;
    ctx.font = "10.5px Inter, system-ui, sans-serif";
    const ticks = 5;
    for (let i = 0; i <= ticks; i++) {
      const t = i / ticks;
      const y = pad.t + t * plotH;
      const value = yMax - t * (yMax - yMin);
      ctx.strokeStyle = GRID;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + plotW, y);
      ctx.stroke();
      ctx.fillStyle = FAINT;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(fmtTick(value, logY), pad.l - 9, y);
    }

    for (let i = 0; i <= 4; i++) {
      const t = i / 4;
      const x = pad.l + t * plotW;
      ctx.strokeStyle = GRID;
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + plotH);
      ctx.stroke();
      const idx = Math.round(t * xMax);
      ctx.fillStyle = FAINT;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(fmtCompact(idx), x, pad.t + plotH + 8);
    }

    ctx.strokeStyle = AXIS;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, pad.t + plotH);
    ctx.lineTo(pad.l + plotW, pad.t + plotH);
    ctx.stroke();

    ctx.font = "11px Inter, system-ui, sans-serif";
    ctx.fillStyle = TEXT;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    if (config.xLabel) {
      ctx.fillText(config.xLabel, pad.l + plotW / 2, h - 6);
    }

    ctx.save();
    ctx.translate(13, pad.t + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    if (config.yLabel) {
      ctx.fillText(config.yLabel, 0, 0);
    }
    ctx.restore();

    series.forEach((s) => {
      const data = s.data;
      if (!data.length) return;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.globalAlpha = s.alpha !== undefined ? s.alpha : 1;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < data.length; i++) {
        const v = data[i];
        if (v === null || v === undefined || !isFinite(v)) {
          started = false;
          continue;
        }
        const x = xAt(i);
        const y = yAt(v);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.globalAlpha = 1;

      for (let i = data.length - 1; i >= 0; i--) {
        const v = data[i];
        if (v !== null && v !== undefined && isFinite(v)) {
          ctx.fillStyle = s.color;
          ctx.beginPath();
          ctx.arc(xAt(i), yAt(v), 3, 0, Math.PI * 2);
          ctx.fill();
          break;
        }
      }
    });

    drawLegend(ctx, series, pad.l + plotW, 12);
  }

  function drawBarChart(canvas, config) {
    const { ctx, w, h } = setupCanvas(canvas);
    const labels = config.labels || [];
    const series = (config.series || []).filter((s) => Array.isArray(s.data));
    const pad = { l: 54, r: 18, t: 34, b: 40 };
    const plotW = w - pad.l - pad.r;
    const plotH = h - pad.t - pad.b;

    let yMin = 0;
    let yMax = 0;
    series.forEach((s) =>
      s.data.forEach((v) => {
        if (typeof v !== "number" || !isFinite(v)) return;
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      })
    );
    if (yMin === yMax) {
      yMax = yMin + 1;
    }
    const span = yMax - yMin;
    yMin = yMin < 0 ? yMin - span * 0.1 : 0;
    yMax = yMax + span * 0.1;

    const yAt = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * plotH;
    const baseY = yAt(0);

    ctx.font = "10.5px Inter, system-ui, sans-serif";
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const t = i / ticks;
      const y = pad.t + t * plotH;
      const value = yMax - t * (yMax - yMin);
      ctx.strokeStyle = GRID;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + plotW, y);
      ctx.stroke();
      ctx.fillStyle = FAINT;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(fmtCompact(value), pad.l - 9, y);
    }

    if (yMin < 0) {
      ctx.strokeStyle = AXIS;
      ctx.beginPath();
      ctx.moveTo(pad.l, baseY);
      ctx.lineTo(pad.l + plotW, baseY);
      ctx.stroke();
    }

    const groupW = plotW / Math.max(1, labels.length);
    const barGap = 3;
    const seriesCount = Math.max(1, series.length);
    const availW = groupW * 0.68;
    const barW = Math.max(4, (availW - barGap * (seriesCount - 1)) / seriesCount);

    labels.forEach((label, i) => {
      const groupCenter = pad.l + groupW * (i + 0.5);
      const totalW = barW * seriesCount + barGap * (seriesCount - 1);
      let x = groupCenter - totalW / 2;
      series.forEach((s) => {
        const v = s.data[i];
        if (typeof v === "number" && isFinite(v)) {
          const top = yAt(Math.max(v, 0));
          const bottom = yAt(Math.min(v, 0));
          ctx.fillStyle = s.color;
          ctx.beginPath();
          const radius = Math.min(4, barW / 2);
          roundRect(ctx, x, top, barW, Math.max(1, bottom - top), radius);
          ctx.fill();
        }
        x += barW + barGap;
      });
      ctx.fillStyle = TEXT;
      ctx.font = "11px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(label, groupCenter, pad.t + plotH + 9);
    });

    ctx.strokeStyle = AXIS;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, pad.t + plotH);
    ctx.lineTo(pad.l + plotW, pad.t + plotH);
    ctx.stroke();

    drawLegend(ctx, series, pad.l + plotW, 12);
  }

  function roundRect(ctx, x, y, width, height, radius) {
    const r = Math.min(radius, width / 2, height / 2);
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + width - r, y);
    ctx.quadraticCurveTo(x + width, y, x + width, y + r);
    ctx.lineTo(x + width, y + height - r);
    ctx.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
    ctx.lineTo(x + r, y + height);
    ctx.quadraticCurveTo(x, y + height, x, y + height - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
  }

  window.RLCharts = { drawLineChart, drawBarChart, fmtCompact };
})();
