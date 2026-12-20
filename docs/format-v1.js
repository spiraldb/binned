// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

// An encoder for binned format v1, written from FORMAT.md, and the playground that draws its
// output on format-v1.html. scripts/check_format_js.mjs checks the encoder against every vector
// in tests/fixtures/v1, so it produces the same bytes as the crate.

(function (root) {
  "use strict";

  const TYPES = [
    { id: 0, name: "u8", bits: 8, signed: false, float: false, maxTz: 0 },
    { id: 1, name: "u16", bits: 16, signed: false, float: false, maxTz: 0 },
    { id: 2, name: "u32", bits: 32, signed: false, float: false, maxTz: 0 },
    { id: 3, name: "u64", bits: 64, signed: false, float: false, maxTz: 0 },
    { id: 4, name: "i8", bits: 8, signed: true, float: false, maxTz: 0 },
    { id: 5, name: "i16", bits: 16, signed: true, float: false, maxTz: 0 },
    { id: 6, name: "i32", bits: 32, signed: true, float: false, maxTz: 0 },
    { id: 7, name: "i64", bits: 64, signed: true, float: false, maxTz: 0 },
    { id: 8, name: "f16", bits: 16, signed: true, float: true, maxTz: 10 },
    { id: 9, name: "f32", bits: 32, signed: true, float: true, maxTz: 23 },
    { id: 10, name: "f64", bits: 64, signed: true, float: true, maxTz: 52 },
  ];
  const typeByName = Object.fromEntries(TYPES.map((t) => [t.name, t]));
  const ones = (bits) => (1n << BigInt(bits)) - 1n;
  const bitLen = (x) => (x === 0n ? 0 : x.toString(2).length);

  // Raw bits of one typed value, zero-extended. Floats also accept nan, -nan, inf and -inf.
  function parseValue(type, text) {
    const s = text.trim().toLowerCase();
    if (!s) throw new Error("empty value");
    if (type.float) {
      if (s.startsWith("0x")) return BigInt(s) & ones(type.bits);
      const dv = new DataView(new ArrayBuffer(8));
      const neg = s.startsWith("-");
      const body = neg ? s.slice(1) : s.replace(/^\+/, "");
      let x;
      if (body === "nan") x = NaN;
      else if (body === "inf" || body === "infinity") x = Infinity;
      else {
        x = Number(body);
        if (Number.isNaN(x)) throw new Error(`"${text.trim()}" is not a number`);
      }
      let bits;
      if (type.bits === 64) {
        dv.setFloat64(0, x);
        bits = dv.getBigUint64(0);
      } else if (type.bits === 32) {
        dv.setFloat32(0, x);
        bits = BigInt(dv.getUint32(0));
      } else {
        throw new Error("type f16 values as raw bits, such as 0x3c00");
      }
      return neg ? bits | (1n << BigInt(type.bits - 1)) : bits;
    }
    let v;
    try {
      v = BigInt(s);
    } catch {
      throw new Error(`"${text.trim()}" is not an integer`);
    }
    const lo = type.signed ? -(1n << BigInt(type.bits - 1)) : 0n;
    const hi = type.signed ? (1n << BigInt(type.bits - 1)) - 1n : ones(type.bits);
    if (v < lo || v > hi) throw new Error(`${v} does not fit in ${type.name}`);
    return v & ones(type.bits);
  }

  // How a value's raw bits read back as text.
  function showValue(type, bits) {
    if (type.float) {
      const dv = new DataView(new ArrayBuffer(8));
      let x;
      if (type.bits === 64) {
        dv.setBigUint64(0, bits);
        x = dv.getFloat64(0);
      } else if (type.bits === 32) {
        dv.setUint32(0, Number(bits));
        x = dv.getFloat32(0);
      } else return "0x" + bits.toString(16).padStart(4, "0");
      if (Number.isNaN(x)) return bits >> BigInt(type.bits - 1) ? "-NaN" : "NaN";
      if (Object.is(x, -0)) return "-0";
      return String(x);
    }
    if (type.signed && bits >> BigInt(type.bits - 1)) return String(bits - (1n << BigInt(type.bits)));
    return String(bits);
  }

  // The largest shift that every value's low bits allow, as the crate's encoders choose it.
  function detectTz(type, raws) {
    if (!type.float) return 0;
    const or = raws.reduce((a, b) => a | b, 0n);
    if (or === 0n) return 0;
    let tz = 0;
    while (((or >> BigInt(tz)) & 1n) === 0n) tz++;
    return Math.min(tz, type.maxTz);
  }

  // The forward bijection to the ordered value q.
  function toOrdered(type, table, tz, bits) {
    const w = BigInt(type.bits);
    if (type.float) {
      const negative = (bits >> (w - 1n)) & 1n;
      const widthMask = ones(type.bits) >> BigInt(tz);
      const topBit = 1n << (w - 1n - BigInt(tz));
      return (bits >> BigInt(tz)) ^ (negative ? widthMask : topBit);
    }
    if (type.signed && table === "explicit") return bits ^ (1n << (w - 1n));
    return bits;
  }

  function pow2Table() {
    const lowers = [];
    const ebits = [];
    for (let b = 0; b <= 64; b++) {
      lowers.push(b < 2 ? BigInt(b) : 1n << BigInt(b - 1));
      ebits.push(b < 2 ? 0 : b - 1);
    }
    return { lowers, ebits };
  }

  // A simple table for the demo: up to four bins, split only at gaps much wider than the average
  // gap. Not the crate's learner.
  function autoLowers(qs) {
    const u = [...new Set(qs.map(String))].map(BigInt).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    if (u.length === 0) return [0n];
    if (u.length <= 4) return u;
    const gaps = u.slice(1).map((q, i) => ({ i: i + 1, g: q - u[i] }));
    const mean = (u[u.length - 1] - u[0]) / BigInt(gaps.length);
    const wide = gaps.filter((x) => x.g > 4n * mean);
    wide.sort((a, b) => (a.g < b.g ? 1 : a.g > b.g ? -1 : a.i - b.i));
    const cuts = wide.slice(0, 3).map((x) => x.i).sort((a, b) => a - b);
    return [u[0], ...cuts.map((i) => u[i])];
  }

  // Encodes values given as raw bits. `lowers` (and optionally `ebits`) give an explicit table;
  // without `ebits`, each bin gets the width its rows need. Throws on input the format rejects.
  function encode({ type, table, blockSize, raws, lowers, ebits, tz }) {
    if (!Number.isInteger(blockSize) || blockSize < 4 || blockSize % 4)
      throw new Error("block size must be a positive multiple of 4");
    tz = tz ?? detectTz(type, raws);
    const qs = raws.map((b) => toOrdered(type, table, tz, b));
    const maxQ = ones(type.bits - tz);
    let tableLowers;
    let tableEbits;
    if (table === "pow2") {
      if (type.float) throw new Error("Pow2 needs an integer type");
      ({ lowers: tableLowers, ebits: tableEbits } = pow2Table());
      raws.forEach((b, i) => {
        if (type.signed && b >> BigInt(type.bits - 1))
          throw new Error(`row ${i} is negative, which Pow2 cannot hold: use Explicit`);
      });
    } else {
      tableLowers = lowers;
      if (tableLowers.length < 1 || tableLowers.length > 256) throw new Error("an explicit table needs 1 to 256 bins");
      tableLowers.forEach((lo, i) => {
        if (lo > maxQ) throw new Error(`lower bound ${lo} is above the largest ordered value`);
        if (i && lo <= tableLowers[i - 1]) throw new Error("lower bounds must be strictly increasing");
      });
    }
    const binOf = (q, i) => {
      let lo = 0;
      let hi = tableLowers.length - 1;
      if (q < tableLowers[0]) throw new Error(`row ${i} is below the first lower bound`);
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (tableLowers[mid] <= q) lo = mid;
        else hi = mid - 1;
      }
      return lo;
    };
    const binIds = qs.map(binOf);
    if (table === "explicit" && !ebits) {
      tableEbits = tableLowers.map(() => 0);
      qs.forEach((q, i) => {
        const b = binIds[i];
        tableEbits[b] = Math.max(tableEbits[b], bitLen(q - tableLowers[b]));
      });
    } else if (table === "explicit") tableEbits = ebits;

    const n = raws.length;
    const widths = binIds.map((b) => tableEbits[b]);
    // The crate's Pow2 writer drops both remainder streams when no row has bits; its explicit writer when no bin has.
    const present = n > 0 && (table === "pow2" ? Math.max(0, ...widths) : Math.max(...tableEbits)) > 0;
    const rows = qs.map((q, i) => ({ raw: raws[i], q, bin: binIds[i], rem: q - tableLowers[binIds[i]], width: widths[i] }));
    const offsets = [];
    const bytes = [];
    const blocks = [];
    for (let start = 0, block = 0; start < n; start += blockSize, block++) {
      const end = Math.min(start + blockSize, n);
      const quads = Math.floor((end - start) / 4) * 4;
      const lanes = [[], [], [], []];
      for (let i = start; i < end; i++) lanes[i - start < quads ? (i - start) % 4 : 0].push(i);
      blocks.push({ start, end, lanes });
      for (let lane = 0; lane < 4; lane++) {
        const laneStart = bytes.length;
        let cursor = 0;
        for (const i of lanes[lane]) {
          rows[i].block = block;
          rows[i].lane = lane;
          rows[i].bit = laneStart * 8 + cursor;
          cursor += widths[i];
        }
        offsets.push(laneStart);
        const laneBytes = Math.ceil(cursor / 8);
        for (let k = 0; k < laneBytes; k++) bytes.push(0);
        for (const i of lanes[lane]) {
          const r = rows[i];
          for (let k = 0; k < r.width; k++)
            if ((r.rem >> BigInt(k)) & 1n) bytes[(r.bit + k) >> 3] |= 1 << ((r.bit + k) & 7);
        }
      }
    }
    offsets.push(bytes.length);
    const rawBits = present ? [...bytes, ...new Array(16).fill(0)] : [];
    const laneOffsets = present ? offsets : [];
    return { type, table, tz, blockSize, lowers: tableLowers, ebits: tableEbits, binIds, laneOffsets, rawBits, rows, blocks, present };
  }

  const api = { TYPES, typeByName, parseValue, showValue, detectTz, toOrdered, pow2Table, autoLowers, encode };
  if (typeof module === "object" && module.exports) module.exports = api;
  root.BinnedFormat = api;

  // ------------------------------------------------------------------ playground
  if (typeof document === "undefined") return;
  const $ = (id) => document.getElementById(id);
  const form = $("pg-form");
  if (!form) return;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const hex2 = (b) => b.toString(16).padStart(2, "0");
  const MAX_SHOWN = 64;

  const PRESETS = {
    example: { values: "13, 5, 8, 0, 3, 2, 6", type: "u64", table: "pow2", block: 8 },
    clusters: { values: "100, 101, 103, 5000, 5003, 5001, 102, 5007", type: "u32", table: "explicit", block: 8 },
    signed: { values: "-3, -1, 0, 2, -2, 1, 7, -8, 3", type: "i16", table: "explicit", block: 4 },
    floats: { values: "0.5, 1.5, -2.25, 3, 0, -0.75, 10.5", type: "f64", table: "explicit", block: 4 },
    specials: { values: "0, -0, inf, -inf, nan, 1.5, -2.25", type: "f64", table: "explicit", block: 4 },
    wide: { values: "0, 18446744073709551615, 9223372036854775808, 12345, 7", type: "u64", table: "pow2", block: 4 },
  };

  function fill(name) {
    const p = PRESETS[name];
    $("pg-values").value = p.values;
    $("pg-type").value = p.type;
    $("pg-table").value = p.table;
    $("pg-block").value = p.block;
    $("pg-auto").checked = true;
    render();
  }

  function readInput() {
    const type = typeByName[$("pg-type").value];
    const table = $("pg-table").value;
    const blockSize = Number($("pg-block").value);
    const parts = $("pg-values").value.split(/[\s,]+/).filter(Boolean);
    const raws = parts.map((s) => parseValue(type, s));
    let lowers;
    if (table === "explicit") {
      const tz = detectTz(type, raws);
      if ($("pg-auto").checked) {
        lowers = autoLowers(raws.map((b) => toOrdered(type, table, tz, b)));
        $("pg-lowers").value = lowers.map((q) => (type.float ? "0x" + q.toString(16) : String(q))).join(", ");
      } else {
        lowers = $("pg-lowers").value.split(/[\s,]+/).filter(Boolean).map((s) => {
          try {
            return BigInt(s);
          } catch {
            throw new Error(`lower bound "${s}" is not an integer`);
          }
        });
      }
    }
    return { type, table, blockSize, raws, lowers };
  }

  const laneCls = (r) => (r.width ? `l${r.lane}` : "l-none");

  function bitsOf(r) {
    if (!r.width) return '<span class="none">no bits</span>';
    return [...r.rem.toString(2).padStart(r.width, "0")]
      .map((c) => `<b class="${laneCls(r)}">${c}</b>`)
      .join("");
  }

  function render() {
    const out = $("pg-out");
    const lowersWrap = $("pg-lowers-wrap");
    lowersWrap.hidden = $("pg-table").value !== "explicit";
    $("pg-lowers").readOnly = $("pg-auto").checked;
    let enc;
    try {
      enc = encode(readInput());
    } catch (e) {
      out.innerHTML = `<p class="pg-err" role="alert">${esc(e.message)}</p>`;
      return;
    }
    const { type, rows } = enc;
    const shown = rows.slice(0, MAX_SHOWN);
    const used = new Set(enc.binIds).size;
    const n = rows.length;
    // Bits per value as an entropy coder would see the bin IDs: their order-0 entropy.
    const counts = {};
    enc.binIds.forEach((b) => (counts[b] = (counts[b] || 0) + 1));
    const idBits = n ? Object.values(counts).reduce((h, c) => h - (c / n) * Math.log2(c / n), 0) : 0;
    const remBits = n ? rows.reduce((t, r) => t + r.width, 0) / n : 0;
    const qs = rows.map((r) => r.q);
    const span = n ? qs.reduce((a, b) => (b > a ? b : a)) - qs.reduce((a, b) => (b < a ? b : a)) : 0n;
    const packed = Math.max(1, span.toString(2).length) * (span === 0n ? 0 : 1);
    const fmt = (x) => (Number.isInteger(x) ? String(x) : x.toFixed(2));
    const offBytes = enc.laneOffsets.length * 4;
    const remBytes = Math.max(0, enc.rawBits.length - 16);
    const note = rows.length > MAX_SHOWN ? `<p class="small">Showing the first ${MAX_SHOWN} of ${rows.length} rows.</p>` : "";

    const rowHtml = shown
      .map(
        (r, i) => `<li data-r="${i}"><span class="v">${esc(showValue(type, r.raw))}</span>
<span class="q" title="ordered value q">q ${type.float ? "0x" + r.q.toString(16) : r.q}</span>
<span class="bin">bin ${r.bin}</span><span class="bits">${bitsOf(r)}</span>
<span class="lane">${r.width ? "lane " + r.lane : ""}</span></li>`,
      )
      .join("");

    const blockHtml = enc.blocks
      .filter((b) => b.start < MAX_SHOWN)
      .map(
        (b, k) => `<div class="blk"><div class="small">block ${k} · rows ${b.start}–${b.end - 1}</div>${b.lanes
          .map(
            (lane, l) => `<div class="ln"><span class="sw l${l}"></span><span class="small">lane ${l}</span>${lane
              .filter((i) => i < MAX_SHOWN)
              .map((i) => `<span class="chip ${laneCls(rows[i])}" data-r="${i}">${i}</span>`)
              .join("")}</div>`,
          )
          .join("")}</div>`,
      )
      .join("");

    const idHtml = enc.binIds
      .slice(0, MAX_SHOWN)
      .map((b, i) => `<span class="byte" data-r="${i}">${hex2(b)}</span>`)
      .join("");

    const offHtml = enc.present
      ? enc.laneOffsets
          .map((o, i) => {
            const last = i === enc.laneOffsets.length - 1;
            return `<span class="byte wide ${last ? "lend" : "l" + (i % 4)}" title="${last ? "end" : `block ${Math.floor(i / 4)} lane ${i % 4}`}">${o}</span>`;
          })
          .join("")
      : '<span class="small">empty: no row has remainder bits</span>';

    // Which row owns each bit of raw_bits.
    const owner = [];
    for (const [i, r] of rows.entries()) for (let k = 0; k < r.width; k++) owner[r.bit + k] = i;
    const dataBytes = enc.present ? enc.rawBits.length - 16 : 0;
    const shownBytes = Math.min(dataBytes, 96);
    let rawHtml = "";
    for (let j = 0; j < shownBytes; j++) {
      let cells = "";
      for (let k = 0; k < 8; k++) {
        const o = owner[j * 8 + k];
        const bit = (enc.rawBits[j] >> k) & 1;
        cells +=
          o === undefined
            ? `<i class="pad">${bit}</i>`
            : `<i class="l${rows[o].lane}" data-r="${o}">${bit}</i>`;
      }
      rawHtml += `<span class="rb"><span class="bitrow">${cells}</span><span class="small">${hex2(enc.rawBits[j])}</span></span>`;
    }
    if (enc.present) rawHtml += `<span class="rb slackbox"><span class="small">+ 16 zero bytes</span></span>`;
    else rawHtml = '<span class="small">empty</span>';

    const binHtml = [...new Set(enc.binIds)]
      .sort((a, b) => a - b)
      .slice(0, 24)
      .map((b) => {
        const count = enc.binIds.filter((x) => x === b).length;
        return `<tr><td>${b}</td><td>${type.float ? "0x" + enc.lowers[b].toString(16) : enc.lowers[b]}</td><td>${enc.ebits[b]}</td><td>${count}</td></tr>`;
      })
      .join("");

    out.innerHTML = `
<p class="pg-sum"><strong>≈ ${fmt(idBits + remBits)} bits per value</strong>: ${fmt(remBits)} remainder + ${fmt(idBits)} bin ID once entropy-coded.
Bit-packing from the minimum needs ${packed}, raw ${type.bits}.</p>
<p class="small">${n} rows · ${used} of ${enc.lowers.length === 65 && enc.table === "pow2" ? 65 : enc.lowers.length} bins used · ${enc.table === "pow2" ? "Pow2" : "Explicit"} · tz ${enc.tz}.
Stored: ${enc.binIds.length} B of bin IDs before entropy coding, ${offBytes} B of lane offsets, ${remBytes} B of remainders${enc.present ? " and 16 B of slack" : ""}. Offsets and slack are per column, so they matter only for tiny inputs.</p>
<div class="pg-grid">
<div><h3>Rows: value, ordered q, bin, remainder (high bit first)</h3><ol class="rows">${rowHtml}</ol>${note}</div>
<div><h3>Bins</h3><div class="scroll"><table class="bins"><thead><tr><th>bin</th><th>lower (q)</th><th>bits</th><th>rows</th></tr></thead><tbody>${binHtml}</tbody></table></div>
<h3>Blocks and lanes</h3>${blockHtml}</div>
</div>
<h3>Stored column</h3>
<p class="mono small">value_type ${type.id} (${type.name}) · table ${enc.table === "pow2" ? "0 (Pow2)" : "1 (Explicit)"} · layout 0 · block_size ${enc.blockSize} · tz ${enc.tz} · features 0${
      enc.table === "explicit" ? ` · ${enc.lowers.length} bins` : ""
    }</p>
<div class="lbl">bin_ids (u8 child)</div><div class="bytes">${idHtml}</div>
<div class="lbl">raw_lane_offsets (u32 buffer)</div><div class="bytes">${offHtml}</div>
<div class="lbl">raw_bits (u8 child): bit 0 on the left of each byte${dataBytes > shownBytes ? `, first ${shownBytes} of ${dataBytes} bytes` : ""}</div><div class="bytes">${rawHtml}</div>`;
  }

  // Hovering or focusing a row highlights it everywhere.
  let lit = null;
  function light(r) {
    if (lit === r) return;
    document.querySelectorAll(".hl").forEach((e) => e.classList.remove("hl"));
    lit = r;
    if (r !== null) document.querySelectorAll(`#pg-out [data-r="${r}"]`).forEach((e) => e.classList.add("hl"));
  }
  $("pg-out").addEventListener("pointerover", (e) => {
    const el = e.target.closest("[data-r]");
    light(el ? el.dataset.r : null);
  });
  $("pg-out").addEventListener("pointerleave", () => light(null));

  form.addEventListener("submit", (e) => e.preventDefault());
  form.addEventListener("input", render);
  document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => fill(b.dataset.preset)));
  render();
})(typeof globalThis !== "undefined" ? globalThis : this);
