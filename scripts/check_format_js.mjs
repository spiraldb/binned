// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

// Checks that the playground's encoder in docs/format-v1.js reproduces every format v1 test
// vector in tests/fixtures/v1 byte for byte. Run: node scripts/check_format_js.mjs

import { readFileSync, readdirSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const F = createRequire(import.meta.url)(join(root, "docs/format-v1.js"));
const dir = join(root, "tests/fixtures/v1");
const hex = (bytes) => bytes.map((b) => b.toString(16).padStart(2, "0")).join("");
const u32 = (xs) => hex(xs.flatMap((x) => [x & 255, (x >> 8) & 255, (x >> 16) & 255, (x >>> 24) & 255]));

let failures = 0;
const files = readdirSync(dir).filter((f) => f.endsWith(".txt"));
for (const file of files) {
  const fields = Object.fromEntries(
    readFileSync(join(dir, file), "utf8")
      .split("\n")
      .filter((l) => l && !l.startsWith("#"))
      .map((l) => {
        const i = l.indexOf(" ");
        return i < 0 ? [l, ""] : [l.slice(0, i), l.slice(i + 1)];
      }),
  );
  const list = (s) => s.split(",").filter(Boolean);
  const table = fields.table === "0" ? "pow2" : "explicit";
  const enc = F.encode({
    type: F.TYPES[Number(fields.value_type)],
    table,
    blockSize: Number(fields.block_size),
    tz: Number(fields.tz),
    raws: list(fields.values).map((x) => BigInt("0x" + x)),
    lowers: table === "explicit" ? list(fields.lowers).map((x) => BigInt("0x" + x)) : undefined,
    ebits: table === "explicit" ? list(fields.ebits).map(Number) : undefined,
  });
  const got = { bin_ids: hex(enc.binIds), raw_lane_offsets: u32(enc.laneOffsets), raw_bits: hex(enc.rawBits) };
  for (const [k, v] of Object.entries(got)) {
    if (v !== fields[k]) {
      failures++;
      console.error(`${file}: ${k} differs`);
    }
  }
  // Detecting tz from the values must agree with the stored tz.
  const raws = list(fields.values).map((x) => BigInt("0x" + x));
  if (table === "explicit" && F.detectTz(F.TYPES[Number(fields.value_type)], raws) !== Number(fields.tz)) {
    failures++;
    console.error(`${file}: detected tz differs`);
  }
}
if (failures) process.exit(1);
console.log(`docs/format-v1.js reproduces all ${files.length} vectors`);
