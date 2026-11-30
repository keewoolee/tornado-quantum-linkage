// Reference values for tclink/babyjub.py, from the code Tornado Cash runs.
//
// For random notes, computes commitment and nullifierHash two ways:
//   1. circomlib's JS pedersenHash (what tornado-cli and the UI use to make notes),
//   2. a witness of tornado-core's CommitmentHasher circuit, compiled with
//      circom 0.0.35 (the compiler tornado-core uses),
// checks they agree, and writes them as JSON. Also records circomlib's
// generator points, recomputed from their blake256 definition.
//
// Setup (any empty directory; --ignore-scripts skips native builds):
//   npm install --ignore-scripts circom@0.0.35 \
//     "git+https://github.com/tornadocash/circomlib.git#c372f14d324d57339c88451834bf2824e73bbdbc"
//   NODE_PATH=<that dir>/node_modules node tools/pedersen_vectors.js 20 tests/pedersen_vectors.json
const crypto = require("crypto");
const fs = require("fs");
const os = require("os");
const path = require("path");
const snarkjs = require("snarkjs");
const compiler = require("circom");
const pedersen = require("circomlib/src/pedersenHash.js");
const babyJub = require("circomlib/src/babyjub.js");

const bigInt = snarkjs.bigInt;
const count = parseInt(process.argv[2] || "20", 10);
const outFile = process.argv[3] || "tests/pedersen_vectors.json";

// CommitmentHasher, copied verbatim from tornado-core circuits/withdraw.circom.
const HASHER = `
template CommitmentHasher() {
    signal input nullifier;
    signal input secret;
    signal output commitment;
    signal output nullifierHash;

    component commitmentHasher = Pedersen(496);
    component nullifierHasher = Pedersen(248);
    component nullifierBits = Num2Bits(248);
    component secretBits = Num2Bits(248);
    nullifierBits.in <== nullifier;
    secretBits.in <== secret;
    for (var i = 0; i < 248; i++) {
        nullifierHasher.in[i] <== nullifierBits.out[i];
        commitmentHasher.in[i] <== nullifierBits.out[i];
        commitmentHasher.in[i + 248] <== secretBits.out[i];
    }

    commitment <== commitmentHasher.out[0];
    nullifierHash <== nullifierHasher.out[0];
}
component main = CommitmentHasher();
`;

// tornado-cli: pedersenHash = data => babyJub.unpackPoint(pedersen.hash(data))[0]
const hashX = (buf) => babyJub.unpackPoint(pedersen.hash(buf))[0];

async function main() {
  const lib = path.dirname(require.resolve("circomlib/package.json"));
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "tc-")), "hasher.circom");
  fs.writeFileSync(file,
    `include "${lib}/circuits/bitify.circom";\ninclude "${lib}/circuits/pedersen.circom";\n` + HASHER);
  const circuit = new snarkjs.Circuit(await compiler(file));

  // Edge cases first, then random notes as tornado-cli makes them (rbigint(31)).
  const max = bigInt.one.shl(248).sub(bigInt.one);
  const notes = [[bigInt.zero, bigInt.zero], [bigInt.one, bigInt.zero], [bigInt.zero, bigInt.one],
                 [max, max]];
  while (notes.length < count) {
    notes.push([bigInt.leBuff2int(crypto.randomBytes(31)), bigInt.leBuff2int(crypto.randomBytes(31))]);
  }

  const out = [];
  for (const [n, s] of notes) {
    const pre = Buffer.concat([n.leInt2Buff(31), s.leInt2Buff(31)]);
    const C = hashX(pre);
    const N = hashX(n.leInt2Buff(31));
    const w = circuit.calculateWitness({ nullifier: n.toString(), secret: s.toString() });
    const Cc = w[circuit.getSignalIdx("main.commitment")];
    const Nc = w[circuit.getSignalIdx("main.nullifierHash")];
    if (!C.equals(Cc) || !N.equals(Nc)) throw new Error(`JS and circuit disagree for ${n}, ${s}`);
    out.push({ nullifier: n.toString(), secret: s.toString(),
               commitment: C.toString(), nullifierHash: N.toString() });
  }
  const bases = [0, 1, 2].map(i => pedersen.getBasePoint(i).map(String));
  fs.writeFileSync(outFile, JSON.stringify({ source: "circomlib c372f14 pedersenHash.js + tornado-core CommitmentHasher " +
                               "witness (circom 0.0.35), checked equal",
                               subOrder: babyJub.subOrder.toString(), bases, notes: out }, null, 1) + "\n");
  console.error(`${out.length} notes, JS == circuit -> ${outFile}`);
}

main().catch(e => { console.error(e); process.exit(1); });
