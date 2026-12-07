// Why a short Holm certificate need not be cheap to FIND.
// Run: node case-studies/targeted-disclosure/witness-search.mjs
//
// Model: Cartesian p-value intervals and equal-cost exact queries. This
// starts with an exact synthetic argument and instantiates it below with paired data.
// This does not give archive savings, statistical power or measured wall-clock cost.
//
// For n >= 2, set L = alpha/n and H = alpha/(n-1), with 0 < alpha <= 1.
// All intervals are [L,H]. All H means no rejections. Once one L has
// been queried, every completion rejects all n: at least one value
// passes the first threshold, and every value passes the second.
//
// On all H, every query is forced before stopping: any unqueried
// coordinate could instead be L. With one L, the offline certificate
// is one query, but the policy follows its all-H order until that hit.
// For each random seed, averaging the hit rank over the n possible
// positions gives (n+1)/2. Hence for every randomized, always-correct
// policy there is a fixed position with at least that expected cost.
// A uniform random order attains equality on this restricted family.
// Deterministic worst case is n; repeats can only increase the cost.
//
// Below, exhaust every all-H query subset and every singleton witness
// position through n=12, checking the Holm decisions at both corners.
// The proof above, not finite testing, covers arbitrary n.

function rejectCount(values, alphaNumerator) {
  const ordered = [...values].sort((a, b) => a - b);
  let i = 0;
  while (i < ordered.length && ordered[i] * (ordered.length - i) <= alphaNumerator) i++;
  return i;
}

function check(ok, message) {
  if (!ok) throw new Error(message);
}

let prefixes = 0;
let singletons = 0;
for (let n = 2; n <= 12; n++) {
  // All numbers share denominator 100*n*(n-1); alpha = 0.05.
  const a = 5 * n * (n - 1);
  const lo = 5 * (n - 1);
  const hi = 5 * n;
  const count = 2 ** n;
  check(rejectCount(Array(n).fill(hi), a) === 0, 'all-high world must reject nothing');
  for (let mask = 0; mask < count; mask++) {
    const lowerCorner = Array.from({ length: n }, (_, i) => (mask >> i) & 1 ? hi : lo);
    check(rejectCount(lowerCorner, a) === (mask === count - 1 ? 0 : n),
          `high-only prefix n=${n}, mask=${mask}`);
    prefixes++;
  }
  for (let j = 0; j < n; j++) {
    const upperCorner = Array(n).fill(hi);
    upperCorner[j] = lo;
    check(rejectCount(upperCorner, a) === n, `singleton certificate n=${n}, j=${j}`);
    singletons++;
  }
}
console.log(`Verified ${prefixes} all-high query subsets and ${singletons} singleton certificates.`);

// Paired-data witness at the archive's family size (40 comparisons).
// One fixed anchor A (33 correct) is compared with 40 leaf models B_j
// (11 correct each) on the same 44 item IDs. Each leaf's overlap with A
// can be chosen independently from 0 through 11, while A never changes.
// Overlap 0 is high and overlap 11 is low. All feasible p-values pass
// cutoff two. Only the 40 prespecified anchor-leaf records can be queried.
// This is not a bound for a protocol that also queries leaf-leaf records.
function exactMcNemar(a, b, overlap) {
  const left = a - overlap, right = b - overlap, d = left + right;
  let c = 1n, tail = 1n;
  for (let j = 1; j <= Math.min(left, right); j++) {
    c = c * BigInt(d - j + 1) / BigInt(j);
    tail += c;
  }
  const den = 1n << BigInt(d);
  return { num: 2n * tail < den ? 2n * tail : den, den };
}

const n = 40, a = 33, b = 11;
const gt = (x, y) => x.num * y.den > y.num * x.den;
const h = exactMcNemar(a, b, 0), l = exactMcNemar(a, b, 11);
check(gt(h, { num: 1n, den: 800n }), 'high must fail threshold one');
check(!gt(h, { num: 1n, den: 780n }), 'high must pass threshold two');
check(!gt(l, { num: 1n, den: 800n }), 'low must pass threshold one');
const setA = new Set(Array.from({ length: a }, (_, j) => j));
const leaf = overlap => new Set([...Array.from({ length: overlap }, (_, j) => j),
                                ...Array.from({ length: b - overlap }, (_, j) => a + j)]);
for (let overlap = 0; overlap <= b; overlap++) {
  const setB = leaf(overlap);
  check(setA.size === a && setB.size === b && Math.max(...setB) < 44, 'same margins/items');
  check([...setB].filter(j => setA.has(j)).length === overlap, 'attainable overlap');
  const p = exactMcNemar(a, b, overlap);
  check(!gt(p, h) && !gt(l, p), 'exact range from the same margins');
}
for (let witness = -1; witness < n; witness++) {
  const leaves = Array.from({ length: n }, (_, j) => leaf(j === witness ? b : 0));
  for (let j = 0; j < leaves.length; j++) {
    const overlap = [...leaves[j]].filter(item => setA.has(item)).length;
    const p = exactMcNemar(setA.size, leaves[j].size, overlap);
    check(gt(p, {num: 1n, den: 800n}) === (j !== witness),
          `same anchored run, witness=${witness}, leaf=${j}`);
  }
}
console.log(`Exact paired witness: ${n} comparisons sharing one anchor, one-record certificate, randomized lower bound ${(n + 1)/2} queries.`);

// Change the interface, not the hypotheses or item vectors.
// An extra leaf-leaf exact-count query tests equality. Two high leaves
// MUST be identical: the complement of A has exactly 11 keys. Therefore
// one unequal pair certifies all anchor rejections. An equal pair does
// not certify high; two low leaves might coincide.
//
// Uniformly shuffle the 40 leaves and pair adjacent leaves. With one low
// its pair index is uniform from 1 to 20. Query the pairs until unequal.
// If all are equal, check one representative of each pair against A.
// This fallback makes the policy always correct beyond the one-low family.
// To lower-bound any randomized policy, fix its random tape and run it
// on all-high. A singleton low at an as-yet untouched leaf changes no
// answers. Each query can first touch at most two leaves. The average
// first-touch rank is therefore at least (1+...+20)/20 = 10.5, which
// remains true averaged over random tapes and gives one fixed hard leaf.
//
// On all-high every leaf must connect to A in the undirected query graph.
// Otherwise replace all leaves of any disconnected component by the same
// low vector: every observed count is unchanged. Forty edges are needed
// and pairing plus representative queries attains forty.
//
// If extra queries reveal only exact two-sided McNemar p-values (not
// counts), every extra leaf-leaf answer is 1 because the success totals
// are equal. Their counts can still differ. The original 20.5 bound
// survives; random-order anchor queries attain it on singleton inputs.
//
// Exhaust all binary placements through 10 leaves and every overlap and
// rotation on the 40-leaf fixture. Integer arithmetic checks the premise
// that overlap >= 1 passes the first cutoff, on which the reduction rests.
function counts(x, y) {
  return [[...x].filter(item => !y.has(item)).length,
          [...y].filter(item => !x.has(item)).length];
}
function classifyByPairs(models, order) {
  let q = 0;
  for (let j = 0; j < order.length; j += 2) {
    q++;
    const [bLeft, bRight] = counts(models[order[j]], models[order[j + 1]]);
    if (bLeft || bRight) return { rejectAll: true, q };
  }
  for (let j = 0; j < order.length; j += 2) {
    q++;
    const [aOnly] = counts(setA, models[order[j]]);
    if (aOnly < a) return { rejectAll: true, q };
  }
  return { rejectAll: false, q };
}
for (let k = 1; k <= b; k++) {
  check(!gt(exactMcNemar(a, b, k), { num: 1n, den: 800n }),
        'every non-complement leaf passes cutoff one');
  const current = leaf(k);
  const [d1, d2] = counts(current, leaf(0));
  const p = exactMcNemar(b, b, b - d1);
  check(d1 === d2 && d1 > 0 && p.num === p.den, 'equal p-value does not mean equal vectors');
  check(counts(current, current).every(x => x === 0), 'identical lows yield zero counts');
}
let placements = 0;
for (let m = 2; m <= 10; m += 2) {
  const order = Array.from({ length: m }, (_, i) => i);
  for (let mask = 0; mask < (1 << m); mask++) {
    const models = order.map(i => leaf((mask >> i) & 1));
    const result = classifyByPairs(models, order);
    check(result.rejectAll === (mask !== 0) && result.q <= m, 'exhaustive binary placement');
    if (!mask) check(result.q === m, 'all-high cost');
    placements++;
  }
}
let singleLowChecks = 0;
for (let k = 1; k <= b; k++) {
  for (let witness = 0; witness < n; witness++) {
    const models = Array.from({ length: n }, (_, i) => leaf(i === witness ? k : 0));
    let total = 0;
    for (let start = 0; start < n; start++) {
      const order = Array.from({ length: n }, (_, i) => (i + start) % n);
      const r = classifyByPairs(models, order);
      check(r.rejectAll && r.q <= n / 2, 'singleton found in pairing stage');
      total += r.q;
      singleLowChecks++;
    }
    check(4 * total === n * (n + 2), 'exact mean over rotations');
  }
}
console.log(`Extra count interface: 10.5 singleton mean, 40 all-high; checked ${placements} binary cases and ${singleLowChecks} singleton placements/rotations.`);
