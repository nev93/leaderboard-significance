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
// Forty *disjoint* model pairs share 44 item IDs; every A has 33 correct
// and every B has 11. The aggregate totals leave the overlap unconstrained
// from 0 through 11, independently across pairs. Overlap 0 is high,
// overlap 11 is low. The exact feasible maximum is below cutoff two.
// This construction does not assert the same bound for shared-model pairs.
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
for (let overlap = 0; overlap <= b; overlap++) {
  const setA = new Set(Array.from({ length: a }, (_, j) => j));
  const setB = new Set([...Array.from({ length: overlap }, (_, j) => j),
                        ...Array.from({ length: b - overlap }, (_, j) => a + j)]);
  check(setA.size === a && setB.size === b && Math.max(...setB) < 44, 'same margins/items');
  check([...setB].filter(j => setA.has(j)).length === overlap, 'attainable overlap');
  const p = exactMcNemar(a, b, overlap);
  check(!gt(p, h) && !gt(l, p), 'exact range from the same margins');
}
console.log(`Exact paired witness: ${n} disjoint comparisons, one-record certificate, randomized lower bound ${(n + 1)/2} queries.`);
