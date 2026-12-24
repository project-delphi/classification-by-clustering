// Sentences whose numbers and verdicts are computed from results.json, shared by the tour (stop 7) and the evidence
// page. A sentence states a direction only where the data (or the planned test's verdict) give one.
const link = (to, text) => `<a class="nowrap" href="../${to}">${text}</a>`;
const SEC1 = link("evidence/#planned", "Section 1"), SEC4 = link("evidence/#who", "Section 4"), SEC6 = link("evidence/#knobs", "Section 6, panel d"), STOP7 = link("tour/#works", "Tour, stop 7");
export function fillBank(R) { // the settings of the clustering bank, quoted in the text
  document.querySelectorAll("[data-bank]").forEach((e) => { const [f, k] = e.dataset.bank.split("."), v = R.bank?.[f]?.[k]; if (v != null) e.textContent = v; });
}

const by = (v, d = 1) => Math.abs(v).toFixed(d);
const tally = (p, flip = false) => `ahead on ${flip ? p.loss : p.win} of ${p.win + p.tie + p.loss}, ${p.tie ? `tied on ${p.tie} and ` : ""}behind on ${flip ? p.win : p.loss}`;
export function versus(R, a, b, tie = 0.001) { // two methods on every dataset both ran on, in raw score units
  const M = R.benchmark.mean, d = R.benchmark.datasets.map((x) => M[x.id]).filter((m) => m[a] != null && m[b] != null).map((m) => m[a] - m[b]);
  return { n: d.length, win: d.filter((v) => v > tie).length, tie: d.filter((v) => Math.abs(v) <= tie).length, mean: d.reduce((s, v) => s + v, 0) / (d.length || 1) };
}

export function facts(R) {
  const plan = (a, b) => (R.planned || []).find((p) => p.a === a && p.b === b), T = { findings: [] };
  const km = plan("rsc_l2", "kmtri_l2"), bank = plan("rsc_l2", "scf_l2"), ny = plan("rsc_l2", "nystrom_l2");
  const won = (p) => p.verdict === "RTC better", F = (head, text) => T.findings.push([head, text]);
  const rule = (p, link) => `By ${link ? '<a href="../evidence/#planned">the rule we fixed in advance</a>' : "the rule we fixed in advance"}, ` + (p.verdict.endsWith("better") ? "that counts as a difference." : p.verdict === "practically equivalent" ? "the two are practically equivalent." : "no difference was shown.");

  if (km) F(won(km) ? "Random centres did better than k-means centres" : "Random centres against k-means centres", `With the same closeness formula and the same number of centres, random picks were ${tally(km)}. The usual difference is small, ${by(km.hl, 2)} points. ${rule(km)} ${SEC1}`);
  if (bank) F(won(bank) ? "They also beat the full bank of eight algorithms" : "Random centres against the full bank", `Random picks were ${tally(bank)}, typically by ${by(bank.hl, 1)} points${won(bank) ? ", although the bank is far more work to fit" : ""}. ${rule(bank)} ${SEC1}`);
  if (km && bank) T.random = `<b>${won(bank) ? "Random won." : "The fitted bank held its own."}</b> On the ${bank.win + bank.tie + bank.loss} datasets that played no part in developing the method, random triangle codes were ${tally(bank)}. But the bank also has one-hot columns, so a fairer test puts the same number of triangle columns around k-means centres instead. There random centres were ${tally(km)}${won(km) ? `, and the usual gain is small: ${by(km.hl, 2)} points` : ""}. <a href="../evidence/#planned">See every dataset</a>`;

  const A = R.ablation;
  if (A && A["only:kmeans-tri"] !== undefined) {
    const alone = A["only:kmeans-tri"], out = A["drop:kmeans-tri"], rest = Math.max(...Object.entries(A).filter(([c]) => c.startsWith("drop:") && c !== "drop:kmeans-tri").map(([, v]) => Math.abs(v)));
    const on = R.ablation_n ? ` (${R.ablation_n} datasets)` : "";
    T.ablation = `<b>The result${on}.</b> Leaving out any one of the eight algorithms changed the mean score by at most ${by(100 * rest)} points. One ingredient was different: k-means' <i>graded</i> code.` +
      (out !== undefined ? ` Taking it out ${out < 0 ? "cost" : "added"} ${by(100 * out)} points,` : "") + ` and used on its own, at four sizes, it scored ${by(100 * alone)} points ${alone >= 0 ? "better" : "worse"} than the whole bank. So what is a graded code?`;
    F("Closeness scores matter, not the number of algorithms", `k-means closeness scores at four sizes, used alone, scored ${by(100 * alone)} points ${alone >= 0 ? "better" : "worse"} on average than all eight algorithms together${on}. Dropping any other single algorithm changed the score by ${by(100 * rest)} points or less. ${STOP7}`);
  }
  if (R.mechanism) {
    const M = R.mechanism.mean_delta, fixed = Object.keys(M).filter((c) => c.startsWith("random-k=")).map((c) => M[c]), spread = by(Math.max(...fixed) - Math.min(...fixed));
    const chg = (v) => `${v >= 0 ? "gained" : "lost"} ${by(v)}`, on = R.mechanism.n ? ` (${R.mechanism.n} development datasets)` : "";
    T.mechanism = `<b>What happened${on}.</b> With one set at each size, the two scored within ${by(M["random@1"])} points of each other. With eight, random centres ${chg(M["random@8"])} points over that single k-means set, and k-means centres ${chg(M["learned@8"])}. The size of a set mattered little too: with the total number of random centres fixed, splitting them into a few large draws or many small ones changed the score by at most ${spread} points.`;
    F(M["random@8"] > M["learned@8"] ? "Extra random draws help more than extra k-means runs" : "Extra k-means runs held up against extra random draws", `Against one k-means run at each size, 8 random draws ${chg(M["random@8"])} points and 8 k-means runs from different starts ${chg(M["learned@8"])}${on}. k-means keeps finding nearly the same centres, so its repeats add little; random draws differ, so each adds something. With the number of random centres fixed, many draws of 8 or a few of 512 differ by at most ${spread} points. ${STOP7}`);
  }
  if (ny) {
    T.nystrom = `On the ${ny.win + ny.tie + ny.loss} datasets that played no part in developing the method, Nyström was ${tally(ny, true)}, typically by ${by(ny.hl, 2)} points. ${rule(ny, true)}`;
    F(ny.verdict.startsWith("Nyström") ? "Nyström, a classical kernel method, is a little better still" : "Random centres against Nyström", `Nyström also starts from random training points, but uses a Gaussian bump with a tuned width and corrects for bumps that overlap. It was ${tally(ny, true)}, typically by ${by(ny.hl, 2)} points. ${rule(ny)} ${SEC1}`);
  }
  if (R.activation) {
    const a = R.activation, sg = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + by(v);
    T.bump = `Is it the bump shape? On the ${a.n} development datasets, around the same random centres, swapping the triangle code for a Gaussian bump changed the score by ${sg(a.gaussian)} points on average (softmax ${sg(a.softmax)}, a triangle code scaled to add up to 1 ${sg(a["triangle-norm"])}).` +
      (a.nystrom_lead > 0 && a.gaussian < a.nystrom_lead / 3 ? ` On the same datasets Nyström leads RTC by ${by(a.nystrom_lead)} points on average. So the shape explains only a small part of its lead, and the correction and the tuned width are left to explain the rest.` : "");
  }
  const lin = versus(R, "rsc_l2", "linear_l2");
  if (lin.n) F(`Random centres beat a plain linear model on ${lin.win} of ${lin.n} datasets`, `The same linear model, fitted to closeness scores around random centres instead of to the raw inputs, scored higher on ${lin.win} of all ${lin.n} datasets, by ${by(100 * lin.mean)} points on average. ${SEC4}`);

  const kinds = R.kinds || {}, wins = Object.values(R.winners || {}), count = (k) => wins.filter((m) => kinds[m] === k).length;
  const fm = count("foundation model"), net = count("neural network"), tree = count("trees");
  if (wins.length) F(`Other models win ${fm + net + tree} of ${wins.length} tables`, `Tabular foundation models (TabPFN v2, TabICL, run at their defaults) come top on ${fm} datasets, neural networks (RealMLP, TabM, MLP) on ${net} and tree ensembles on ${tree}. For the best score on one table, use one of those. ${SEC4}`);
  const fash = (m) => (R.multitask || []).find((r) => r.dataset === "fashion_mnist" && r.method === m), mine = fash("rsc_shared"), boost = fash("hgb");
  if (mine && boost) F("Many questions about the same inputs: cheaper, not better", `The scores are computed once, without labels, so they can serve every question asked of the same inputs. For Fashion-MNIST (small pictures of clothes) we asked ten yes/no questions such as "is it a shoe?". All ten took ${mine.seconds.toFixed(0)} s, against ${boost.seconds.toFixed(0)} s for gradient boosting with one model per question. But boosting ranked better: it put ${by(100 * (1 - boost.mean_auc))}% of yes/no pairs in the wrong order, against ${by(100 * (1 - mine.mean_auc))}% for ours.`);
  F("Unlabelled data gave no clear head start", "We let the clusterings see every training input while the linear model saw only a few labels. The stacked read-out did not overtake the baselines. " + SEC6);
  return T;
}
