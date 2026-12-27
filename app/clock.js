// Same rules as src/beat_the_clock/clock.py. tests/test_app.py checks that both give the same costs.
(function (root) {
  const logit = (q) => Math.log(q / (1 - q));
  const clip = (p) => Math.min(Math.max(p, 1e-6), 1 - 1e-6);
  const threshold = (b) => b.costScrap / (b.costScrap + b.costEscape);
  const closeness = (p, th) => Math.abs(logit(clip(p)) - logit(th));

  function marginFrom(past, belt) {
    const v = past.map((p) => closeness(p, threshold(belt))).sort((a, b) => a - b);
    const h = (v.length - 1) * belt.chuteShare, i = Math.floor(h);
    return i + 1 < v.length ? v[i] + (h - i) * (v[i + 1] - v[i]) : v[i];
  }

  // Returns one record per item: when it arrives, when it leaves, and what happened to it.
  function simulate(policy, y, pOff, pSecond, off, second, belt, margin) {
    const th = threshold(belt);
    return y.map((bad, i) => {
      const arrive = i * belt.secondsPerItem;
      const offLive = arrive >= off.fit_s, secondLive = arrive >= second.fit_s;
      const offScrap = pOff[i] >= th, secondScrap = pSecond[i] >= th;
      let scrap = false, held = false, secondUsed = false, leave = arrive;
      if (policy === "ship_blind") { scrap = secondLive && secondScrap; secondUsed = secondLive; }
      else if (policy === "reflex") scrap = offLive && offScrap;
      else {
        held = policy === "hold_all" || (offLive && closeness(pOff[i], th) <= margin);
        const ready = Math.max(arrive, second.fit_s) + second.predict_s;
        secondUsed = held && ready <= arrive + belt.maxHoldS;
        scrap = secondUsed ? secondScrap : offLive && offScrap;
        if (held) leave = Math.min(ready, arrive + belt.maxHoldS);
      }
      const cost = (scrap ? (bad ? 0 : belt.costScrap) : (bad ? belt.costEscape : 0)) + (held ? belt.costHold : 0);
      return { arrive, leave, bad, scrap, held, secondUsed, cost, blind: policy === "ship_blind" ? !secondLive : !offLive && !secondUsed };
    });
  }
  const api = { simulate, marginFrom, threshold };
  if (typeof module !== "undefined") module.exports = api; else root.Clock = api;
})(this);
