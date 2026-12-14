package policy

import (
	"math"
	"testing"

	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/engine"
	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/perf"
)

func fleet(t *testing.T, n int) *Fleet {
	t.Helper()
	rep, err := perf.NewReplica(perf.Deployment{ModelKey: "llama-3.1-8b", HardwareKey: "h100", TP: 1})
	if err != nil {
		t.Fatal(err)
	}
	cfg := engine.DefaultConfig()
	cfg.BlockTokens = 64
	f := &Fleet{BlockTokens: 64}
	for i := 0; i < n; i++ {
		f.Backends = append(f.Backends, &Backend{Index: i, Rep: rep, EngineCfg: cfg, Healthy: true})
	}
	return f
}

func request(id int64, now float64, input int, hashes []uint64) *Request {
	return &Request{ID: id, Arrival: now, Input: input, Hashes: hashes, TTFTSLO: 1.0, TPOTSLO: 0.05, Backend: -1, FirstAt: -1, DoneAt: -1}
}

func dispatchTo(p Policy, f *Fleet, r *Request, b int) {
	r.Backend = b
	r.Dispatched = f.Now
	f.Backends[b].Inflight = append(f.Backends[b].Inflight, r)
	p.Dispatched(f, r)
}

func TestRegistryKnowsAllPolicies(t *testing.T) {
	for _, n := range []string{"round-robin", "least-request", "p2c", "chwbl", "sglang", "llm-d", "llm-d-sticky", "dynamo", "abyss", "abyss-selfish"} {
		if _, err := New(n, 1); err != nil {
			t.Errorf("%s: %v", n, err)
		}
	}
	if _, err := New("nope", 1); err == nil {
		t.Error("expected error for unknown policy")
	}
}

func TestEveryPolicySkipsUnhealthyBackends(t *testing.T) {
	for _, n := range Names() {
		p, _ := New(n, 3)
		f := fleet(t, 3)
		f.Backends[0].Healthy = false
		f.Backends[2].Healthy = false
		for i := 0; i < 5; i++ {
			d := p.Route(f, request(int64(i), 0, 512, nil))
			if d.Action == Dispatch && d.Backend != 1 {
				t.Fatalf("%s routed to unhealthy backend %d", n, d.Backend)
			}
		}
	}
}

func TestAbyssAvoidsReplicaWithLongPrefillInFlight(t *testing.T) {
	f := fleet(t, 2)
	p := NewAbyss("abyss", DefaultAbyss())
	big := request(1, 0, 60000, nil)
	big.TTFTSLO = 30
	dispatchTo(p, f, big, 0)
	f.Now = 0.05
	d := p.Route(f, request(2, 0.05, 2000, nil))
	if d.Backend != 1 {
		t.Fatalf("expected the idle replica, got %d", d.Backend)
	}
}

func TestAbyssPrefersCachedPrefixWhenIdle(t *testing.T) {
	f := fleet(t, 2)
	p := NewAbyss("abyss", DefaultAbyss())
	hashes := make([]uint64, 120)
	for i := range hashes {
		hashes[i] = uint64(i + 1)
	}
	warm := request(1, 0, 120*64, hashes)
	dispatchTo(p, f, warm, 1)
	warm.FirstAt, warm.Generated, warm.LastAt = 1.0, 1, 1.0
	p.FirstToken(f, warm)
	warm.Done, warm.DoneAt = true, 1.2
	f.Backends[1].Remove(warm)
	f.Now = 1.2
	p.Finished(f, warm)
	f.Now = 2
	d := p.Route(f, request(2, 2, 120*64+100, hashes))
	if d.Backend != 1 {
		t.Fatalf("expected the replica holding the prefix, got %d", d.Backend)
	}
}

func TestViolationProbabilityIsMonotone(t *testing.T) {
	prev := 0.0
	for _, x := range []float64{0.2, 0.5, 0.9, 1.0, 1.1, 2, 5} {
		v := violation(x, 1, 0.2, 0.1)
		if v < prev {
			t.Fatalf("violation not monotone at %v", x)
		}
		prev = v
	}
	if math.Abs(violation(1, 1, 0.2, 0.1)-0.5) > 1e-9 {
		t.Fatal("prediction equal to the objective should give probability one half")
	}
}

func TestLengthModelMeanResidualLife(t *testing.T) {
	l := newLengthModel(100)
	for i := 1; i <= 1000; i++ {
		l.observe(i)
	}
	if r := l.remaining(0, 0); math.Abs(float64(r)-500) > 25 {
		t.Fatalf("expected remaining near 500, got %d", r)
	}
	if r := l.remaining(900, 0); r < 25 || r > 60 {
		t.Fatalf("expected remaining near 50 after 900 tokens, got %d", r)
	}
	if r := l.remaining(0, 64); r != 64 {
		t.Fatalf("max_tokens should cap the estimate, got %d", r)
	}
}

func TestReuseModelDecaysForAbandonedBlocks(t *testing.T) {
	m := newReuseModel(3600)
	for k := 0; k < 6; k++ {
		m.touch([]uint64{7}, float64(k)*10)
	}
	fresh := m.prob(7, 55, 120)
	stale := m.prob(7, 400, 120)
	if !(fresh > 0.8 && stale < 0.05) {
		t.Fatalf("fresh %.3f stale %.3f", fresh, stale)
	}
}

func twoReplicaScenario(t *testing.T, p Policy, decodes int, decodeSLO float64) Decision {
	t.Helper()
	rep, err := perf.NewReplica(perf.Deployment{ModelKey: "llama-3.1-70b", HardwareKey: "h100", TP: 4})
	if err != nil {
		t.Fatal(err)
	}
	cfg := engine.DefaultConfig()
	cfg.BlockTokens = 512
	f := &Fleet{BlockTokens: 512}
	for i := 0; i < 2; i++ {
		f.Backends = append(f.Backends, &Backend{Index: i, Rep: rep, EngineCfg: cfg, Healthy: true})
	}
	prefix := make([]uint64, 40)
	for i := range prefix {
		prefix[i] = uint64(1000 + i)
	}
	warm := request(1, 0, 40*512, prefix)
	warm.TTFTSLO, warm.TPOTSLO = 10, 0.08
	dispatchTo(p, f, warm, 0)
	f.Now = 2
	warm.FirstAt, warm.LastAt, warm.Generated = 2, 2, 1
	p.FirstToken(f, warm)
	warm.Done, warm.DoneAt = true, 2.1
	f.Backends[0].Remove(warm)
	p.Finished(f, warm)
	for k := 0; k < decodes; k++ {
		f.Now = 2.2 + 0.001*float64(k)
		d := request(int64(10+k), f.Now, 1024, nil)
		d.TTFTSLO, d.TPOTSLO = 2, decodeSLO
		dispatchTo(p, f, d, 0)
	}
	f.Now = 4
	for _, d := range append([]*Request(nil), f.Backends[0].Inflight...) {
		d.FirstAt, d.LastAt, d.Generated = 3.5, 4, 25
		p.FirstToken(f, d)
	}
	hashes := append([]uint64(nil), prefix[:30]...)
	for i := 0; i < 30; i++ {
		hashes = append(hashes, uint64(5000+i))
	}
	q := request(99, 4, 60*512+200, hashes)
	q.TTFTSLO, q.TPOTSLO = 1+0.15*float64(q.Input)/1000, 0.08
	d := p.Route(f, q)
	for _, c := range d.Costs {
		t.Logf("%s, decode target %.0f ms, replica %d: cached blocks %d, ttft %.2fs, own %.3f, interference %.3f, total %.3f", p.Name(), 1000*decodeSLO, c.Backend, c.HitBlocks, c.PredTTFT, c.Own, c.Interference, c.Total)
	}
	return d
}

func explainAbyss(selfish bool) *Abyss {
	c := DefaultAbyss()
	c.Selfish = selfish
	c.Explain = true
	name := "abyss"
	if selfish {
		name = "abyss-selfish"
	}
	return NewAbyss(name, c)
}

func TestAbyssPricesTheStallOnRunningStreams(t *testing.T) {
	if d := twoReplicaScenario(t, explainAbyss(true), 48, 0.024); d.Backend != 0 {
		t.Fatalf("selfish routing should pick the cache-hot replica 0, picked %d", d.Backend)
	}
	d := twoReplicaScenario(t, explainAbyss(false), 48, 0.024)
	if d.Backend != 1 {
		t.Fatalf("Abyss should move the prompt off the replica with 48 streams near their target, picked %d", d.Backend)
	}
	if d.Costs[0].Interference <= d.Costs[1].Interference {
		t.Fatalf("interference on the busy replica (%.3f) should exceed the idle one (%.3f)", d.Costs[0].Interference, d.Costs[1].Interference)
	}
}

func TestSITASeparatesLongPrompts(t *testing.T) {
	p, err := New("sita", 1)
	if err != nil {
		t.Fatal(err)
	}
	f := fleet(t, 4)
	if d := p.Route(f, request(1, 0, 40000, nil)); d.Backend != 3 {
		t.Fatalf("long prompt went to %d, want the long pool (3)", d.Backend)
	}
	busy := request(2, 0, 9000, nil)
	dispatchTo(p, f, busy, 0)
	for i := int64(3); i < 6; i++ {
		d := p.Route(f, request(i, 0, 2000, nil))
		if d.Backend == 3 || d.Backend == 0 {
			t.Fatalf("short prompt went to %d", d.Backend)
		}
	}
	q, _ := New("sita:4096,2", 1)
	if d := q.Route(fleet(t, 4), request(7, 0, 6000, nil)); d.Backend < 2 {
		t.Fatalf("with two long replicas a 6k prompt went to %d", d.Backend)
	}
}

func TestPooledAbyssPricesWithinSizePools(t *testing.T) {
	p, err := New("abyss-pool:4096,2", 1)
	if err != nil {
		t.Fatal(err)
	}
	if p.Name() != "abyss-pool:4096,2" {
		t.Fatalf("name %q", p.Name())
	}
	f := fleet(t, 4)
	if d := p.Route(f, request(1, 0, 6000, nil)); d.Backend < 2 {
		t.Fatalf("long prompt went to %d, want the long pool", d.Backend)
	}
	dispatchTo(p, f, request(2, 0, 3000, nil), 0)
	for i := int64(3); i < 6; i++ {
		d := p.Route(f, request(i, 0, 1000, nil))
		if d.Backend >= 2 {
			t.Fatalf("short prompt went to %d, want the short pool", d.Backend)
		}
	}
	f.Backends[2].Healthy = false
	f.Backends[3].Healthy = false
	if d := p.Route(f, request(6, 0, 6000, nil)); d.Action != Dispatch || d.Backend >= 2 {
		t.Fatalf("with the long pool down a long prompt got %v on %d", d.Action, d.Backend)
	}
}

func TestTwinsStartAtTheFirstDecisionTime(t *testing.T) {
	f := fleet(t, 2)
	f.Now = 7.5
	p, err := New("abyss", 1)
	if err != nil {
		t.Fatal(err)
	}
	r := request(1, f.Now, 2000, nil)
	d := p.Route(f, r)
	if d.Action != Dispatch {
		t.Fatalf("action %v", d.Action)
	}
	for _, c := range p.(*Abyss).Predict(f, request(2, f.Now, 2000, nil)) {
		if c.PredTTFT <= 0 || math.IsNaN(c.Total) {
			t.Fatalf("backend %d: predicted TTFT %.4f, price %.4f", c.Backend, c.PredTTFT, c.Total)
		}
	}
	if r.PredTTFT <= 0 {
		t.Fatalf("predicted TTFT %.4f for a request arriving 7.5 s after start", r.PredTTFT)
	}
}

func TestDisaggPrefillPoolIsTheFastestReplicas(t *testing.T) {
	h100, err := perf.NewReplica(perf.Deployment{ModelKey: "llama-3.1-8b", HardwareKey: "h100", TP: 1})
	if err != nil {
		t.Fatal(err)
	}
	a100, err := perf.NewReplica(perf.Deployment{ModelKey: "llama-3.1-8b", HardwareKey: "a100", TP: 1})
	if err != nil {
		t.Fatal(err)
	}
	f := fleet(t, 4)
	f.Backends[0].Rep, f.Backends[2].Rep = a100, a100
	f.Backends[1].Rep, f.Backends[3].Rep = h100, h100
	p, err := New("disagg:2", 1)
	if err != nil {
		t.Fatal(err)
	}
	d := p.(Disaggregated)
	for i, want := range []bool{false, true, false, true} {
		if got := d.Prefill(f, i); got != want {
			t.Fatalf("replica %d prefill = %v, want %v", i, got, want)
		}
	}
	dispatchTo(p, f, request(1, 0, 4000, nil), 1)
	if dec := p.Route(f, request(2, 0, 2000, nil)); dec.Action != Dispatch || dec.Backend != 3 {
		t.Fatalf("prompt got %v on %d, want the idle prefill replica 3", dec.Action, dec.Backend)
	}

	q, _ := New("disagg", 1)
	g := fleet(t, 4)
	for i, want := range []bool{true, true, false, false} {
		if got := q.(Disaggregated).Prefill(g, i); got != want {
			t.Fatalf("equal fleet: replica %d prefill = %v, want %v", i, got, want)
		}
	}
}

func TestDisaggRouteDecodeSkipsFullReplicas(t *testing.T) {
	p, _ := New("disagg:2", 1)
	d := p.(Disaggregated)
	f := fleet(t, 4)
	free := []int{0, 0, 1 << 20, 1 << 20}
	for i, b := range f.Backends {
		i := i
		b.FreeKV = func() int { return free[i] }
	}
	f.Backends[2].Inflight = append(f.Backends[2].Inflight, &Request{Input: 3000, Generated: 10})
	r := request(1, 0, 1000, nil)
	if b, ok := d.RouteDecode(f, r); !ok || b != 3 {
		t.Fatalf("decode went to %d (%v), want the emptier replica 3", b, ok)
	}
	free[3] = 1000
	if b, ok := d.RouteDecode(f, r); !ok || b != 2 {
		t.Fatalf("decode went to %d (%v), want 2 when 3 lacks KV for input + 1", b, ok)
	}
	f.Backends[2].EngineCfg.MaxNumSeqs = 1
	if b, ok := d.RouteDecode(f, r); ok {
		t.Fatalf("decode went to %d with every decode replica full", b)
	}
}

func TestDisaggRouteDecodeNeedsFreeKV(t *testing.T) {
	p, _ := New("disagg:2", 1)
	if b, ok := p.(Disaggregated).RouteDecode(fleet(t, 4), request(1, 0, 100, nil)); ok {
		t.Fatalf("decode went to %d without FreeKV", b)
	}
}

func TestDisaggRejectsBadPoolSizes(t *testing.T) {
	if _, err := New("disagg:0", 1); err == nil {
		t.Fatal("disagg:0 should fail")
	}
	p, err := New("disagg:4", 1)
	if err != nil {
		t.Fatal(err)
	}
	f := fleet(t, 4)
	if d := p.Route(f, request(1, 0, 100, nil)); d.Action != Reject || d.Reason == "" {
		t.Fatalf("disagg:4 on 4 replicas got %v with reason %q", d.Action, d.Reason)
	}
	if _, ok := p.(Disaggregated).RouteDecode(f, request(2, 0, 100, nil)); ok {
		t.Fatal("disagg:4 on 4 replicas should not route a decode")
	}
	q, _ := New("disagg", 1)
	if d := q.Route(fleet(t, 1), request(3, 0, 100, nil)); d.Action != Reject {
		t.Fatalf("disagg on one replica got %v", d.Action)
	}
}

func TestDisaggKVPrefersCachedPrefillReplica(t *testing.T) {
	p, err := New("disagg-kv:2,1", 1)
	if err != nil {
		t.Fatal(err)
	}
	f := fleet(t, 4)
	cached := []int{0, 30, 32, 32}
	for i, b := range f.Backends {
		i := i
		b.Match = func([]uint64) int { return cached[i] }
	}
	r := request(1, 0, 2048, []uint64{1})
	if d := p.Route(f, r); d.Action != Dispatch || d.Backend != 1 {
		t.Fatalf("prompt got %v on %d, want prefill replica 1 with the cached prefix", d.Action, d.Backend)
	}
	f.Backends[1].Inflight = append(f.Backends[1].Inflight, &Request{Input: 200 * 64})
	if d := p.Route(f, r); d.Backend != 0 {
		t.Fatalf("w = 1 sent the prompt to %d, want the idle prefill replica 0", d.Backend)
	}
	q, _ := New("disagg-kv:2,64", 1)
	if d := q.Route(f, r); d.Backend != 1 {
		t.Fatalf("w = 64 sent the prompt to %d, want the cached replica 1", d.Backend)
	}
}

func TestDisaggKVKeepsTheDisaggPools(t *testing.T) {
	p, _ := New("disagg-kv:2,4", 1)
	d, ok := p.(Disaggregated)
	if !ok {
		t.Fatal("disagg-kv is not a disaggregated policy")
	}
	f := fleet(t, 4)
	for i, want := range []bool{true, true, false, false} {
		if got := d.Prefill(f, i); got != want {
			t.Fatalf("replica %d prefill = %v, want %v", i, got, want)
		}
	}
	for _, b := range f.Backends {
		b.FreeKV = func() int { return 1 << 20 }
	}
	f.Backends[2].Inflight = append(f.Backends[2].Inflight, &Request{Input: 3000})
	if b, ok := d.RouteDecode(f, request(1, 0, 1000, nil)); !ok || b != 3 {
		t.Fatalf("decode went to %d (%v), want the emptier decode replica 3", b, ok)
	}
	q, _ := New("disagg-kv", 1)
	if got := q.(Disaggregated).Prefill(f, 1); !got {
		t.Fatal("default disagg-kv should put half the fleet in the prefill pool")
	}
}

func TestDisaggKVRejectsBadParameters(t *testing.T) {
	for _, s := range []string{"disagg-kv:0,1", "disagg-kv:2,-1", "disagg-kv:2"} {
		if _, err := New(s, 1); err == nil {
			t.Errorf("%s should fail", s)
		}
	}
	p, _ := New("disagg-kv:4,1", 1)
	if d := p.Route(fleet(t, 4), request(1, 0, 100, nil)); d.Action != Reject {
		t.Fatalf("disagg-kv:4,1 on 4 replicas got %v", d.Action)
	}
}

func cacheCostAt(t *testing.T, slo float64) float64 {
	t.Helper()
	f := fleet(t, 1)
	f.Backends[0].EngineCfg.KVTokenOverride = 4096
	p := explainAbyss(false)
	hashes := make([]uint64, 50)
	for i := range hashes {
		hashes[i] = uint64(i + 1)
	}
	for k := 0; k < 3; k++ {
		f.Now = float64(k)
		w := request(int64(k+1), f.Now, 50*64, hashes)
		w.TTFTSLO = slo
		dispatchTo(p, f, w, 0)
		w.FirstAt, w.LastAt, w.Generated = f.Now+0.5, f.Now+0.5, 1
		p.FirstToken(f, w)
		w.Done, w.DoneAt = true, f.Now+0.6
		f.Backends[0].Remove(w)
		f.Now += 0.6
		p.Finished(f, w)
	}
	other := make([]uint64, 50)
	for i := range other {
		other[i] = uint64(1000 + i)
	}
	f.Now = 3
	q := request(9, 3, 50*64, other)
	q.TTFTSLO = slo
	return p.Route(f, q).Costs[0].Cache
}

func TestAbyssCacheCostStopsFallingWithLooseObjectives(t *testing.T) {
	tight, loose := cacheCostAt(t, 1), cacheCostAt(t, 8)
	if tight <= 0 {
		t.Fatalf("expected evictions to cost something, got %.4f", tight)
	}
	if math.Abs(loose*DefaultAbyss().CacheSLOCap-tight) > 0.01*tight {
		t.Fatalf("cache cost %.4f at an 8 s objective, want %.4f (capped at %.2f s)", loose, tight/DefaultAbyss().CacheSLOCap, DefaultAbyss().CacheSLOCap)
	}
}

func stickyFleet(t *testing.T) *Fleet {
	f := fleet(t, 2)
	f.Backends[0].Match = func(h []uint64) int { return len(h) * 9 / 10 }
	f.Backends[1].Match = func([]uint64) int { return 0 }
	return f
}

func TestStickyStaysOnCachedReplicaBelowTau(t *testing.T) {
	p, _ := New("llm-d-sticky:0.8,2000", 1)
	f := stickyFleet(t)
	h := make([]uint64, 10)
	for i := 0; i < 10; i++ {
		dispatchTo(p, f, request(int64(i), 0, 1000, h), 0)
	}
	if d := p.Route(f, request(99, 0, 1000, h)); d.Backend != 0 {
		t.Fatalf("routed to %d with 1000 uncached tokens in flight, want the cached replica 0", d.Backend)
	}
}

func TestStickyLeavesCachedReplicaAboveTau(t *testing.T) {
	p, _ := New("llm-d-sticky:0.8,2000", 1)
	f := stickyFleet(t)
	h := make([]uint64, 10)
	var rs []*Request
	for i := 0; i < 21; i++ {
		r := request(int64(i), 0, 1000, h)
		dispatchTo(p, f, r, 0)
		rs = append(rs, r)
	}
	if d := p.Route(f, request(99, 0, 1000, h)); d.Backend != 1 {
		t.Fatalf("routed to %d with 2100 uncached tokens in flight, want replica 1", d.Backend)
	}
	for _, r := range rs {
		p.FirstToken(f, r)
	}
	if d := p.Route(f, request(99, 0, 1000, h)); d.Backend != 0 {
		t.Fatalf("routed to %d after every prefill finished, want the cached replica 0", d.Backend)
	}
}

func TestStickyPicksLowestTokenLoadWithoutMatch(t *testing.T) {
	p, _ := New("llm-d-sticky", 1)
	f := fleet(t, 3)
	dispatchTo(p, f, request(1, 0, 4000, nil), 0)
	dispatchTo(p, f, request(2, 0, 1000, nil), 2)
	if d := p.Route(f, request(3, 0, 500, nil)); d.Backend != 1 {
		t.Fatalf("routed to %d, want the idle replica 1", d.Backend)
	}
	dispatchTo(p, f, request(4, 0, 2000, nil), 1)
	if d := p.Route(f, request(5, 0, 500, nil)); d.Backend != 2 {
		t.Fatalf("routed to %d, want replica 2 with the fewest uncached tokens", d.Backend)
	}
}

func TestStickyRejectsBadParameters(t *testing.T) {
	for _, s := range []string{"llm-d-sticky:1.5,100", "llm-d-sticky:0.8,-1", "llm-d-sticky:0.8"} {
		if _, err := New(s, 1); err == nil {
			t.Errorf("%s should fail", s)
		}
	}
}

func TestGatewayRoutersFollowTheirOwnCacheView(t *testing.T) {
	h := make([]uint64, 20)
	for i := range h {
		h[i] = uint64(i + 1)
	}
	for _, name := range []string{"dynamo", "least-work", "sita"} {
		p, _ := New(name, 1)
		f := fleet(t, 4)
		w := request(1, 0, 20*64, h)
		dispatchTo(p, f, w, 2)
		f.Backends[2].Remove(w)
		if d := p.Route(f, request(2, 1, 20*64, h)); d.Backend != 2 {
			t.Errorf("%s routed a repeated prompt to %d without engine cache contents, want 2", name, d.Backend)
		}
	}
}

func TestEqualLoadCutoff(t *testing.T) {
	var lens []int
	for i := 1; i <= 100; i++ {
		lens = append(lens, i)
	}
	if c := equalLoadCutoff(lens, 0.25); c != 87 {
		t.Fatalf("cutoff %d, want 87: prompts 88 to 100 carry 1,222 of 5,050 tokens", c)
	}
	if c := equalLoadCutoff(lens, 0); c != 100 {
		t.Fatalf("cutoff %d with no long capacity, want 100 (nothing long)", c)
	}
}

func TestAbyssPoolAutoLearnsItsCutoff(t *testing.T) {
	p, err := New("abyss-pool-auto", 1)
	if err != nil {
		t.Fatal(err)
	}
	a := p.(*Abyss)
	f := fleet(t, 4)
	for i := 0; i < 199; i++ {
		in := 100
		if i%2 == 1 {
			in = 2000
		}
		dispatchTo(p, f, request(int64(i), 0, in, nil), 0)
	}
	if a.auto.ready() {
		t.Fatal("cutoff set before the warm-up")
	}
	if got := a.pool(f, f.Backends, request(500, 0, 3000, nil)); len(got) != 4 {
		t.Fatalf("pool has %d replicas before the warm-up, want all 4", len(got))
	}
	dispatchTo(p, f, request(199, 0, 2000, nil), 0)
	if a.auto.cutoff != 2000 {
		t.Fatalf("cutoff %d, want 2000", a.auto.cutoff)
	}
	if got := a.pool(f, f.Backends, request(501, 0, 3000, nil)); len(got) != 1 || got[0].Index != 3 {
		t.Fatalf("long prompt pool %v, want the long replica 3", got)
	}
	if got := a.pool(f, f.Backends, request(502, 0, 100, nil)); len(got) != 3 {
		t.Fatalf("short prompt pool has %d replicas, want 3", len(got))
	}
}

func TestAbyssPoolAutoParameters(t *testing.T) {
	for _, s := range []string{"abyss-pool-auto", "abyss-pool-auto:1", "abyss-pool-auto:2"} {
		if _, err := New(s, 1); err != nil {
			t.Errorf("%s: %v", s, err)
		}
	}
	if _, err := New("abyss-pool-auto:1,2", 1); err == nil {
		t.Error("abyss-pool-auto:1,2 should fail")
	}
}
