package cluster

import (
	"math"
	"reflect"
	"testing"

	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/engine"
	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/perf"
	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/policy"
	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/workload"
)

func smallConfig() Config {
	ec := engine.DefaultConfig()
	return Config{
		Replicas: []ReplicaSpec{{Model: "llama-3.1-8b", Hardware: "h100", TP: 1, Count: 3}},
		Engine:   ec,
		SLO:      workload.SLO{TTFTBase: 0.5, TTFTPerK: 0.05, TPOT: 0.05},
		Noise:    Noise{BiasSpread: 0.1, Jitter: 0.05},
		Seed:     3,
		Precise:  true,
	}
}

func TestEveryPolicyCompletesTheWorkload(t *testing.T) {
	w, err := workload.Generate(workload.Spec{Kind: "mixed", Rate: 3, Duration: 60, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range policy.Names() {
		p, _ := policy.New(name, 1)
		res, err := Run(smallConfig(), w, p, Options{Timeline: true})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		s := res.Summary
		if s.Requests != len(w.Items) {
			t.Fatalf("%s: %d records for %d items", name, s.Requests, len(w.Items))
		}
		if s.Completed+s.Rejected+s.TimedOut != s.Requests {
			t.Fatalf("%s: %d completed, %d rejected, %d timed out of %d", name, s.Completed, s.Rejected, s.TimedOut, s.Requests)
		}
		if s.Attainment <= 0 || s.Attainment > 1 {
			t.Fatalf("%s: attainment %.3f", name, s.Attainment)
		}
	}
}

func TestSimulationIsDeterministic(t *testing.T) {
	w, _ := workload.Generate(workload.Spec{Kind: "agent", Rate: 4, Duration: 60, Seed: 5})
	run := func() float64 {
		p, _ := policy.New("abyss", 1)
		res, err := Run(smallConfig(), w, p, Options{})
		if err != nil {
			t.Fatal(err)
		}
		return res.Summary.TTFT.Mean + res.Summary.TPOT.Mean + res.Summary.HitRate
	}
	if a, b := run(), run(); a != b {
		t.Fatalf("runs differ: %v vs %v", a, b)
	}
}

func TestParallelPricingMatchesSerial(t *testing.T) {
	w, _ := workload.Generate(workload.Spec{Kind: "mixed", Rate: 4, Duration: 60, Seed: 8})
	run := func(parallel bool) float64 {
		p := policy.NewAbyss("abyss", policy.DefaultAbyss())
		p.SetParallel(parallel)
		res, err := Run(smallConfig(), w, p, Options{})
		if err != nil {
			t.Fatal(err)
		}
		return res.Summary.TTFT.Mean + res.Summary.TPOT.Mean + res.Summary.Attainment
	}
	if a, b := run(false), run(true); a != b {
		t.Fatalf("parallel pricing changed results: %v vs %v", a, b)
	}
}

type cfgSpy struct {
	policy.Policy
	seen   []engine.Config
	shapes []string
}

func (s *cfgSpy) Route(f *policy.Fleet, r *policy.Request) policy.Decision {
	for _, b := range f.Backends {
		s.seen = append(s.seen, b.EngineCfg)
		s.shapes = append(s.shapes, b.Rep.Shape)
	}
	return s.Policy.Route(f, r)
}

func TestTruthOverridesOnlyGroundTruth(t *testing.T) {
	base := engine.DefaultConfig()
	var none *TruthConfig
	if got := none.apply(base); got != base {
		t.Fatalf("nil overrides changed the config: %+v", got)
	}
	tr := &TruthConfig{MaxBatchedTokens: 2048, MaxNumSeqs: 128, Sched: "no-mix"}
	if got := tr.apply(base); got.MaxBatchedTokens != 2048 || got.MaxNumSeqs != 128 || got.Sched != "no-mix" {
		t.Fatalf("overrides not applied: %+v", got)
	}

	w, _ := workload.Generate(workload.Spec{Kind: "mixed", Rate: 6, Duration: 60, Seed: 4})
	run := func(tr *TruthConfig) (*Result, *cfgSpy) {
		p, _ := policy.New("least-work", 1)
		spy := &cfgSpy{Policy: p}
		cfg := smallConfig()
		cfg.Truth = tr
		res, err := Run(cfg, w, spy, Options{})
		if err != nil {
			t.Fatal(err)
		}
		return res, spy
	}
	a, _ := run(nil)
	b, spy := run(&TruthConfig{MaxBatchedTokens: 512, MaxNumSeqs: 2})
	if len(spy.seen) == 0 {
		t.Fatal("router was never called")
	}
	for _, c := range spy.seen {
		if c.MaxBatchedTokens != 8192 || c.MaxNumSeqs != 256 {
			t.Fatalf("router saw the ground-truth config: %+v", c)
		}
	}
	if a.Summary.TTFT.Mean == b.Summary.TTFT.Mean {
		t.Fatalf("ground-truth overrides had no effect")
	}
	c, spy := run(&TruthConfig{Kernel: "additive"})
	for _, s := range spy.shapes {
		if s != "" {
			t.Fatalf("router saw the ground-truth kernel shape %q", s)
		}
	}
	if a.Summary.TTFT.Mean == c.Summary.TTFT.Mean {
		t.Fatalf("ground-truth kernel shape had no effect")
	}
}

func TestTransferTime(t *testing.T) {
	rep, err := perf.NewReplica(perf.Deployment{ModelKey: "llama-3.1-70b", HardwareKey: "h100", TP: 4})
	if err != nil {
		t.Fatal(err)
	}
	if got := rep.KVBytesPerTokenGPU(); got != 81920 {
		t.Fatalf("KV bytes per token per GPU = %v, want 81920", got)
	}
	want := 100000*81920/50e9 + 0.001
	var none *Transfer
	for _, tr := range []*Transfer{{GBps: 50}, {}, none} {
		if got := tr.Time(rep, 100000); math.Abs(got-want) > 1e-12 {
			t.Fatalf("Time(%+v, 100000) = %v, want %v", tr, got, want)
		}
	}
	lat, zero := 0.004, 0.0
	if got := (&Transfer{GBps: 50, Latency: &zero}).Time(rep, 0); got != 0 {
		t.Fatalf("Time with zero latency and tokens = %v, want 0", got)
	}
	if got := (&Transfer{GBps: 50, Latency: &lat}).Time(rep, 0); got != 0.004 {
		t.Fatalf("Time with zero tokens = %v, want 0.004", got)
	}
	if got := none.Time(rep, 0); got != 0.001 {
		t.Fatalf("default Time with zero tokens = %v, want 0.001", got)
	}
}

type hookSpy struct {
	policy.Policy
	policy.Disaggregated
	dispatched, first, finished map[int64]int
}

func newHookSpy(t *testing.T, spec string) *hookSpy {
	t.Helper()
	p, err := policy.New(spec, 1)
	if err != nil {
		t.Fatal(err)
	}
	return &hookSpy{Policy: p, Disaggregated: p.(policy.Disaggregated), dispatched: map[int64]int{}, first: map[int64]int{}, finished: map[int64]int{}}
}

func (h *hookSpy) Dispatched(f *policy.Fleet, r *policy.Request) {
	h.dispatched[r.ID]++
	h.Policy.Dispatched(f, r)
}

func (h *hookSpy) FirstToken(f *policy.Fleet, r *policy.Request) {
	h.first[r.ID]++
	h.Policy.FirstToken(f, r)
}

func (h *hookSpy) Finished(f *policy.Fleet, r *policy.Request) {
	h.finished[r.ID]++
	h.Policy.Finished(f, r)
}

func disaggConfig() Config {
	cfg := smallConfig()
	cfg.Replicas[0].Count = 4
	return cfg
}

func disaggRun(t *testing.T, cfg Config, w *workload.Workload) (*Result, *hookSpy) {
	t.Helper()
	spy := newHookSpy(t, "disagg")
	res, err := Run(cfg, w, spy, Options{KeepRecords: true})
	if err != nil {
		t.Fatal(err)
	}
	return res, spy
}

func checkEndsOnce(t *testing.T, res *Result, spy *hookSpy) {
	t.Helper()
	for i := range res.Records {
		r := &res.Records[i]
		ends := 0
		for _, b := range []bool{r.Completed(), r.TimedOut, r.Rejected} {
			if b {
				ends++
			}
		}
		if ends != 1 {
			t.Fatalf("request %d ended %d times: %+v", r.ID, ends, *r)
		}
		if spy.dispatched[r.ID] > 1 || spy.first[r.ID] > 1 || spy.finished[r.ID] > 1 {
			t.Fatalf("request %d hooks fired more than once: %d %d %d", r.ID, spy.dispatched[r.ID], spy.first[r.ID], spy.finished[r.ID])
		}
		if spy.dispatched[r.ID] == 1 && spy.finished[r.ID] != 1 {
			t.Fatalf("request %d was dispatched but Finished fired %d times", r.ID, spy.finished[r.ID])
		}
		if r.Completed() && (spy.first[r.ID] != 1 || r.FirstAt < r.PrefillAt+r.Transfer-1e-9) {
			t.Fatalf("request %d completed with first token %v before prefill %v plus transfer %v", r.ID, r.FirstAt, r.PrefillAt, r.Transfer)
		}
	}
}

func TestDisaggEveryRequestEndsOnce(t *testing.T) {
	w, _ := workload.Generate(workload.Spec{Kind: "mixed", Rate: 3, Duration: 60, Seed: 2})
	res, spy := disaggRun(t, disaggConfig(), w)
	checkEndsOnce(t, res, spy)
	if res.Summary.Completed == 0 || res.Summary.Stages == nil {
		t.Fatalf("no completed requests or no TTFT split: %+v", res.Summary)
	}
	for _, rs := range res.Summary.Replicas[:2] {
		if rs.Decode > rs.Prefill/100 {
			t.Fatalf("prefill replica %s ran %d decode tokens", rs.Name, rs.Decode)
		}
	}
	for _, rs := range res.Summary.Replicas[2:] {
		if rs.Requests == 0 || rs.Decode == 0 {
			t.Fatalf("decode replica %s served nothing", rs.Name)
		}
	}
}

func TestDisaggFreeTransferAddsNoDelay(t *testing.T) {
	w, _ := workload.Generate(workload.Spec{Kind: "mixed", Rate: 0.5, Duration: 60, Seed: 3})
	cfg := disaggConfig()
	zero := 0.0
	cfg.Transfer = &Transfer{GBps: 1e12, Latency: &zero}
	res, _ := disaggRun(t, cfg, w)
	n := 0
	for _, r := range res.Records {
		if !r.Completed() {
			continue
		}
		n++
		if math.Abs(r.FirstAt-r.PrefillAt) > 1e-9 {
			t.Fatalf("request %d: first token %v, prefill done %v", r.ID, r.FirstAt, r.PrefillAt)
		}
	}
	if n == 0 {
		t.Fatal("no request completed")
	}
}

func TestDisaggLatencyAddsToTTFT(t *testing.T) {
	w, _ := workload.Generate(workload.Spec{Kind: "mixed", Rate: 0.5, Duration: 60, Seed: 3})
	run := func(lat float64) *Result {
		cfg := disaggConfig()
		cfg.Transfer = &Transfer{Latency: &lat}
		res, _ := disaggRun(t, cfg, w)
		return res
	}
	a, b := run(0), run(1)
	n := 0
	for i := range a.Records {
		ra, rb := &a.Records[i], &b.Records[i]
		if !ra.Completed() || !rb.Completed() {
			continue
		}
		n++
		if rb.TTFT() < ra.TTFT()+1-1e-9 {
			t.Fatalf("request %d: TTFT %v with 1 s latency, %v without", ra.ID, rb.TTFT(), ra.TTFT())
		}
	}
	if n == 0 {
		t.Fatal("no request completed in both runs")
	}
}

func TestDisaggIsDeterministic(t *testing.T) {
	w, _ := workload.Generate(workload.Spec{Kind: "mixed", Rate: 3, Duration: 60, Seed: 2})
	a, _ := disaggRun(t, disaggConfig(), w)
	b, _ := disaggRun(t, disaggConfig(), w)
	if !reflect.DeepEqual(a.Records, b.Records) {
		t.Fatal("two runs with the same seed gave different records")
	}
}

func TestDisaggTimeoutsAfterPrefill(t *testing.T) {
	w, _ := workload.Generate(workload.Spec{Kind: "mixed", Rate: 3, Duration: 60, Seed: 2})

	cfg := disaggConfig()
	lat := 100.0
	cfg.Transfer = &Transfer{Latency: &lat}
	cfg.Timeout = Timeout{Factor: 2, Floor: 5}
	res, spy := disaggRun(t, cfg, w)
	checkEndsOnce(t, res, spy)
	for _, r := range res.Records {
		if !r.Rejected && (!r.TimedOut || r.PrefillAt == 0 || r.FirstAt >= 0) {
			t.Fatalf("request %d should time out in transfer: %+v", r.ID, r)
		}
	}

	cfg = disaggConfig()
	cfg.Truth = &TruthConfig{MaxNumSeqs: 1}
	cfg.Timeout = Timeout{Factor: 2, Floor: 5}
	res, spy = disaggRun(t, cfg, w)
	checkEndsOnce(t, res, spy)
	queued := 0
	for _, r := range res.Records {
		if r.TimedOut && r.PrefillAt > 0 {
			queued++
		}
	}
	if queued == 0 || res.Summary.Completed == 0 {
		t.Fatalf("expected both decode-queue timeouts and completions, got %d timeouts and %d completed", queued, res.Summary.Completed)
	}
}

func TestDisaggNeedsBothRoles(t *testing.T) {
	w, _ := workload.Generate(workload.Spec{Kind: "mixed", Rate: 1, Duration: 10, Seed: 2})
	p, _ := policy.New("disagg:3", 1)
	if _, err := Run(smallConfig(), w, p, Options{}); err == nil {
		t.Fatal("disagg:3 on 3 replicas should be a run error")
	}
}
