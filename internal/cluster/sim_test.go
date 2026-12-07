package cluster

import (
	"math"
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
	if got := (&Transfer{GBps: 50, Latency: 0.004}).Time(rep, 0); got != 0.004 {
		t.Fatalf("Time with zero tokens = %v, want 0.004", got)
	}
	if got := none.Time(rep, 0); got != 0.001 {
		t.Fatalf("default Time with zero tokens = %v, want 0.001", got)
	}
}
