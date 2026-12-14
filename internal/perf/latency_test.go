package perf

import (
	"math"
	"testing"
)

func TestParameterCounts(t *testing.T) {
	cases := map[string]float64{"llama-3.1-8b": 8.03e9, "llama-3.1-70b": 70.6e9, "qwen3-32b": 32.8e9, "mixtral-8x7b": 46.7e9}
	for key, want := range cases {
		m, err := LookupModel(key)
		if err != nil {
			t.Fatal(err)
		}
		if got := m.TotalParams(); math.Abs(got-want)/want > 0.02 {
			t.Errorf("%s: %.2fB params, want about %.2fB", key, got/1e9, want/1e9)
		}
	}
}

func TestKVCapacityMatchesPublishedFigures(t *testing.T) {
	r, err := NewReplica(Deployment{ModelKey: "llama-3.1-70b", HardwareKey: "h100", TP: 4})
	if err != nil {
		t.Fatal(err)
	}
	if r.KVTokens < 350_000 || r.KVTokens > 450_000 {
		t.Fatalf("70B TP4 KV capacity %d tokens, expected roughly 400k", r.KVTokens)
	}
}

func TestDecodeIsMemoryBoundAndPrefillComputeBound(t *testing.T) {
	r, _ := NewReplica(Deployment{ModelKey: "llama-3.1-8b", HardwareKey: "h100", TP: 1})
	one := r.DecodeStepTime(1, 1024)
	weights := r.WeightBytesGPU() / (r.HW.MemBW * r.Eff.Bandwidth)
	if one < weights || one > weights*1.6 {
		t.Fatalf("single decode step %.2fms, weight streaming floor %.2fms", one*1e3, weights*1e3)
	}
	p := r.PrefillTime(8192, 0, 8192)
	flops := 2 * r.Model.ActiveLayerParams() * 8192 / (r.HW.FLOPS * r.Eff.GEMM)
	if p < flops {
		t.Fatalf("prefill %.1fms is faster than the compute floor %.1fms", p*1e3, flops*1e3)
	}
	if r.DecodeStepTime(64, 1024) > 3*one {
		t.Fatal("batched decode should amortize weight reads")
	}
}

func TestFasterHardwareIsFaster(t *testing.T) {
	a, _ := NewReplica(Deployment{ModelKey: "qwen3-32b", HardwareKey: "a100", TP: 2})
	h, _ := NewReplica(Deployment{ModelKey: "qwen3-32b", HardwareKey: "h100", TP: 2})
	if h.PrefillTime(4096, 0, 8192) >= a.PrefillTime(4096, 0, 8192) {
		t.Fatal("H100 prefill should beat A100")
	}
	if h.DecodeStepTime(32, 4096) >= a.DecodeStepTime(32, 4096) {
		t.Fatal("H100 decode should beat A100")
	}
}

func TestModelThatDoesNotFitIsRejected(t *testing.T) {
	if _, err := NewReplica(Deployment{ModelKey: "llama-3.1-70b", HardwareKey: "l40s", TP: 1}); err == nil {
		t.Fatal("70B on a single L40S should not fit")
	}
}

func TestKernelShapes(t *testing.T) {
	r, err := NewReplica(Deployment{ModelKey: "llama-3.1-8b", HardwareKey: "h100", TP: 1})
	if err != nil {
		t.Fatal(err)
	}
	add, pad := *r, *r
	add.Shape, pad.Shape = "additive", "graph-pad"
	decode := func(seqs int) Batch {
		var b Batch
		for i := 0; i < seqs; i++ {
			b.Add(1, 2048, true)
		}
		return b
	}
	mixed := decode(9)
	mixed.Add(512, 0, false)
	for _, b := range []Batch{decode(1), decode(9), decode(64), mixed, decode(600)} {
		if add.StepTime(b) <= r.StepTime(b) {
			t.Fatalf("additive is not slower than the roofline for %+v", b)
		}
	}
	nine, padded := decode(9), decode(9)
	padded.Tokens = 16
	if got, want := pad.StepTime(nine), r.StepTime(padded); got != want || got <= r.StepTime(nine) {
		t.Fatalf("graph-pad 9 decodes = %v, want the 16-token time %v", got, want)
	}
	for _, b := range []Batch{decode(1), decode(16), decode(600), mixed} {
		if pad.StepTime(b) != r.StepTime(b) {
			t.Fatalf("graph-pad changed a batch it should not pad: %+v", b)
		}
	}
	for n, want := range map[int]int{1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 9: 16, 16: 16, 505: 512, 512: 512, 513: 513} {
		if got := graphSize(n); got != want {
			t.Fatalf("graphSize(%d) = %d, want %d", n, got, want)
		}
	}
}

// Assumption (A1) of docs/theory.md section 7.1.
func TestAddingAPrefillChunkIsMonotoneAndSubadditive(t *testing.T) {
	deps := []Deployment{{ModelKey: "llama-3.1-70b", HardwareKey: "h100", TP: 4}, {ModelKey: "llama-3.1-8b", HardwareKey: "h100", TP: 1},
		{ModelKey: "qwen3-32b", HardwareKey: "a100", TP: 2}, {ModelKey: "qwen3-32b", HardwareKey: "l40s", TP: 4}}
	for _, d := range deps {
		base, err := NewReplica(d)
		if err != nil {
			t.Fatal(err)
		}
		for _, shape := range []string{"", "additive"} {
			r := *base
			r.Shape = shape
			for _, n := range []int{1, 8, 64, 200} {
				for _, c := range []int{64, 2048, 8192 - n} {
					for _, ctx := range []int{0, 30000, 90000} {
						var x, ch, both Batch
						for i := 0; i < n; i++ {
							x.Add(1, 4000+97*i, true)
							both.Add(1, 4000+97*i, true)
						}
						ch.Add(c, ctx, false)
						both.Add(c, ctx, false)
						tx, tc, tb := r.StepTime(x), r.StepTime(ch), r.StepTime(both)
						if tb < math.Max(tx, tc)-1e-12 || tb > tx+tc+1e-12 {
							t.Fatalf("%s %s n=%d c=%d ctx=%d: %g not in [%g, %g]", d.ModelKey, shape, n, c, ctx, tb, math.Max(tx, tc), tx+tc)
						}
					}
				}
			}
		}
	}
}
