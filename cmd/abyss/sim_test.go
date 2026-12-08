package main

import (
	"flag"
	"reflect"
	"testing"
)

func TestSplitPoliciesKeepsParameterLists(t *testing.T) {
	got := splitPolicies("abyss, llm-d:8,2,0,sita:16384,1, dynamo:4,round-robin,sita:16384,1")
	want := []string{"abyss", "llm-d:8,2,0", "sita:16384,1", "dynamo:4", "round-robin"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestTTFTScaleMultipliesPresetObjective(t *testing.T) {
	resolve := func(args ...string) (float64, float64) {
		fs := flag.NewFlagSet("t", flag.ContinueOnError)
		ff := addFleetFlags(fs)
		if err := fs.Parse(append([]string{"--preset", "agent-8b"}, args...)); err != nil {
			t.Fatal(err)
		}
		p, err := ff.resolve()
		if err != nil {
			t.Fatal(err)
		}
		return p.Cluster.SLO.TTFTBase, p.Cluster.SLO.TTFTPerK
	}
	b, k := resolve()
	b4, k4 := resolve("--slo-ttft-scale", "4")
	if b4 != 4*b || k4 != 4*k {
		t.Fatalf("scale 4: got base %g and per-1k %g, want %g and %g", b4, k4, 4*b, 4*k)
	}
	b1, k1 := resolve("--slo-ttft-scale", "1")
	if b1 != b || k1 != k {
		t.Fatalf("scale 1 changed the objective: got %g and %g, want %g and %g", b1, k1, b, k)
	}
}
