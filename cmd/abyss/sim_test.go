package main

import (
	"encoding/json"
	"flag"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/cluster"
	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/experiment"
	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/metrics"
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

func TestWriteRecordsOneLinePerRequest(t *testing.T) {
	ok := metrics.Record{ID: 1, Input: 100, Output: 3, FirstAt: 1, FinishAt: 1.2, Replica: 2, TTFTSLO: 2, TPOTSLO: 0.5}
	late := metrics.Record{ID: 2, Input: 50000, Output: 3, FirstAt: 9, FinishAt: 9.2, Replica: 0, TTFTSLO: 2, TPOTSLO: 0.5}
	runs := []experiment.Run{
		{Policy: "abyss", Scale: 1, Seed: 2, Result: &cluster.Result{Records: []metrics.Record{ok, late}}},
		{Policy: "broken"},
	}
	path := filepath.Join(t.TempDir(), "r.jsonl")
	if err := writeRecords(path, runs); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 2 {
		t.Fatalf("got %d lines, want 2", len(lines))
	}
	var got []recordLine
	for _, l := range lines {
		var r recordLine
		if err := json.Unmarshal([]byte(l), &r); err != nil {
			t.Fatal(err)
		}
		got = append(got, r)
	}
	if got[0].Policy != "abyss" || got[0].Seed != 2 || got[0].Replica != 2 || !got[0].Good {
		t.Fatalf("first line %+v", got[0])
	}
	if got[1].Input != 50000 || got[1].Good {
		t.Fatalf("second line %+v", got[1])
	}
}
