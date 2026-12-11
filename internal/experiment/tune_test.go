package experiment

import (
	"reflect"
	"testing"
)

func TestFamiliesAddTheDisaggGrid(t *testing.T) {
	fams := Families(4)
	sizes := map[string]int{"llm-d": 95, "dynamo": 7, "sglang": 80, "chwbl": 6, "sita": 60, "llm-d-sticky": 30, "abyss-pool": 60}
	if len(fams) != 9 {
		t.Fatalf("got %d families, want 9", len(fams))
	}
	for _, f := range fams[:7] {
		if len(f.Grid) != sizes[f.Name] {
			t.Fatalf("%s grid has %d entries, want %d", f.Name, len(f.Grid), sizes[f.Name])
		}
	}
	d := fams[7]
	if d.Name != "disagg" || d.Default != "disagg" || !reflect.DeepEqual(d.Grid, []string{"disagg:1", "disagg:2", "disagg:3"}) {
		t.Fatalf("disagg family = %+v", d)
	}
	kv := fams[8]
	if kv.Name != "disagg-kv" || kv.Default != "disagg-kv" || len(kv.Grid) != 21 || kv.Grid[0] != "disagg-kv:1,1" || kv.Grid[20] != "disagg-kv:3,64" {
		t.Fatalf("disagg-kv family = %+v", kv)
	}
	if len(Families(1)) != 7 {
		t.Fatal("a one-replica fleet should have no disagg family")
	}
}
