package experiment

import (
	"reflect"
	"testing"
)

func TestFamiliesAddTheDisaggGrid(t *testing.T) {
	fams := Families(4)
	sizes := map[string]int{"llm-d": 95, "dynamo": 7, "sglang": 80, "chwbl": 6, "sita": 60}
	if len(fams) != 6 {
		t.Fatalf("got %d families, want 6", len(fams))
	}
	for _, f := range fams[:5] {
		if len(f.Grid) != sizes[f.Name] {
			t.Fatalf("%s grid has %d entries, want %d", f.Name, len(f.Grid), sizes[f.Name])
		}
	}
	d := fams[5]
	if d.Name != "disagg" || d.Default != "disagg" || !reflect.DeepEqual(d.Grid, []string{"disagg:1", "disagg:2", "disagg:3"}) {
		t.Fatalf("disagg family = %+v", d)
	}
	if len(Families(1)) != 5 {
		t.Fatal("a one-replica fleet should have no disagg family")
	}
}
