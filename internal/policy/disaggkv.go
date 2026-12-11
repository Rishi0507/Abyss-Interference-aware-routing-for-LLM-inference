package policy

import (
	"fmt"
	"math"
)

func init() {
	register("disagg-kv", func(seed uint64) Policy { return &disaggKV{w: 1} })
	registerParams("disagg-kv", func(seed uint64, a []float64) (Policy, error) {
		if err := want(a, 2); err != nil {
			return nil, err
		}
		if a[0] < 1 {
			return nil, fmt.Errorf("needs at least 1 prefill replica, got %g", a[0])
		}
		if a[1] < 0 {
			return nil, fmt.Errorf("needs a non-negative cache weight, got %g", a[1])
		}
		return &disaggKV{disagg: disagg{p: int(a[0])}, w: a[1]}, nil
	})
}

// disaggKV keeps disagg's prefill pool and decode routing but places each
// prefill with Dynamo's KV router cost, restricted to the prefill pool.
type disaggKV struct {
	disagg
	w float64
}

func (d *disaggKV) Name() string { return d.nameOr("disagg-kv") }

func (d *disaggKV) Route(f *Fleet, r *Request) Decision {
	d.ensure(f)
	if d.err != "" {
		return Decision{Action: Reject, Reason: d.err}
	}
	best, bestCost := -1, math.Inf(1)
	for i, b := range f.Backends {
		if !b.Healthy || !d.prefill[i] {
			continue
		}
		if c := kvCost(f, b, r, d.w, cachedBlocks(b, r, nil)); c < bestCost {
			best, bestCost = b.Index, c
		}
	}
	if best < 0 {
		return Decision{Action: Reject, Reason: "no healthy prefill backend"}
	}
	return dispatch(best)
}
