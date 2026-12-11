package policy

import (
	"fmt"
	"math"
)

func init() {
	register("disagg", func(seed uint64) Policy { return &disagg{} })
	registerParams("disagg", func(seed uint64, a []float64) (Policy, error) {
		if err := want(a, 1); err != nil {
			return nil, err
		}
		if a[0] < 1 {
			return nil, fmt.Errorf("needs at least 1 prefill replica, got %g", a[0])
		}
		return &disagg{p: int(a[0])}, nil
	})
}

type disagg struct {
	hooks
	named
	p       int
	ppt     []float64
	prefill []bool
	err     string
}

func (d *disagg) Name() string { return d.nameOr("disagg") }

func (d *disagg) ensure(f *Fleet) {
	if len(d.ppt) == len(f.Backends) {
		return
	}
	n := len(f.Backends)
	d.ppt = prefillTimes(f)
	d.prefill = make([]bool, n)
	d.err = ""
	k := d.p
	if k == 0 {
		k = max(1, int(math.Round(float64(n)/2)))
	}
	if k >= n {
		d.err = fmt.Sprintf("%s: %d prefill replicas need a fleet of more than %d, got %d", d.Name(), k, k, n)
		return
	}
	for i, slow := range slowestPrefill(d.ppt, n-k) {
		d.prefill[i] = !slow
	}
}

func (d *disagg) Prefill(f *Fleet, i int) bool {
	d.ensure(f)
	return d.err == "" && d.prefill[i]
}

func (d *disagg) Route(f *Fleet, r *Request) Decision {
	d.ensure(f)
	if d.err != "" {
		return Decision{Action: Reject, Reason: d.err}
	}
	bt := max(f.BlockTokens, 1)
	best, bestW := -1, math.Inf(1)
	for i, b := range f.Backends {
		if !b.Healthy || !d.prefill[i] {
			continue
		}
		if w := prefillWork(b, r, bt, cachedBlocks(b, r, nil)) * d.ppt[i]; w < bestW {
			best, bestW = i, w
		}
	}
	if best < 0 {
		return Decision{Action: Reject, Reason: "no healthy prefill backend"}
	}
	return dispatch(best)
}

func (d *disagg) RouteDecode(f *Fleet, r *Request) (int, bool) {
	d.ensure(f)
	if d.err != "" {
		return -1, false
	}
	best, bestUse := -1, 0
	for i, b := range f.Backends {
		if !b.Healthy || d.prefill[i] || b.FreeKV == nil {
			continue
		}
		if len(b.Inflight) >= b.EngineCfg.MaxNumSeqs || b.FreeKV() < r.Input+1 {
			continue
		}
		use := 0
		for _, x := range b.Inflight {
			use += x.Input + x.Generated
		}
		if best < 0 || use < bestUse {
			best, bestUse = i, use
		}
	}
	return best, best >= 0
}
