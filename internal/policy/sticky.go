package policy

import (
	"fmt"
	"math"
	"math/rand/v2"
)

func init() {
	register("llm-d-sticky", func(seed uint64) Policy { return newSticky(seed, 0.8, 286720) })
	registerParams("llm-d-sticky", func(seed uint64, a []float64) (Policy, error) {
		if err := want(a, 2); err != nil {
			return nil, err
		}
		if a[0] < 0 || a[0] > 1 {
			return nil, fmt.Errorf("affinity threshold must be in [0, 1], got %g", a[0])
		}
		if a[1] < 0 {
			return nil, fmt.Errorf("tau must be non-negative, got %g", a[1])
		}
		return newSticky(seed, a[0], a[1]), nil
	})
}

// sticky is llm-d's "sticky until saturated" router (August 2026 default):
// prefix-cache-affinity-filter, token-load-scorer, max-score-picker.
type sticky struct {
	hooks
	named
	rng       *rand.Rand
	threshold float64
	tau       float64
	approx    *cacheAware
	load      []float64
	pending   map[*Request]float64
}

func newSticky(seed uint64, threshold, tau float64) *sticky {
	return &sticky{rng: newRNG(seed), threshold: threshold, tau: tau, approx: newCacheAware(seed), pending: map[*Request]float64{}}
}

func (p *sticky) Name() string { return p.nameOr("llm-d-sticky") }

func (p *sticky) ensure(f *Fleet) {
	p.approx.ensure(f)
	for len(p.load) < len(f.Backends) {
		p.load = append(p.load, 0)
	}
}

func (p *sticky) hit(b *Backend, r *Request) float64 {
	if len(r.Hashes) == 0 {
		return 0
	}
	var m int
	if b.Match != nil {
		m = b.Match(r.Hashes)
	} else {
		m = p.approx.trees[b.Index].match(r.Hashes)
	}
	return float64(m) / float64(len(r.Hashes))
}

func (p *sticky) Route(f *Fleet, r *Request) Decision {
	p.ensure(f)
	type cand struct {
		i     int
		warm  bool
		score float64
	}
	var cs []cand
	bestWarm, bestCold := math.Inf(1), math.Inf(1)
	for _, b := range f.Backends {
		if !b.Healthy {
			continue
		}
		h := p.hit(b, r)
		c := cand{i: b.Index, warm: h >= p.threshold, score: p.load[b.Index] + float64(r.Input)*(1-h)}
		if c.warm {
			bestWarm = min(bestWarm, p.load[b.Index])
		} else {
			bestCold = min(bestCold, p.load[b.Index])
		}
		cs = append(cs, c)
	}
	if len(cs) == 0 {
		return Decision{Action: Reject, Reason: "no healthy backend"}
	}
	anyWarm := !math.IsInf(bestWarm, 1)
	release := anyWarm && bestWarm-bestCold > p.tau
	best, bestScore, ties := -1, math.Inf(1), 0
	for _, c := range cs {
		keep := !anyWarm || c.warm || (release && p.load[c.i] == bestCold)
		if !keep {
			continue
		}
		if c.score < bestScore-1e-9 {
			best, bestScore, ties = c.i, c.score, 1
		} else if math.Abs(c.score-bestScore) <= 1e-9 {
			ties++
			if p.rng.IntN(ties) == 0 {
				best = c.i
			}
		}
	}
	return dispatch(best)
}

func (p *sticky) Dispatched(f *Fleet, r *Request) {
	p.ensure(f)
	u := float64(r.Input) * (1 - p.hit(f.Backends[r.Backend], r))
	p.pending[r] = u
	p.load[r.Backend] += u
	p.approx.Dispatched(f, r)
}

func (p *sticky) FirstToken(f *Fleet, r *Request) { p.release(r) }
func (p *sticky) Finished(f *Fleet, r *Request)   { p.release(r) }

func (p *sticky) release(r *Request) {
	if u, ok := p.pending[r]; ok {
		p.load[r.Backend] -= u
		delete(p.pending, r)
	}
}
